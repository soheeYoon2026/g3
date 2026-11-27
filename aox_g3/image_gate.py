"""Upload check beside aox_g3/upload_gate.py: does the shape LOOK like a complete car, posed for the flow?

Why: the rule gate measures size in metres. When a mesh has been rescaled (G2 stores every upload at a 5 m maximum
dimension) or the units are unknown, a wing, an Ahmed body on pins or a whale passes as `full_car`; it also cannot see
a car posed wrongly for the flow, a symmetry half model or a ground plate in the file.

  normal_maps   the shape in the model frame (flow = +x, up = +z; a flow vector or the DoMINO service's flow_axis
                string, same mapping as infer_domino_stl.orient), scaled to fit, drawn as 10 normal maps (448 px)
  check_maps    frozen DINOv3 ViT-L/16 on them: the view mean -> car score (model.npz, 265 server cases); the
                upstream and top views -> which side of the car they show (pose_model.npz, 137 server cars)
  geo_checks    no image: ground plate, symmetry half model, coarse mesh, off-axis flow vector
  combine       rule verdict 'full_car' -> 'unsure' with a reason when any of these fails; never upgrades a warning

Raw pixels and HOG were tried as cheaper descriptors: they match DINO when similar objects are in training, but when
a whole kind of object is new their result swings with the settings (3-68 of 128 non-cars passed), while DINO stays
at 1-3 at every setting.  See README.md for measured performance and limits (open-wheel cars are warned; incomplete
cars such as a front half pass the image check; component vs other non-car shape is not told apart).
If the image check cannot run it returns 'unknown' (fails open, logged); the geometry checks still apply.

Needs numpy, torch, trimesh (check_stl), dinov3_lite.py (torch-only DINOv3, no transformers) and the DINOv3 weights
(config.json + model.safetensors) in IMAGE_GATE_DINO_DIR (default: the local HF cache). About 1.5-2 s on CPU for
the pictures, up to ~3 s for the geometry checks on a 5M-triangle mesh, 0.4 s for DINO on a GPU (CPU: 5-7 s).

    from image_gate import check_mesh, combine
    img = check_mesh(mesh.vertices, mesh.faces, flow="+x")      # or a flow vector (u_x, u_y, u_z)
    gate = combine(rule_gate_result, img)
In a service: draw with normal_maps() and run geo_checks() in a worker thread, score with check_maps(maps, geo=geo)
under the GPU lock, call warm_up() at start (see service_integration.diff).
"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np

log = logging.getLogger(__name__)
MODEL_PATH = os.environ.get("IMAGE_GATE_MODEL") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")
FILL = 0.9                                    # object fills 90 % of each picture (size is not in the picture)



def _dot(A, b):
    """A @ b for (N, 3) x (3,), written out: numpy's BLAS would spin every core on these thin products (~110 CPU-s
    per upload instead of ~1.5) and a process-wide thread limit would also slow the field model."""
    return A[:, 0] * b[0] + A[:, 1] * b[1] + A[:, 2] * b[2]


def _views():
    d = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
         (1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1)]
    out = []
    for v in d:
        v = np.asarray(v, float) / np.linalg.norm(v)
        up = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        right = np.cross(up, v); right /= np.linalg.norm(right)
        up = np.cross(v, right)
        out.append((v, right, up))
    return out


VIEWS = _views()


def flow_frame(flow):
    """Rows = new axes in world coordinates: x along the flow, z as close to world z (up) as possible."""
    x = np.asarray(flow, float)
    n = np.linalg.norm(x)
    x = np.array([1.0, 0.0, 0.0]) if not np.isfinite(n) or n == 0 else x / n
    z = np.array([0.0, 0.0, 1.0])
    if abs(x @ z) > 0.95:
        z = np.array([0.0, 1.0, 0.0])
    z = z - (z @ x) * x; z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z])


AXES = {"+x": ((0, 1, 2), (1, 1, 1)), "-x": ((0, 1, 2), (-1, 1, 1)), "+y": ((1, 0, 2), (1, -1, 1)),
        "-y": ((1, 0, 2), (-1, 1, 1)), "+z": ((2, 1, 0), (1, 1, -1)), "-z": ((2, 1, 0), (-1, 1, 1))}


def frame(flow):
    """Rows = model-frame axes in upload coordinates.  flow is either a flow vector (aox_g3 service: x along the flow,
    z as close to world z as possible) or a flow_axis string '+x'/'-x'/'+y'/'-y'/'+z'/'-z' (the DoMINO service), which
    uses exactly the mapping of infer_domino_stl.orient (so the pictures match what the model is given)."""
    if isinstance(flow, str):
        order, sign = AXES[flow]
        return np.array([sign[i] * np.eye(3)[order[i]] for i in range(3)])
    return flow_frame(flow)


def _to_frame(P, flow):
    Pc = P - 0.5 * (P.min(0) + P.max(0))
    return np.stack([_dot(Pc, r) for r in frame(flow)], 1)


def flow_off_axis(flow, max_deg=5.0):
    """True when a flow VECTOR is more than max_deg away from +x.  The aox_g3 field model was trained with the flow
    along +x only (u_y = u_z = 0) and infer_fields does not rotate the mesh, so another direction is out of range.
    flow_axis strings are rotated by the DoMINO service and are never off-axis."""
    if isinstance(flow, str):
        return False
    f = np.asarray(flow, float)
    n = np.linalg.norm(f)
    if not np.isfinite(n) or n == 0:
        return False
    return bool(f[0] / n < np.cos(np.radians(max_deg)))


def _sample(P, F, n, rng):
    A = P[F]
    cr = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    area = np.linalg.norm(cr, axis=1)
    ok = area > 0
    A, cr, area = A[ok], cr[ok], area[ok]
    nrm = cr / area[:, None]
    cdf = np.cumsum(area); cdf /= cdf[-1]
    idx = np.minimum(np.searchsorted(cdf, rng.random(n)), len(cdf) - 1)
    r1, r2 = rng.random(n), rng.random(n)
    s1 = np.sqrt(r1)
    T = A[idx]
    pts = (1 - s1)[:, None] * T[:, 0] + (s1 * (1 - r2))[:, None] * T[:, 1] + (s1 * r2)[:, None] * T[:, 2]
    return pts, nrm[idx]


def _views_normals(vertices, faces, flow, res, npts, seed):
    """Yield (mean camera-space normal per pixel (res*res, 3), hit count per pixel) for each of the 10 views."""
    P = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if P.ndim != 2 or P.shape[1] != 3 or len(F) == 0:
        raise ValueError("empty or degenerate mesh")
    P = _to_frame(P, flow)
    s = np.abs(P).max()
    if not np.isfinite(s) or s == 0:
        raise ValueError("empty or degenerate mesh")
    P = P / s
    pts, nrm = _sample(P, F, npts, np.random.default_rng(seed))
    for v, right, up in VIEWS:
        a, b, dep = _dot(pts, right), _dot(pts, up), -_dot(pts, v)   # camera on the +v side: smaller depth = nearer
        half = 0.5 * max(np.ptp(a), np.ptp(b)) / FILL
        u = ((a - 0.5 * (a.max() + a.min())) / half * 0.5 + 0.5) * res
        w = ((b - 0.5 * (b.max() + b.min())) / half * 0.5 + 0.5) * res
        ix, iy = u.astype(np.int64), res - 1 - w.astype(np.int64)
        ok = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        pix, dep, n = (iy * res + ix)[ok], dep[ok], nrm[ok]
        zmin = np.full(res * res, np.inf)
        np.minimum.at(zmin, pix, dep)
        win = dep <= zmin[pix] + 0.25 * (2 * half / res)          # front surface only (quarter of a pixel deep)
        pix, n = pix[win], n[win]
        n = np.where(_dot(n, v)[:, None] < 0, -n, n)                # face the camera (STL normals may be flipped)
        ncam = np.stack([_dot(n, right), _dot(n, up), _dot(n, v)], 1)
        cnt = np.bincount(pix, minlength=res * res)
        img = np.stack([np.bincount(pix, ncam[:, j], res * res) for j in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        yield img, cnt


def normal_maps(vertices, faces, flow=(1.0, 0.0, 0.0), seed=0, npts=3_000_000, res=448):
    """10 normal maps for DINO, (10, res, res, 3) uint8, white background, colour = 0.5 (n + 1) in camera axes."""
    out = np.empty((len(VIEWS), res, res, 3), np.uint8)
    for k, (img, cnt) in enumerate(_views_normals(vertices, faces, flow, res, npts, seed)):
        nimg = np.where(cnt[:, None] > 0, 0.5 * (img + 1), 1.0)
        out[k] = (np.clip(nimg, 0, 1) * 255).astype(np.uint8).reshape(res, res, 3)
    return out


DINO_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"       # the snapshot model.npz / pose_model.npz were built with
# folder with config.json + model.safetensors of that snapshot (default: the local Hugging Face cache)
DINO_DIR = os.environ.get("IMAGE_GATE_DINO_DIR") or os.path.join(
    os.path.expanduser("~"), ".cache", "huggingface", "hub", "models--facebook--dinov3-vitl16-pretrain-lvd1689m",
    "snapshots", DINO_REVISION)
GPU_RETRY_S = 300.0                           # after a CUDA failure use the CPU for this long, then try the GPU again
_DINO = {}
_DINO_LOCK = threading.Lock()                 # one load per device and one forward at a time (threadpool callers);
_GPU_FAILED_AT = [None]                       # (the lock also keeps two threads from loading the weights at once)


def _dino_model(dev):
    m = _DINO.get(dev)
    if m is None:
        try:                                                       # torch-only port: no transformers needed
            from . import dinov3_lite
        except ImportError:
            import dinov3_lite
        m = dinov3_lite.load(DINO_DIR, device=dev)                 # local files only, never the network
        _DINO[dev] = m
    return m


def _dino_forward(nmaps, dev):
    """-> (per-view foreground patch means (n, 1024), their mean over views (1024,)), float32."""
    import torch
    m = _dino_model(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    img = torch.as_tensor(nmaps, device=dev).float() / 255
    n, res = img.shape[0], img.shape[1]
    p = res // 16
    skip = 1 + int(m.num_register_tokens)                          # CLS + register tokens (4 for this checkpoint)
    with torch.no_grad():
        tok = m((img.permute(0, 3, 1, 2) - mean) / std)[:, skip:]
    fg = (img.reshape(n, p, 16, p, 16, 3).mean((2, 4, 5)) < 0.999).reshape(n, -1)               # patch not all white
    pm = (tok * fg[..., None]).sum(1) / fg.sum(1, keepdim=True).clamp(min=1)
    return pm.float().cpu().numpy(), pm.mean(0).float().cpu().numpy()


def _pick_device():
    import torch
    failed = _GPU_FAILED_AT[0]
    if torch.cuda.is_available() and (failed is None or time.monotonic() - failed > GPU_RETRY_S):
        return "cuda"
    return "cpu"


def dino_features(nmaps, device=None):
    """DINOv3 ViT-L/16 (frozen) on the 10 normal maps -> (per-view features (10, 1024), view mean (1024,), device).
    Per view: mean of the foreground patch tokens.  Needs torch and the weights in DINO_DIR
    (never downloads).  device=None: CUDA when available; a CUDA failure (out of memory, busy device) falls back to
    the CPU for this call and leaves the GPU alone for GPU_RETRY_S seconds.  An explicit device is used as given."""
    with _DINO_LOCK:
        dev = device or _pick_device()
        if device is None and dev != "cpu":
            failed = None
            try:
                pv, mv = _dino_forward(nmaps, dev)
            except RuntimeError as exc:                           # torch.OutOfMemoryError / AcceleratorError
                failed = f"{type(exc).__name__}: {str(exc)[:200]}"
            if failed is None:
                return pv, mv, dev
            log.warning("image gate: DINO on %s failed (%s); using the CPU for %.0f s", dev, failed, GPU_RETRY_S)
            _GPU_FAILED_AT[0] = time.monotonic()
            _DINO.pop(dev, None)                                  # do not keep 1.2 GB of weights on that GPU
            import torch
            torch.cuda.empty_cache()                              # outside the except block: frames are released
            dev = "cpu"
        pv, mv = _dino_forward(nmaps, dev)
        return pv, mv, dev


def dino_feature(nmaps, device=None, return_device=False):
    """View-mean DINO feature (1024,) (what model.npz reads)."""
    _, mv, dev = dino_features(nmaps, device)
    return (mv, dev) if return_device else mv


_MODEL = {}
_MODEL_KEYS = ("mu", "sd", "pca_mean", "components", "coef", "intercept", "threshold", "nn_coords", "nn_family",
               "nn_car", "version")
POSE_PATH = os.environ.get("IMAGE_GATE_POSE_MODEL") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                    "pose_model.npz")
_POSE_KEYS = ("mu", "sd", "coef", "intercept", "classes", "version")
# what each axis view shows on a correctly posed car (flow +x hits the nose, roof +z); views 6..9 are not used
POSE_EXPECT = ("rear", "front", "side", "side", "top", "bottom")
VIEW_NAMES = ("from downstream (+x)", "from upstream (-x)", "from +y", "from -y", "from above (+z)", "from below (-z)")


def _load(path, keys):
    with np.load(path, allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    missing = [k for k in keys if k not in m]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return m


def load_model(path=None):
    path = path or MODEL_PATH
    if path not in _MODEL:
        m = _load(path, _MODEL_KEYS)
        d = m["mu"].shape[0]
        if (m["sd"].shape != (d,) or m["pca_mean"].shape != (d,) or m["components"].shape[1] != d
                or len(m["coef"]) > m["components"].shape[0] or m["nn_coords"].shape[1] > m["components"].shape[0]):
            raise ValueError(f"{path}: inconsistent shapes")
        _MODEL[path] = m
    return _MODEL[path]


def load_pose_model(path=None):
    path = path or POSE_PATH
    if path not in _MODEL:
        m = _load(path, _POSE_KEYS)
        d = m["mu"].shape[0]
        if m["sd"].shape != (d,) or m["coef"].shape != (len(m["classes"]), d) or m["intercept"].shape != (len(m["classes"]),):
            raise ValueError(f"{path}: inconsistent shapes")
        _MODEL[path] = m
    return _MODEL[path]


def score(feat, model=None):
    """Car score (logistic output of a heavily regularised model: ranks well, not a calibrated probability) and the
    most similar training family for a (1024,) DINO feature."""
    m = model if model is not None else load_model()
    x = (np.asarray(feat, float).reshape(-1) - m["mu"]) / m["sd"]
    zk = (x - m["pca_mean"]) @ m["components"].T
    p = float(1.0 / (1.0 + np.exp(-(zk[: len(m["coef"])] @ m["coef"] + m["intercept"]))))
    zn = zk[: m["nn_coords"].shape[1]]
    j = int(np.argmin(((m["nn_coords"] - zn) ** 2).sum(1)))
    return p, str(m["nn_family"][j]), bool(m["nn_car"][j])


def pose_views(per_view, model=None):
    """What the 6 axis views look like ('front', 'rear', 'side', 'top', 'bottom') -> list of 6 labels."""
    m = model if model is not None else load_pose_model()
    x = (np.asarray(per_view, float)[:6] - m["mu"]) / m["sd"]
    return [str(c) for c in m["classes"][np.argmax(x @ m["coef"].T + m["intercept"], 1)]]


POSE_VIEWS = (1, 4)


def pose_ok(labels):
    """Correct pose for the flow: the upstream view shows the front and the view from above shows the roof.  These
    two fix the pose among all 24 axis-aligned poses; the downstream and below views are left out because coarse
    meshes made them misread (2026-11-27 verification: same catches, no coarse-mesh false flags)."""
    return all(labels[i] == POSE_EXPECT[i] for i in POSE_VIEWS)


# ---------------------------------------------------------------- geometry checks (no image, ~0.1-3 s)
PLATE_RATIO = 0.9          # dominant flat horizontal plane at the bottom >= 0.9 x bbox footprint -> ground plate / floor
PLATE_REACH = 0.98         # ... and reaching as far as the rest of the mesh in x and y (a car's own floor does not)
HALF_OPEN_RATIO = 2.0      # open-boundary edge length on the outermost side plane > 2 x length
HALF_CAP_RATIO = 0.25      # flat area facing sideways on ONE outermost side plane > 0.25 x length x height
HALF_NARROW = 0.3          # width / length in the flow frame below this (complete cars: 0.38 and up)
HALF_ASYM = 0.05           # share of mirrored surface points with no partner -> not mirror-symmetric (cars <= 0.01)
COARSE_TRIANGLES = 5000    # below this the pictures are crude and the image checks are less reliable


def _faces(Q, F):
    T = Q[F]
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    dbl = np.linalg.norm(cr, axis=1)
    return T, 0.5 * dbl, cr / np.maximum(dbl, 1e-300)[:, None]


def _plate_ratio(Q, F, L, W, H):
    """-> (area of the dominant flat horizontal plane in the lowest 15 % of the height / (L x W),
           how far that plane reaches relative to the rest of the mesh: min over x, y of its extent / the rest's).
    Faces within ~3.6 deg of horizontal are grouped by their own plane offset (0.5 % of H bins), so a slightly tilted
    plate, or one the wheels sink into, is still one plane.  A real ground plate reaches at least as far as the car
    (reach >= ~1); a car's own flat floor or undertray stays inside its bumpers and sides (reach < 1)."""
    T, area, nrm = _faces(Q, F)
    c = T.mean(1)
    m = (np.abs(nrm[:, 2]) > 0.998) & (c[:, 2] < Q[:, 2].min() + 0.15 * H)
    if not m.any():
        return 0.0, 0.0
    n = np.where(nrm[m, 2:3] < 0, -nrm[m], nrm[m])
    bins = np.round((n * c[m]).sum(1) / (0.005 * H)).astype(np.int64)
    u, inv = np.unique(bins, return_inverse=True)
    k = u[np.argmax(np.bincount(inv, area[m]))]
    sel = np.zeros(len(F), bool)
    sel[np.nonzero(m)[0][np.abs(bins - k) <= 1]] = True
    if sel.all():
        return float(area[sel].sum() / (L * W)), 1.0
    pv, rv = T[sel].reshape(-1, 3), T[~sel].reshape(-1, 3)
    reach = float(min((np.ptp(pv[:, i]) / max(np.ptp(rv[:, i]), 1e-12)) for i in (0, 1)))
    return float(area[sel].sum() / (L * W)), reach


def _asymmetry(Q, F, n=20000, yaws=np.arange(-12.0, 12.5, 1.0)):
    """Share of surface points whose mirror image has no surface point nearby (grid search, cell 1.5 % of the largest
    extent, so 'nearby' is about 1.5-5 % of it; no scipy).  The mirror plane is the mid-plane in y after turning the
    points by each yaw in +-12 deg, and the smallest value is kept, so a complete car that sits a few degrees yawed in
    the file still counts as symmetric (complete cars: <= 0.01; half models: >= 0.25)."""
    pts, _ = _sample(Q, F, n, np.random.default_rng(0))
    pts = pts - pts.mean(0)
    c = 0.015 * float(np.ptp(Q, axis=0).max())
    best = 1.0
    for a in np.radians(yaws):
        ca, sa = np.cos(a), np.sin(a)
        p = np.stack([ca * pts[:, 0] - sa * pts[:, 1], sa * pts[:, 0] + ca * pts[:, 1], pts[:, 2]], 1)
        m = p.copy(); m[:, 1] = (p[:, 1].max() + p[:, 1].min()) - m[:, 1]
        ip, im = np.floor(p / c).astype(np.int64), np.floor(m / c).astype(np.int64)
        lo = np.minimum(ip.min(0), im.min(0)) - 2
        ip, im = ip - lo, im - lo
        dims = tuple(int(x) for x in np.maximum(ip.max(0), im.max(0)) + 3)
        occ = np.unique(np.ravel_multi_index(ip.T, dims))
        hit = np.zeros(len(m), bool)
        for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
            k = np.ravel_multi_index((im + d).T, dims)
            j = np.clip(np.searchsorted(occ, k), 0, len(occ) - 1)
            hit |= occ[j] == k
        best = min(best, float(1.0 - hit.mean()))
    return best


def geo_checks(vertices, faces, flow=(1.0, 0.0, 0.0)):
    """Mesh-geometry checks in the model frame (x along the flow, z up; flow = vector or flow_axis string):
      ground_plate : a floor / ground plate / domain bottom is part of the upload (gravity frame: the flow's vertical
                     component is ignored, so an angle of attack does not hide it)
      half_model   : a symmetry half -- NOT mirror-symmetric (at any yaw within +-12 deg), AND (cut open on one side
                     plane, OR closed by a flat wall on one side only, OR too narrow); the open-cut test is skipped when
                     most edges are open (an unwelded triangle soup)
      coarse       : fewer than COARSE_TRIANGLES triangles
      flow_off_axis: a flow vector more than 5 deg from +x (see flow_off_axis)
    Thresholds were set on the 137 server cars (none fires) and checked on cut / capped / ragged halves, plates,
    tilted and sunk plates, domain boxes, limousines and vans built from them (geo_test.py, 2026-11-27 checks)."""
    P = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if P.ndim != 2 or P.shape[1] != 3 or len(F) == 0 or not np.isfinite(P).all():
        raise ValueError("empty or degenerate mesh")
    Q = _to_frame(P, flow)
    lo, hi = Q.min(0), Q.max(0)
    L, W, H = np.maximum(hi - lo, 1e-12)
    # ground plate, in the gravity frame (horizontal part of the flow as x, the frame's up as z)
    if isinstance(flow, str):
        Qg, Lg, Wg, Hg = Q, L, W, H
    else:
        f = np.asarray(flow, float).copy(); f[2] = 0.0
        Qg = _to_frame(P, f if np.linalg.norm(f) > 0 else (1.0, 0.0, 0.0))
        Lg, Wg, Hg = np.maximum(Qg.max(0) - Qg.min(0), 1e-12)
    plate_ratio, plate_reach = _plate_ratio(Qg, F, Lg, Wg, Hg)
    # half model evidence
    T, area, nrm = _faces(Q, F)
    cen = T.mean(1)
    side = []
    for yb in (lo[1], hi[1]):
        on = (np.abs(cen[:, 1] - yb) < 0.005 * W) & (np.abs(nrm[:, 1]) > 0.95)
        side.append(float(area[on].sum() / (L * H)))
    cap = max(side) if min(side) < 0.05 else 0.0           # a flat-sided van or box has it on both sides
    tol = 1e-6 * max(L, W, H)
    _, inv = np.unique(np.round(Q / tol).astype(np.int64), axis=0, return_inverse=True)   # weld duplicate vertices
    Fm = inv.reshape(-1)[F]
    e = np.sort(np.concatenate([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]]), 1)
    e = e[e[:, 0] != e[:, 1]]
    nv = int(inv.max()) + 1
    ue, cnt = np.unique(e[:, 0] * nv + e[:, 1], return_counts=True)          # 1-D keys: fast on millions of edges
    b = np.stack([ue[cnt == 1] // nv, ue[cnt == 1] % nv], 1)
    open_len = 0.0
    soup = len(b) >= 0.5 * max(len(ue), 1)            # most edges open: vertices not shared (triangle soup), not a cut
    if len(b) and not soup:
        Vm = np.zeros((nv, 3)); Vm[inv.reshape(-1)] = Q
        y0, y1 = Vm[b[:, 0], 1], Vm[b[:, 1], 1]
        seg = np.linalg.norm(Vm[b[:, 0]] - Vm[b[:, 1]], axis=1)
        for yb in (lo[1], hi[1]):
            on = (np.abs(y0 - yb) < 0.005 * W) & (np.abs(y1 - yb) < 0.005 * W)
            open_len = max(open_len, float(seg[on].sum() / L))
    narrow = W / L
    asym = _asymmetry(Q, F)
    evidence = ([f"open cut along one side plane ({open_len:.1f} x length)"] if open_len > HALF_OPEN_RATIO else []) + \
               ([f"flat wall on one side ({cap:.2f} x length x height)"] if cap > HALF_CAP_RATIO else []) + \
               ([f"width only {narrow:.2f} x length"] if narrow < HALF_NARROW else [])
    half = bool(evidence) and asym > HALF_ASYM
    return {"n_triangles": int(len(F)), "coarse": bool(len(F) < COARSE_TRIANGLES),
            "ground_plate": bool(plate_ratio >= PLATE_RATIO and plate_reach >= PLATE_REACH),
            "plate_ratio": round(plate_ratio, 3), "plate_reach": round(plate_reach, 3),
            "half_model": half, "half_evidence": evidence + ([f"not mirror-symmetric ({asym:.2f})"] if half else []),
            "asymmetry": round(asym, 3), "half_open_ratio": round(open_len, 3), "half_cap_ratio": round(cap, 3),
            "width_over_length": round(float(narrow), 3), "flow_off_axis": flow_off_axis(flow)}


# ---------------------------------------------------------------- checks
def unknown(exc):
    """Result of a check that could not run: full error to the log, only its type to the client."""
    log.warning("image gate: check failed: %r", exc)
    return {"verdict": "unknown", "car_score": None, "reasons": [f"image check error: {type(exc).__name__}"]}


def check_maps(nmaps, model=None, device=None, geo=None, pose_model=None):
    """Score normal maps drawn earlier (a caller can draw on the CPU outside its GPU lock and score inside it).
    geo: result of geo_checks() (or None); it is attached to the result for combine()."""
    try:
        m = model if model is not None else load_model()
        per_view, feat, dev = dino_features(nmaps, device)
        p, fam, fam_car = score(feat, m)
        if not np.isfinite(p):
            raise ValueError("non-finite car score")
        thr, version = float(m["threshold"]), str(m["version"])
    except Exception as exc:                                       # never block inference
        out = unknown(exc)
        out["geometry"] = geo
        return out
    car_like = p >= thr
    reasons = [] if car_like else [
        f"image check: does not look like a complete car (car score {p:.2f} < {thr:.2f}; most similar training shape: {fam})"]
    out = {"verdict": "car_like" if car_like else "not_car_like", "car_score": round(p, 3),
           "nearest_family": fam, "nearest_is_car": fam_car, "model": version, "device": dev, "reasons": reasons}
    try:
        labels = pose_views(per_view, pose_model)
        out["pose"] = {"ok": pose_ok(labels), "views": dict(zip(VIEW_NAMES, labels))}
    except Exception as exc:
        log.warning("image gate: pose check failed: %r", exc)
        out["pose"] = None
    out["geometry"] = geo
    return out


def check_mesh(vertices, faces, flow=(1.0, 0.0, 0.0), model=None, seed=0, device=None):
    try:
        geo = geo_checks(vertices, faces, flow)
    except Exception as exc:
        log.warning("image gate: geometry check failed: %r", exc)
        geo = None
    try:
        nmaps = normal_maps(vertices, faces, flow, seed)
    except Exception as exc:                                       # never block inference
        out = unknown(exc)
        out["geometry"] = geo
        return out
    return check_maps(nmaps, model, device, geo)


def warm_up(device=None):
    """Load DINO, model.npz and pose_model.npz once (call at service start: the first upload then does not pay
    ~3-20 s).  Returns the check of a 4.5 x 1.8 x 1.4 m box as a start-up self-test (expected: not_car_like)."""
    v = np.array([[x, y, z] for x in (0, 4.5) for y in (0, 1.8) for z in (0, 1.4)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    out = check_mesh(v, f, device=device)
    log.info("image gate warm-up: %s", {k: out.get(k) for k in ("verdict", "car_score", "device", "reasons")})
    return out


def _as_list(x):
    return [x] if isinstance(x, str) else list(x or [])


def combine(rule, image, geo=None):
    """Final upload verdict.  The rule verdict is kept, except that a rule 'full_car' becomes 'unsure' (+ reason) when
      - the pictures do not look like a complete car;
      - they look like a car that is not posed for the flow (upstream view must show the front, the top the roof);
      - the mesh carries a ground plate / floor, or is a symmetry half model (reported unless the pictures do not look
        like a car or the pose is known to be wrong: then these readings are not meaningful.  An image check that
        could not run, or a pose model that failed, still lets them through);
      - a flow vector is off the +x axis the aox_g3 field model was trained on.
    'unsure' makes the existing front-end badge appear (it shows when verdict != 'full_car').  A rule warning is never
    upgraded (a 'component' or 'unsure' keeps its verdict and only collects reasons, e.g. a units / scale-model hint
    when it looks like a car).  If the image check
    could not run ('unknown'), the geometry checks still apply.  geo defaults to image['geometry'].  Never raises."""
    out = dict(rule) if isinstance(rule, dict) else {"verdict": "unsure", "reasons": ["gate error: no rule result"]}
    if not isinstance(image, dict):
        image = {"verdict": "unknown", "car_score": None, "reasons": ["image check error: no result"]}
    if geo is None:
        geo = image.get("geometry")
    geo = geo if isinstance(geo, dict) else {}
    out["reasons"] = _as_list(out.get("reasons"))
    out["image_check"] = image
    full = out.get("verdict") == "full_car"
    coarse = (f" (mesh is coarse: {geo.get('n_triangles')} triangles, so this check is less reliable)"
              if geo.get("coarse") else "")
    extra, use_geo = [], True
    if image.get("verdict") == "not_car_like":
        use_geo = False
        if full:
            extra += [x + coarse for x in _as_list(image.get("reasons"))]
    elif image.get("verdict") == "car_like":
        pose = image.get("pose") if isinstance(image.get("pose"), dict) else {}
        if pose.get("ok") is False:
            use_geo = False                                    # plate / half readings assume the right axes
            seen = pose.get("views") or {}
            got = ", ".join(f"{VIEW_NAMES[i]} it looks like the {seen.get(VIEW_NAMES[i])} (expected {POSE_EXPECT[i]})"
                            for i in POSE_VIEWS if seen.get(VIEW_NAMES[i]) != POSE_EXPECT[i])
            extra.append(f"pose check: looks like a car, but not posed for this flow direction ({got}); the nose must "
                         "face the flow and the roof must point up" + coarse)
        if out.get("verdict") == "component":
            out["reasons"].append("image check: looks like a complete car; if it is full size, check the file units "
                                  "(only metres and millimetres are recognised) or whether it is a scale model")
    if use_geo:
        if geo.get("ground_plate"):
            extra.append(f"geometry: a ground plate or floor seems to be part of the upload (flat area at the bottom "
                         f"{geo.get('plate_ratio')} x the footprint); upload the car only")
        if geo.get("half_model"):
            extra.append("geometry: looks like a symmetry half model (" + "; ".join(_as_list(geo.get("half_evidence")))
                         + "); the model expects the whole car")
    if geo.get("flow_off_axis"):
        extra.append("flow: the field model was trained with the flow along +x only; rotate the car so that the flow "
                     "is +x instead of turning the flow")
    if extra:
        out["reasons"] += extra
        if full:
            out["verdict"] = "unsure"
    return out


def check_stl(path, flow=(1.0, 0.0, 0.0), model=None, device=None):
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    return check_mesh(mesh.vertices, mesh.faces, flow, model=model, device=device)


if __name__ == "__main__":
    import json
    import sys

    for arg in sys.argv[1:]:
        print(json.dumps({"path": arg, **check_stl(arg)}, ensure_ascii=False))
