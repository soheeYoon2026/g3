"""아무 차에나 쓰는 영역 변형 모드 5개 (2026-10-10) — G3 모드 추천용.

LES 로 검증한 GT-R 모드(les-docker-image/src/shape_lapmap.py spec_gtr_tail + shape_bo.front_dam_disp)를 차 길이
비율로 일반화했다. G3 짝 학습 모델 g1_E 가 이 모드 공간의 처음 보는 형상 16개에서 항력 증감 방향 10/10 (|Δ| ≥ 1 %).
  taper_side    꼬리 끝 둘레를 차 가운데 쪽으로 (−y 비례)            LES +0.1 % (최대 140 mm, GT-R)
  taper_top     꼬리 끝 둘레의 위쪽을 아래로 (기준 높이 위 비례)       LES −2.1 %
  taper_bottom  꼬리 끝 둘레의 아래쪽을 위로                          LES +0.8 %
  extend        꼬리 끝을 뒤로                                        LES −1.0 % (최대 100 mm)
  front_dam     앞 20 %·아래 22 % 를 아래로 (8월 식, 실제 최대 = 진폭/2) LES ~0 %, 다운포스 ↑
꼬리 네 모드는 같은 가중치 하나(꼬리 끝 3.5 % 둘레 = 1, 문 아래 띠·다른 덩어리 둘레 = 0, 그 사이 공간 라플라스 + σ 가우스)에
방향만 다르다 — 얇은 부위가 통째로 움직이고 꼬리 끝이 가장 많이 움직이는 매끈한 테이퍼.

좌표: 흐름 +x, 앞 = −x 끝, 지면 = 최저점, 좌우 대칭 가운데 = 본체 y 중앙. 내부는 mm. 길이 4.7 m 기준 값(GT-R)을
차 길이 비율 s = L / 4.7 m 로 늘리고 줄인다 (진폭 범위·격자·고정 거리).
"""
from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage
from scipy.spatial import cKDTree

REF_LENGTH_MM = 4700.0
MODES = ("taper_side", "taper_top", "taper_bottom", "extend", "front_dam")
BOUNDS_REF_MM = {"taper_side": 140.0, "taper_top": 140.0, "taper_bottom": 140.0, "extend": 100.0, "front_dam": 80.0}
OTHER_MIN_FACES = 1000


def _cos_w(u):
    u = np.clip(u, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def split_parts(mesh):
    """(본체, 나머지 덩어리). 본체 = 면이 가장 많은 덩어리 (붙어 있는 한 덩어리 STL 이면 나머지는 없다)."""
    parts = sorted(mesh.split(only_watertight=False), key=lambda p: -len(p.faces))
    return parts[0], parts[1:]


class ModeShapes:
    """STL(흐름 +x 로 돌린 좌표) 하나에서 모드 가중치를 한 번 풀고, 진폭 [mm, 차 길이 비율 반영 전 GT-R 기준] → 변형 면."""

    def __init__(self, mesh, unit_to_mm=None, h_ref=40.0, sigma_ref=80.0, margin_ref=240.0):
        import trimesh
        self._tm = trimesh
        V = np.asarray(mesh.vertices, float)
        ext = np.ptp(V, axis=0).max()
        self.unit_to_mm = unit_to_mm or (1000.0 if ext < 50.0 else 1.0)       # 50 보다 작으면 m 로 본다
        self.mesh_mm = trimesh.Trimesh(V * self.unit_to_mm, np.asarray(mesh.faces), process=False)
        self.body, self.others = split_parts(self.mesh_mm)
        Vb = np.asarray(self.body.vertices, float)
        self.lo, self.hi = self.mesh_mm.bounds                   # 전체 (바퀴·윙 포함) — 앞 립·지면 기준
        self.blo, self.bhi = Vb.min(0), Vb.max(0)                 # 차체 — 꼬리 위치·크기 비율 기준 (GT-R spec 과 같음;
        self.L = float(self.bhi[0] - self.blo[0])                 #  Supra 처럼 윙이 차체 뒤로 나가도 꼬리를 찾게)
        self.s = self.L / REF_LENGTH_MM
        self.yc = 0.5 * float(Vb[:, 1].min() + Vb[:, 1].max())
        # 진폭 상한: 작은 차는 길이 비례로 줄이고, 큰 차도 학습·검증 범위(GT-R 140/100 mm)는 넘지 않는다
        # (10/10: GT-R 은 s = 1.07 로 149.6 mm 까지 변형 → G3 −4.41 % 대 LES −2.74 %, 학습 범위 밖 외삽)
        self.bounds = {k: v * min(self.s, 1.0) for k, v in BOUNDS_REF_MM.items()}
        self.W, self.dirs, self.info = self._tail_weights(Vb, np.asarray(self.body.vertex_normals),
                                                          h_ref * self.s, sigma_ref * self.s, margin_ref * self.s)
        self.V0 = Vb

    # ── 꼬리 가중치 (shape_lapmap.build_volume + spec_gtr_tail 일반화) ──────────────
    def _tail_weights(self, V, N, h, sigma, margin):
        t = (V[:, 0] - self.blo[0]) / self.L
        z = V[:, 2] - self.lo[2]                                   # 지면 위 높이
        H = float(self.hi[2] - self.lo[2])
        big = [o for o in self.others if len(o.faces) >= OTHER_MIN_FACES]
        dist = cKDTree(np.vstack([o.vertices for o in big])).query(V)[0] if big else np.full(len(V), np.inf)
        door_band = (t > 0.40) & (t < 0.55) & (z < 0.55 * H)       # 차 가운데 아랫부분 = 고정 (앞뒤 변형을 가른다)
        # 다른 덩어리(바퀴·윙)에서 160 mm 밖이 기본 (GT-R). 큰 윙이 꼬리에 붙은 차(Supra)는 꼬리가 남지 않아
        # 100 → 60 mm 로 줄여 본다 (고정 둘레는 그 거리의 3/8, GT-R 은 60/160).
        for far_mm in (160.0, 100.0, 60.0):
            near, far = dist < 0.375 * far_mm * self.s, dist > far_mm * self.s
            fixed = near | door_band
            ring = far & (t > 0.965) & ~fixed
            if ring.sum() >= 20:
                break
        else:
            raise ValueError(f"꼬리 끝 둘레 꼭짓점이 {int(ring.sum())}개뿐 — 변형할 꼬리를 못 찾음")
        yr = float(np.abs(V[ring, 1] - self.yc).max())
        zc = float(np.median(V[ring, 2]))
        zt, zb = float(V[ring, 2].max() - zc), float(zc - V[ring, 2].min())
        dirs = {"taper_side": ("inward", yr), "taper_top": ("ztop", zc, max(zt, 1.0)),
                "taper_bottom": ("zbot", zc, max(zb, 1.0)), "extend": (1.0, 0.0, 0.0)}
        lo = V.min(0) - margin
        shape = tuple(int(np.ceil(v)) + 1 for v in (V.max(0) + margin - lo) / h)
        n = int(np.prod(shape))
        ijk = lambda P: tuple(np.clip(np.rint((P - lo) / h).astype(int), 0, np.array(shape) - 1).T)
        lab = np.full(shape, -1, np.int8)                          # −1 자유, 0 고정(=0), 1 손잡이(=1)
        lab[ijk(V[fixed])] = 0
        lab[0, :, :] = lab[-1, :, :] = lab[:, 0, :] = lab[:, -1, :] = lab[:, :, 0] = lab[:, :, -1] = 0
        cell = ijk(V[ring])
        free = lab[cell] == -1
        lab[tuple(c[free] for c in cell)] = 1
        idxg = np.arange(n).reshape(shape)
        rows, cols = [], []
        for ax in range(3):
            a = np.moveaxis(idxg, ax, 0)
            rows.append(a[:-1].ravel()); cols.append(a[1:].ravel())
        r, c = np.concatenate(rows), np.concatenate(cols)
        Adj = sp.coo_matrix((np.ones(2 * len(r)), (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        Lg = (sp.diags(np.asarray(Adj.sum(1)).ravel()) - Adj).tocsr()
        labf = lab.ravel()
        C, Fr = np.where(labf != -1)[0], np.where(labf == -1)[0]
        wc = (labf[C] == 1).astype(float)
        AFF = Lg[Fr][:, Fr].tocsr()
        rhs = np.asarray(-(Lg[Fr][:, C] @ wc)).ravel()
        try:
            x, info = spla.cg(AFF, rhs, rtol=1e-7, maxiter=20000, M=sp.diags(1.0 / AFF.diagonal()))
        except TypeError:
            x, info = spla.cg(AFF, rhs, tol=1e-7, maxiter=20000, M=sp.diags(1.0 / AFF.diagonal()))
        g = np.zeros(n)
        g[C] = wc
        g[Fr] = x
        g = ndimage.gaussian_filter(g.reshape(shape), sigma / h, mode="nearest")
        w = ndimage.map_coordinates(g, ((V - lo) / h).T, order=1, mode="nearest")
        w = np.clip(w / max(w[ring].max(), 1e-9), 0.0, 1.0)
        info = {"grid": list(shape), "h_mm": h, "sigma_mm": sigma, "ring_vertices": int(ring.sum()),
                "fixed_vertices": int(fixed.sum()), "other_parts": len(big), "cg_info": int(info), "far_mm": far_mm * self.s,
                "length_mm": self.L, "scale": self.s}
        return w, dirs, info

    def _direction(self, e, V):
        d = np.zeros_like(V, dtype=float)
        if e[0] == "inward":
            d[:, 1] = -(V[:, 1] - self.yc) / float(e[1])
        elif e[0] == "ztop":
            d[:, 2] = -np.maximum(V[:, 2] - e[1], 0.0) / e[2]
        elif e[0] == "zbot":
            d[:, 2] = np.maximum(e[1] - V[:, 2], 0.0) / e[2]
        else:
            d[:] = np.asarray(e, float)
        return d

    def displacement(self, amps: dict) -> np.ndarray:
        """amps: 모드 → 진폭 [mm, 이 차 기준 (self.bounds 안)]."""
        V = self.V0
        d = np.zeros_like(V)
        for k in ("taper_side", "taper_top", "taper_bottom", "extend"):
            a = float(amps.get(k, 0.0))
            if a:
                d += a * self.W[:, None] * self._direction(self.dirs[k], V)
        a = float(amps.get("front_dam", 0.0))
        if a:
            x = (V[:, 0] - self.lo[0]) / (self.hi[0] - self.lo[0])
            z = (V[:, 2] - self.lo[2]) / (self.hi[2] - self.lo[2])
            d[:, 2] -= a * _cos_w((0.20 - x) / 0.20) * _cos_w((0.22 - z) / 0.22)
        return d

    def build(self, amps: dict):
        """변형한 전체 면 (원래 단위) 과 품질 지표."""
        d = self.displacement(amps)
        nb = self._tm.Trimesh(self.V0 + d, self.body.faces, process=False)
        flipped = np.einsum("ij,ij->i", self.body.face_normals, nb.face_normals) < 0.0
        full = self._tm.util.concatenate([nb] + list(self.others))
        full = self._tm.Trimesh(np.asarray(full.vertices) / self.unit_to_mm, full.faces, process=False)
        # 지면(전체 최저점 = 바퀴 바닥) 아래로 차체가 내려가면 물리적으로 안 되는 형상 (낮은 차의 앞 립)
        clear = float((self.V0 + d)[:, 2].min() - self.lo[2])
        q = {"max_disp_mm": float(np.linalg.norm(d, axis=1).max()), "flipped_faces": int(flipped.sum()),
             "flipped_mm2": float(self.body.area_faces[flipped].sum()), "ground_clearance_mm": clear,
             "ground_hit": bool(clear < 5.0 * self.s and clear < float(self.V0[:, 2].min() - self.lo[2]))}
        return full, q


def describe():
    return json.dumps({k: BOUNDS_REF_MM[k] for k in MODES})
