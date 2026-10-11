#!/usr/bin/env python3
"""G1(OpenFOAM 수반 최적화) 작업 결과 → G3(DoMINO) 학습 사례 (2026-10-08).

사용자: "G1 결과 써도 된다. G2 는 버리자." G1 prod 작업 목록은 AOX DB 질의 (prod-g1-project-jobs.csv),
결과는 작업 output/vtp/<메쉬>/02-primalAdjoint/VTK/02-primalAdjoint_<사이클>/boundary/<패치>.vtp 를
fetch.sh 로 받은 폴더 (<job_dir>/vtp/...).

G1 표면 파일에서 읽는 것:
  pMean (셀, 운동학 압력 m²/s², 출구 p = 0) — 유일한 힘 장. **벽 전단은 저장되지 않는다** → 0 으로 쓰고
  conditions 의 g1.friction_known = false 로 표시 (학습에서 전단 채널을 빼야 한다). su2_cd/su2_cl 은 압력 몫만.
  inlet.vtp 의 UMean → 유속 (prod 는 30 m/s).
G1 은 반쪽 차 (y ≤ 0, 대칭면) → 거울로 붙여 전체 차. OpenFOAM 경계면 법선은 유체 밖(차 안) 방향이라 꼭짓점
순서를 뒤집어 차 바깥 법선으로 쓴다.

해상도: G1 반쪽 차는 56만(GT-R)~200만(Supra) 다각형 → 삼각형으로 쪼개고 거울하면 220만~800만. 그대로는 서버
디스크에 못 올리므로 메쉬마다 첫 사이클 반쪽 표면을 이차 오차 감축(vtkQuadricDecimation)으로 --target 삼각형까지
줄인 "기준 줄인 면" 하나를 만들고, 같은 메쉬의 모든 사이클에 같은 위상으로 옮긴다:
  꼭짓점 위치 = 줄인 면 꼭짓점 + 가장 가까운 원래 꼭짓점의 사이클 변위 (같은 메쉬 안 사이클은 원래 셀 번호가 같다)
  압력 = 원래 삼각형 중심을 가장 가까운 줄인 삼각형에 배정 (첫 사이클 위치로 한 번) → 면적 가중 평균, 빈 칸은
         가장 가까운 원래 셀 값
그래서 같은 메쉬 안 사이클끼리는 줄인 면에서도 셀 번호가 그대로 짝이다 (finetune --pair-map auto 가 같은 번호로 씀).
원래 해상도 적분과 줄인 면 적분을 둘 다 적어 감축 오차를 본다 (특히 ΔCd).

좌표: 작업마다 첫 메쉬 첫 사이클(전체 차)의 면적 중심 x,y → (1.562, 0), 최저점 z → −0.32
(align_case_frames.py 와 같은 기준). 같은 작업의 모든 사이클에 같은 이동 — 짝 사이 위치 차이 = 실제 변형만.

    python g1_to_g3.py job <job_dir> <out_root> [--target 250000]
    python g1_to_g3.py all <g1_cases_dir> <out_root> [--workers 8]

run_id = 100000 + 작업번호·100 + (메쉬−1)·20 + 사이클. 짝은 <out_root>/g1_pairs.json, 같은 형상 다른 메쉬
(메쉬 m−1 마지막 사이클 → 메쉬 m 첫 사이클) 은 g1_remesh.json (메쉬 잡음 확인용).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

TARGET_CENTROID_XY = (1.562, 0.0)
TARGET_GROUND_Z = -0.32
DOMAIN_PATCHES = ("inlet", "outlet", "lowerWall", "upperWall", "sidewall", "sym", "frontAndBack")
MIN_HALF_CELLS = 50_000          # 이보다 작은 작업은 시험용 깨진 메쉬 (gtr35/nismo 548 셀 등)
FRONTAL_PIXEL = 0.005            # 정면 면적 래스터 칸 (m)
MIN_TRI_AREA = 1e-8              # m² (0.01 mm²) — 이보다 작은 삼각형은 버림
HALF_Y_TOL = 0.02                # 반쪽 차가 대칭면을 이만큼 (m) 넘는 것은 허용 (원래 STL 이 정확히 안 잘린 작업)


# ---------------------------------------------------------------- 읽기

def read_vtp(path):
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    r = vtkXMLPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def poly_arrays(poly):
    from vtkmodules.util.numpy_support import vtk_to_numpy as v2n
    pts = v2n(poly.GetPoints().GetData()).astype(np.float64)
    cells = poly.GetPolys()
    off = v2n(cells.GetOffsetsArray()).astype(np.int64)
    conn = v2n(cells.GetConnectivityArray()).astype(np.int64)
    return pts, off, conn


def fan_triangles(off, conn):
    """다각형 → 부채꼴 삼각형. 반환 (tri[m,3], parent[m])."""
    k = np.diff(off)
    tris, parent = [], []
    for kk in np.unique(k):
        idx = np.nonzero(k == kk)[0]
        start = off[idx]
        for i in range(1, kk - 1):
            tris.append(np.stack([conn[start], conn[start + i], conn[start + i + 1]], 1))
            parent.append(idx)
    tri = np.concatenate(tris)
    par = np.concatenate(parent)
    order = np.argsort(par, kind="stable")
    return tri[order], par[order]


def car_patches(boundary_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(boundary_dir, "*.vtp"))):
        name = os.path.basename(f)[:-4]
        if name.startswith(DOMAIN_PATCHES):
            continue
        out.append(f)
    return out


def read_cycle(boundary_dir):
    """한 사이클의 차 패치를 합친 반쪽 표면: 점, 삼각형(차 바깥 법선 순서), 삼각형 압력, 패치 번호."""
    from vtkmodules.util.numpy_support import vtk_to_numpy as v2n
    P, T, p, pid, names = [], [], [], [], []
    base = 0
    for j, f in enumerate(car_patches(boundary_dir)):
        poly = read_vtp(f)
        pts, off, conn = poly_arrays(poly)
        tri, par = fan_triangles(off, conn)
        pm = v2n(poly.GetCellData().GetArray("pMean")).astype(np.float64)
        P.append(pts)
        T.append(tri[:, ::-1] + base)          # OpenFOAM 법선(유체 밖=차 안) → 뒤집어 차 바깥
        p.append(pm[par])
        pid.append(np.full(len(tri), j, np.uint8))
        names.append(os.path.basename(f)[:-4])
        base += len(pts)
    return dict(P=np.concatenate(P), T=np.concatenate(T), p=np.concatenate(p), pid=np.concatenate(pid), names=names)


def inlet_speed(boundary_dir):
    from vtkmodules.util.numpy_support import vtk_to_numpy as v2n
    f = os.path.join(boundary_dir, "inlet.vtp")
    if not os.path.exists(f):
        return None, None
    poly = read_vtp(f)
    U = v2n(poly.GetCellData().GetArray("UMean"))
    pin = v2n(poly.GetCellData().GetArray("pMean"))
    return float(np.linalg.norm(U, axis=1).mean()), float(pin.mean())


# ---------------------------------------------------------------- 기하

def tri_geom(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2.0 * area, 1e-30)[:, None]
    return (a + b + c) / 3.0, n, area


def half_forces(P, T, p):
    """반쪽 차 압력 힘 (운동학, m⁴/s²): −Σ p n A. 전체 차 = x·z 성분 2배."""
    _, n, A = tri_geom(P, T)
    return -(p[:, None] * n * A[:, None]).sum(0)


def mirror(P, T, *fields):
    """y → −y 로 붙인다. 뒤집힌 쪽은 꼭짓점 순서를 바꿔 바깥 법선 유지."""
    Pm = P * np.array([1.0, -1.0, 1.0])
    T2 = np.concatenate([T, T[:, ::-1] + len(P)])
    return (np.concatenate([P, Pm]), T2) + tuple(np.concatenate([f, f]) for f in fields)


def frontal_area_half(P, T, h=FRONTAL_PIXEL):
    """반쪽 차 (y ≤ 0) 의 y–z 투영 면적. 큰 삼각형은 채워 그리고 작은 것은 중심 칸, 끝으로 구멍 채움."""
    from scipy import ndimage
    from skimage.draw import polygon as draw_polygon
    yz = P[:, 1:3]
    lo = yz.min(0) - 2 * h
    ij = (yz - lo) / h
    shape = tuple((np.ceil(ij.max(0)) + 3).astype(int))
    img = np.zeros(shape, bool)
    tri = ij[T]
    span = tri.max(1) - tri.min(1)
    big = (span > 1.0).any(1)
    for t in tri[big]:
        rr, cc = draw_polygon(t[:, 0], t[:, 1], shape=shape)
        img[rr, cc] = True
    c = np.floor(tri[~big].mean(1)).astype(int)
    img[c[:, 0], c[:, 1]] = True
    v = np.floor(ij).astype(int)
    img[v[:, 0], v[:, 1]] = True
    img = ndimage.binary_closing(img, iterations=2)
    img = ndimage.binary_fill_holes(img)
    return float(img.sum() * h * h)


def decimate(P, T, target):
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy as v2n
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkQuadricDecimation, vtkTriangleFilter
    if len(T) <= target:
        return P.copy(), drop_degenerate(P, T)
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P), deep=True))
    ca = vtkCellArray()
    off = np.arange(0, 3 * len(T) + 1, 3, dtype=np.int64)
    ca.SetData(numpy_to_vtkIdTypeArray(off, deep=True),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(T.ravel(), dtype=np.int64), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(ca)
    clean = vtkCleanPolyData()                 # 패치 이음매의 같은 점을 붙여 닫힌 면으로 (경계는 대칭면만)
    clean.SetInputData(poly)
    clean.SetTolerance(0.0)
    q = vtkQuadricDecimation()
    q.SetInputConnection(clean.GetOutputPort())
    q.SetTargetReduction(1.0 - target / float(len(T)))
    q.VolumePreservationOn()
    tf = vtkTriangleFilter()
    tf.SetInputConnection(q.GetOutputPort())
    tf.Update()
    out = tf.GetOutput()
    Pd = v2n(out.GetPoints().GetData()).astype(np.float64)
    Td = v2n(out.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    return Pd, drop_degenerate(Pd, Td)


def drop_degenerate(P, T, min_area=MIN_TRI_AREA):
    """감축이 남긴 면적 0 삼각형을 뺀다 — 법선이 0 이라 DoMINO 예측이 NaN 이 된다 (10/8 시험 판)."""
    _, _, A = tri_geom(P, T)
    ok = (A > min_area) & (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return T[ok]


class Transfer:
    """메쉬 첫 사이클(원래 반쪽 면) → 줄인 반쪽 면 대응. 같은 메쉬 모든 사이클에 그대로 쓴다."""

    def __init__(self, src, Pd, Td):
        from scipy.spatial import cKDTree
        self.P0 = src["P"]
        self.Pd, self.Td = Pd, Td
        cs, ns, _ = tri_geom(src["P"], src["T"])
        cd, nd, _ = tri_geom(Pd, Td)
        self.nn_vert = cKDTree(src["P"]).query(Pd)[1]          # 줄인 꼭짓점 → 원래 꼭짓점
        # 가장 가까운 것 중 법선이 같은 쪽인 삼각형으로 — 얇은 날개에서 윗면 압력이 아랫면에 섞이지 않게
        # (10/8: 법선 안 보고 배정하면 Supra 다단 날개 짝 ΔCd 가 원래 해상도보다 20~70 % 작았다)
        self.assign = self._match(cs, ns, cKDTree(cd), nd)     # 원래 삼각형 → 줄인 삼각형
        self.nn_cell = self._match(cd, nd, cKDTree(cs), ns)    # 줄인 삼각형 → 원래 삼각형 (빈 칸 채움)
        self.empty = np.bincount(self.assign, minlength=len(Td)) == 0

    @staticmethod
    def _match(c_from, n_from, tree_to, n_to, k=12, min_dot=0.3):
        _, j = tree_to.query(c_from, k=k)
        dots = np.einsum("ij,ikj->ik", n_from, n_to[j])
        good = dots > min_dot
        first = np.argmax(good, axis=1)                        # 가까운 순서로 첫 같은 쪽
        pick = j[np.arange(len(j)), first]
        none = ~good.any(1)
        pick[none] = j[none, 0]                                # 같은 쪽이 없으면 가장 가까운 것
        return pick

    def apply(self, src):
        if len(src["P"]) != len(self.P0):
            raise ValueError("같은 메쉬인데 점 수가 다르다")
        disp = src["P"] - self.P0
        Pd = self.Pd + disp[self.nn_vert]
        _, _, A = tri_geom(src["P"], src["T"])
        num = np.bincount(self.assign, weights=A * src["p"], minlength=len(self.Td))
        den = np.bincount(self.assign, weights=A, minlength=len(self.Td))
        p = np.where(self.empty, src["p"][self.nn_cell], num / np.maximum(den, 1e-30))
        return Pd, p, disp


# ---------------------------------------------------------------- 쓰기

def write_case(out_root, run_id, P, T, pk, cond):
    import pyvista as pv
    import trimesh
    run_dir = Path(out_root) / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    poly = pv.PolyData(P.astype(np.float32), np.hstack([np.full((len(T), 1), 3), T]).ravel())
    poly.cell_data["pMeanTrim"] = pk.astype(np.float32)
    poly.cell_data["wallShearStressMeanTrim"] = np.zeros((len(T), 3), np.float32)
    poly.save(run_dir / f"boundary_{run_id}.vtp")
    trimesh.Trimesh(P, T, process=False).export(run_dir / f"drivaer_{run_id}.stl")
    (run_dir / f"conditions_{run_id}.json").write_text(json.dumps(cond, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- 작업 하나

def cycles_of(job_dir):
    out = {}
    for d in glob.glob(os.path.join(job_dir, "vtp", "*", "02-primalAdjoint", "VTK", "02-primalAdjoint_*", "boundary")):
        m = re.search(r"/vtp/(\d+)/02-primalAdjoint/VTK/02-primalAdjoint_(\d+)/boundary$", d)
        out.setdefault(int(m.group(1)), {})[int(m.group(2))] = d
    return {m: dict(sorted(c.items())) for m, c in sorted(out.items())}


def convert_job(job_dir, out_root, target=250_000, log=print):
    tag = os.path.basename(os.path.normpath(job_dir))
    job_num = int(tag.rsplit("_", 1)[1])
    meshes = cycles_of(job_dir)
    if not meshes:
        log(f"[g1_to_g3] {tag}: 사이클 없음 — 건너뜀")
        return []
    first = next(iter(next(iter(meshes.values())).values()))
    base_src = read_cycle(first)
    if len(base_src["T"]) < MIN_HALF_CELLS:
        log(f"[g1_to_g3] {tag}: 반쪽 삼각형 {len(base_src['T']):,} < {MIN_HALF_CELLS:,} — 시험용 메쉬로 보고 건너뜀")
        return []
    y_max = float(base_src["P"][:, 1].max())
    if y_max > HALF_Y_TOL or base_src["P"][:, 1].min() > -0.05:
        raise SystemExit(f"{tag}: 반쪽 차가 아니다 (y {base_src['P'][:, 1].min():.3f}~{y_max:.3f})")
    U, p_inlet = inlet_speed(first)
    U = U or 30.0
    q = 0.5 * U * U

    # 작업 기준: 전체 차 면적 중심·최저점, 정면 면적 (첫 메쉬 첫 사이클)
    Pf, Tf = mirror(base_src["P"], base_src["T"])
    c, _, A = tri_geom(Pf, Tf)
    centroid = (c * A[:, None]).sum(0) / A.sum()
    shift = np.array([TARGET_CENTROID_XY[0] - centroid[0], TARGET_CENTROID_XY[1] - centroid[1],
                      TARGET_GROUND_Z - Pf[:, 2].min()])
    a_ref = 2.0 * frontal_area_half(base_src["P"], base_src["T"])

    recs = []
    for m, cyc in meshes.items():
        # 1차: 사이클마다 줄인 면으로 옮기고 원래 해상도 힘을 잰다 (원래 면은 바로 버림)
        tr, done = None, []
        for cnum, bdir in cyc.items():
            src = base_src if bdir == first else read_cycle(bdir)
            if tr is None:
                Pd0, Td = decimate(src["P"], src["T"], target)
                tr = Transfer(src, Pd0, Td)
                n_half_src = len(src["T"])
            Pd, pd, disp = tr.apply(src)
            Ff = 2.0 * half_forces(src["P"], src["T"], src["p"])
            dmag = np.linalg.norm(disp, axis=1)
            done.append(dict(cnum=cnum, bdir=bdir, Pd=Pd, pd=pd, Ff=Ff, names=src["names"], n_src=len(src["T"]),
                             dmax=float(1000 * dmag.max()), drms=float(1000 * np.sqrt((dmag ** 2).mean()))))
            del src
        # 어느 사이클에서든 찌그러지는 삼각형은 같은 메쉬 전체에서 뺀다 (셀 번호를 사이클끼리 맞추려고)
        ok = np.ones(len(Td), bool)
        for d in done:
            ok &= tri_geom(d["Pd"], Td)[2] > MIN_TRI_AREA
        Tk = Td[ok]
        for d in done:
            cnum, bdir = d["cnum"], d["bdir"]
            Pd, pd = d["Pd"], d["pd"][ok]
            run_id = 100000 + job_num * 100 + (m - 1) * 20 + cnum
            # 원래 해상도 / 줄인 면 압력 힘 (반쪽 ×2 = 전체, 기준 면적도 전체)
            Ff = d["Ff"]
            Fd = 2.0 * half_forces(Pd, Tk, pd)
            cd_f, cl_f = Ff[0] / (q * a_ref), Ff[2] / (q * a_ref)
            cd_d, cl_d = Fd[0] / (q * a_ref), Fd[2] / (q * a_ref)
            Pm, Tm, pm = mirror(Pd, Tk, pd)
            Pm = Pm + shift
            cond = {
                "speed": U, "velocity_world": [U, 0.0, 0.0], "mach": None, "aoa": 0.0, "sideslip": 0.0,
                "density": 1.225, "ref_area": a_ref, "su2_cd": cd_d, "su2_cl": cl_d, "flow_aligned": True,
                "source": "g1", "source_vtu": os.path.abspath(bdir), "source_cfg": None,
                "g1": {
                    "job": tag, "job_num": job_num, "mesh": m, "cycle": cnum,
                    "patches": d["names"], "friction_known": False,
                    "pressure_cd_full_res": cd_f, "pressure_cl_full_res": cl_f,
                    "pressure_cd": cd_d, "pressure_cl": cl_d,
                    "half_tris_full_res": int(d["n_src"]), "tris": int(len(Tm)),
                    "dropped_collapsed_tris": int((~ok).sum()), "half_y_max_m": y_max,
                    "frame_shift_m": shift.tolist(), "p_inlet_kin": p_inlet, "q_kin": q,
                    "disp_from_mesh_cycle1_max_mm": d["dmax"], "disp_from_mesh_cycle1_rms_mm": d["drms"],
                    "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            }
            write_case(out_root, run_id, Pm, Tm, pm, cond)
            recs.append(dict(run_id=run_id, job=tag, mesh=m, cycle=cnum, cd_full=cd_f, cl_full=cl_f,
                             cd=cd_d, cl=cl_d, disp_max_mm=d["dmax"], disp_rms_mm=d["drms"], tris=int(len(Tm))))
        log(f"[g1_to_g3] {tag} 메쉬 {m}: 사이클 {len(cyc)}, 반쪽 {n_half_src:,} → 전체 {len(Tk) * 2:,} 삼각형 "
            f"(찌그러져 뺀 {(~ok).sum()}), Cd(압력) " + " ".join(f"{r['cd']:.4f}" for r in recs if r["mesh"] == m))
    log(f"[g1_to_g3] {tag}: U {U:.1f} m/s, 정면 {a_ref:.3f} m², 이동 {np.round(shift, 3).tolist()}")
    return recs


def pairs_from(recs):
    """같은 메쉬 첫 사이클 → 나머지 (같은 셀 번호), 메쉬 m−1 마지막 → m 첫 (같은 형상, 다른 메쉬)."""
    pairs, remesh = [], []
    by = {}
    for r in recs:
        by.setdefault((r["job"], r["mesh"]), []).append(r)
    for (job, m), rs in sorted(by.items()):
        rs.sort(key=lambda r: r["cycle"])
        b = rs[0]
        for v in rs[1:]:
            pairs.append(dict(base=b["run_id"], variant=v["run_id"], job=job, mesh=m, cycle=v["cycle"],
                              dcd=v["cd"] - b["cd"], dcd_full=v["cd_full"] - b["cd_full"],
                              dcl=v["cl"] - b["cl"], dcl_full=v["cl_full"] - b["cl_full"],
                              dcd_pct=100 * (v["cd"] / b["cd"] - 1), disp_max_mm=v["disp_max_mm"],
                              disp_rms_mm=v["disp_rms_mm"], same_cells=True))
        prev = by.get((job, m - 1))
        if prev:
            a = max(prev, key=lambda r: r["cycle"])
            remesh.append(dict(prev=a["run_id"], next=b["run_id"], job=job, mesh=m,
                               dcd=b["cd"] - a["cd"], dcd_full=b["cd_full"] - a["cd_full"],
                               dcl=b["cl"] - a["cl"]))
    return pairs, remesh


def recs_from_conditions(out_root):
    """run_*/conditions_*.json 에서 색인을 다시 만든다 (작업마다 따로 돌려도 겹쳐 쓰지 않게)."""
    recs = []
    for f in sorted(glob.glob(os.path.join(out_root, "run_*", "conditions_*.json"))):
        c = json.load(open(f))
        g = c.get("g1")
        if not g:
            continue
        recs.append(dict(run_id=int(os.path.basename(f)[11:-5]), job=g["job"], mesh=g["mesh"], cycle=g["cycle"],
                         cd_full=g["pressure_cd_full_res"], cl_full=g["pressure_cl_full_res"], cd=c["su2_cd"],
                         cl=c["su2_cl"], disp_max_mm=g["disp_from_mesh_cycle1_max_mm"],
                         disp_rms_mm=g["disp_from_mesh_cycle1_rms_mm"], tris=g["tris"]))
    return recs


def write_index(out_root):
    recs = recs_from_conditions(out_root)
    json.dump(recs, open(os.path.join(out_root, "g1_index.json"), "w"), indent=1, ensure_ascii=False)
    pairs, remesh = pairs_from(recs)
    json.dump(pairs, open(os.path.join(out_root, "g1_pairs.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(remesh, open(os.path.join(out_root, "g1_remesh.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[g1_to_g3] 사례 {len(recs)} (작업 {len({r['job'] for r in recs})}), 짝 {len(pairs)}, "
          f"메쉬 사이 {len(remesh)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("job_dir"); j.add_argument("out_root")
    j.add_argument("--target", type=int, default=250_000, help="반쪽 차 줄인 삼각형 수 (전체는 2배)")
    a_ = sub.add_parser("all", help="작업마다 따로 프로세스 (하나가 죽어도 나머지 계속), 끝난 작업은 건너뜀")
    a_.add_argument("cases_dir"); a_.add_argument("out_root")
    a_.add_argument("--target", type=int, default=250_000)
    a_.add_argument("--workers", type=int, default=8)
    i_ = sub.add_parser("index")
    i_.add_argument("out_root")
    a = ap.parse_args(argv)
    os.makedirs(a.out_root, exist_ok=True)
    status_dir = os.path.join(a.out_root, "jobs")
    os.makedirs(status_dir, exist_ok=True)
    if a.cmd == "job":
        tag = os.path.basename(os.path.normpath(a.job_dir))
        recs = convert_job(a.job_dir, a.out_root, a.target)
        json.dump({"job": tag, "cases": len(recs), "status": "ok" if recs else "skip"},
                  open(os.path.join(status_dir, f"{tag}.json"), "w"))
    elif a.cmd == "index":
        write_index(a.out_root)
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        jobs = sorted(d for d in glob.glob(os.path.join(a.cases_dir, "*_*"))
                      if os.path.isdir(d) and os.path.exists(os.path.join(d, ".done"))
                      and not os.path.exists(os.path.join(status_dir, os.path.basename(d) + ".json")))
        log_dir = os.path.join(a.out_root, "logs")
        os.makedirs(log_dir, exist_ok=True)

        def run(d):
            tag = os.path.basename(d)
            with open(os.path.join(log_dir, f"{tag}.log"), "w") as fh:
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), "job", d, a.out_root,
                                     "--target", str(a.target)], stdout=fh, stderr=subprocess.STDOUT).returncode
            print(f"[g1_to_g3] {time.strftime('%H:%M:%S')} {tag} rc={rc}", flush=True)
            return rc

        print(f"[g1_to_g3] 남은 작업 {len(jobs)}", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            rcs = list(ex.map(run, jobs))
        print(f"[g1_to_g3] 실패 {sum(rc != 0 for rc in rcs)}", flush=True)
        write_index(a.out_root)


if __name__ == "__main__":
    main()
