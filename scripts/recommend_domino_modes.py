#!/usr/bin/env python
"""G3 영역 모드 추천 (2026-10-10, 사용자 "2번이 좋을 거 같은데").

점 하나를 누르는 국소 변형(recommend_domino_deformations) 대신, LES 로 검증한 영역 모드 5개(shape_modes: 꼬리 옆·위·아래
테이퍼, 꼬리 연장, 앞 립)의 진폭 조합을 G3 짝 모델(g1_E, 정렬 좌표)로 예측해 항력이 가장 많이 주는 조합을 고른다.
g1_E 는 이 모드 공간의 처음 보는 GT-R 형상에서 항력 증감 방향 10/10 (|Δ| ≥ 1 %), 오차 0.55 %p.

절차: 기준 + 모드별 최대 5 → 라틴 초입방체 조합 n 개 → 항력을 줄인 모드만 모은 조합(최대·절반) → 항력 % 순위.
모든 형상은 기준 형상의 좌표 이동량·기준 면적을 같이 써서 비교한다 (위치·면적 차이가 항력 변화로 새지 않게).
항력 % = 같은 기준 면적에서 Cd 비율 (g1_E 는 절대 Cd 를 약 절반으로 보지만 비율은 맞는다 — 기울기 0.88).

    python recommend_domino_modes.py --stl car.stl --checkpoint g1_E.pt --out DIR [--flow-axis +x] [--n-lhs 16]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.infer_domino_stl import orient  # noqa: E402
from scripts.shape_modes import MODES, ModeShapes  # noqa: E402

# 크기 보정 (2026-10-11): g1_E 의 항력 % 를 LES(빠른 평가) 쪽으로. 방향(부호)은 바꾸지 않게 원점을 지나는 직선을
# 감소·증가 쪽 따로 맞췄다 — LES ≈ b·G3. 범위 = ± z·σ (σ = 같은 형상들의 잔차 표준편차). 자료: 학습에 안 쓴 GT-R
# 형상 (g3p3 16, 빠른 BO 9, LES 판정 6, 추천 확인 판) — calibrate_modes.py 로 다시 맞출 수 있다.
CALIBRATION = {"method": "LES(fast) = b * G3 through the origin, separate slopes for reductions/increases; "
                         "range = +/- 1.645 sigma (90 %)",
               "b_neg": 0.882, "b_pos": 0.076, "sigma_pct": 0.77, "z": 1.645, "n_shapes": 36,
               "note": "Fitted on 36 unseen GT-R shapes incl. 5 LES checks of recommended combinations "
                       "(2026-10-11): 4 of 5 within the range; the miss was a side-taper-heavy shape "
                       "(G3 -2.3 % vs LES -0.3 %)."}


def calibrate(drag_pct):
    """G3 항력 % → (보정값, 낮은 쪽, 높은 쪽). NaN 은 그대로."""
    if not np.isfinite(drag_pct):
        return drag_pct, drag_pct, drag_pct
    b = CALIBRATION["b_neg"] if drag_pct < 0 else CALIBRATION["b_pos"]
    c = b * drag_pct
    h = CALIBRATION["z"] * CALIBRATION["sigma_pct"]
    return c, c - h, c + h


ORIENT_MAPS = {"+x": ((0, 1, 2), (1, 1, 1)), "-x": ((0, 1, 2), (-1, 1, 1)), "+y": ((1, 0, 2), (1, -1, 1)),
               "-y": ((1, 0, 2), (-1, 1, 1)), "+z": ((2, 1, 0), (1, 1, -1)), "-z": ((2, 1, 0), (-1, 1, 1))}


def unorient(points, axis):
    """orient 의 역: 모델 좌표(+x 흐름) → 사용자 좌표."""
    order, sign = ORIENT_MAPS[axis]
    out = np.empty_like(points)
    for i, j in enumerate(order):
        out[:, j] = points[:, i] * sign[i]
    return out


def sanitize(path):
    """STL(float32) 로 저장·정리하면 늘인 꼬리에 면적 0 삼각형이 생긴다 (DrivAer 연장 11개) → DoMINO 예측 NaN.
    엔진과 같은 정리(clean) 뒤 면적 0 면을 빼고 다시 저장한다. 뺀 면 수를 돌려준다."""
    import pyvista as pv
    m = pv.read(path).extract_surface(algorithm="dataset_surface").triangulate().clean()
    area = np.asarray(m.compute_cell_sizes(length=False, volume=False).cell_data["Area"])
    bad = ~(area > 1e-12)
    if bad.any():
        m = m.remove_cells(np.where(bad)[0]).extract_surface(algorithm="dataset_surface").clean()
        m.save(path)
    return int(bad.sum())


def lhs(n, k, rng):
    u = (np.argsort(rng.random((n, k)), axis=0) + rng.random((n, k))) / n
    return u


def main(engine=None, argv=None, on_progress=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stl", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flow-axis", default="+x")
    ap.add_argument("--density", type=float, default=1.225)
    ap.add_argument("--n-lhs", type=int, default=16)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--max-flip-mm2", type=float, default=60.0, help="뒤집힌 면 넓이가 이보다 크면 후보에서 뺀다")
    ap.add_argument("--with-front-dam", action="store_true",
                    help="앞 립 모드도 (기본 뺌: LES 항력 ~0 의 다운포스 모드인데 G3 예측이 검증 안 됨 — GT-R LES −1.2 %·"
                         "G3 +1.6 %, 바퀴가 차체와 한 덩어리인 STL 에서는 앞바퀴까지 지면 아래로 끌어내린다)")
    a = ap.parse_args(argv)
    import trimesh
    from scripts.domino_resident_engine import ResidentDominoEngine

    t0 = time.perf_counter()
    engine = engine or ResidentDominoEngine(a.checkpoint, align=True)
    if not getattr(engine, "align", False):
        raise SystemExit("모드 추천은 정렬 좌표 엔진(g1_E, align=True)에서만 검증됐다")
    a.out.mkdir(parents=True, exist_ok=True)
    src = trimesh.load(a.stl, force="mesh")
    model_mesh = trimesh.Trimesh(orient(np.asarray(src.vertices, float), a.flow_axis), src.faces, process=False)
    shapes = ModeShapes(model_mesh)
    t_modes = time.perf_counter() - t0
    bounds = shapes.bounds
    modes = [k for k in MODES if k != "front_dam" or a.with_front_dam]

    n_total = 1 + len([k for k in MODES if k != "front_dam" or a.with_front_dam]) + a.n_lhs + 2
    done = {"n": 0}

    def evaluate(label, amps, ref_area, shift, keep=False):
        done["n"] += 1
        if on_progress:
            on_progress(min(done["n"], n_total), n_total)
        full, q = shapes.build(amps)
        path = a.out / f"{label}.stl"
        full.export(path)                                   # 모델 좌표(+x) — 엔진에는 '+x' 로
        q["degenerate_removed"] = sanitize(path)
        prep = engine.prepare(path, "+x", shift=shift)
        path.unlink(missing_ok=True)                         # 후보 STL 은 바로 지운다 (GT-R 한 개 30 MB × 20여 개 — 서버 디스크)
        r = engine.predict_prepared(prep, a.density, ref_area)
        row = dict(label=label, amps={k: round(float(amps.get(k, 0.0)), 1) for k in MODES}, cd=r["cd"], cl=r["cl"],
                   quality=q)
        if keep:
            row["frame_shift"], row["automatic_area"] = prep["frame_shift"], prep["automatic_area"]
        del prep                                             # GPU 텐서를 바로 놓는다 (후보 20여 개를 쥐면 LES 와 같이 쓰는 GPU 가 모자람)
        return row

    base = evaluate("baseline", {}, None, None, keep=True)
    shift, area = base["frame_shift"], base["automatic_area"]
    rows = []
    for k in modes:
        rows.append(evaluate(f"single_{k}", {k: bounds[k]}, area, shift))
    rng = np.random.default_rng(a.seed)
    U = lhs(a.n_lhs, len(modes), rng)
    for i, u in enumerate(U):
        rows.append(evaluate(f"lhs_{i:02d}", {k: float(u[j]) * bounds[k] for j, k in enumerate(modes)}, area, shift))
    single = {r["label"][7:]: 100.0 * (r["cd"] / base["cd"] - 1.0) for r in rows if r["label"].startswith("single_")}
    ok_single = {r["label"][7:] for r in rows if r["label"].startswith("single_") and not r["quality"]["ground_hit"]}
    helpful = [k for k, v in single.items() if np.isfinite(v) and v < 0.0 and k in ok_single]
    for frac in (1.0, 0.5):
        if helpful:
            rows.append(evaluate(f"helpful_{int(frac * 100)}", {k: frac * bounds[k] for k in helpful}, area, shift))
    for r in rows:
        r["drag_pct"] = 100.0 * (r["cd"] / base["cd"] - 1.0)
        r["delta_cl"] = r["cl"] - base["cl"]
        # 뒤집힌 면이 넓거나 예측이 NaN (면적 0 삼각형 등) 이면 후보에서 뺀다
        r["ok"] = bool(r["quality"]["flipped_mm2"] <= a.max_flip_mm2 and not r["quality"]["ground_hit"]
                       and np.isfinite(r["cd"]) and np.isfinite(r["cl"]))
    ranked = sorted([r for r in rows if r["ok"]], key=lambda r: r["drag_pct"])
    recs = []
    for rank, r in enumerate(ranked[: a.top]):
        full, _ = shapes.build(r["amps"])
        user = trimesh.Trimesh(unorient(np.asarray(full.vertices), a.flow_axis), full.faces, process=False)
        name = f"recommendation_{rank}.stl"
        user.export(a.out / name)
        c, lo, hi = calibrate(r["drag_pct"])
        recs.append({k: r[k] for k in ("label", "amps", "cd", "cl", "drag_pct", "delta_cl", "quality")}
                    | {"drag_pct_calibrated": c, "drag_pct_low": lo, "drag_pct_high": hi, "stl": name})
    payload = {
        "format": "domino-region-mode-recommendation-v1",
        "model": a.checkpoint.name,
        "modes": {k: {"max_mm": round(bounds[k], 1)} for k in modes},
        "mode_info": shapes.info,
        "baseline": {"cd": base["cd"], "cl": base["cl"], "reference_area_m2": area, "frame_shift_m": shift},
        # 화면·도우미 계약 이름: a (절편, 원점 통과라 0), b (감소 쪽 기울기 — 추천은 감소), b_increase (증가 쪽)
        "calibration": {"method": CALIBRATION["method"], "a": 0.0, "b": CALIBRATION["b_neg"],
                        "b_increase": CALIBRATION["b_pos"], "sigma_pct": CALIBRATION["sigma_pct"],
                        "n_shapes": CALIBRATION["n_shapes"], "note": CALIBRATION["note"]},
        "single_mode_drag_pct": {k: (round(v, 3) if np.isfinite(v) else None) for k, v in single.items()},
        "recommendations": recs,
        "candidates": [{k: r[k] for k in ("label", "amps", "drag_pct", "delta_cl", "ok")} for r in rows],
        "validated": "g1_E: 처음 보는 GT-R 모드 형상 항력 방향 10/10 (|Δ|≥1 %), 오차 0.55 %p — 다른 차종은 G1 작업 17/17",
        "cautions": ["G3 overstates the drag benefit of the side taper (LES on the validated car: about 0); "
                     "treat side-taper-heavy recommendations with caution."],
        "seconds": {"modes": round(t_modes, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    (a.out / "recommendations.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


if __name__ == "__main__":
    p = main()
    print(json.dumps({k: p[k] for k in ("single_mode_drag_pct", "seconds")}, ensure_ascii=False))
    for r in p["recommendations"]:
        print(f"{r['label']:12s} 항력 {r['drag_pct']:+.2f} %  ΔCl {r['delta_cl']:+.4f}  {r['amps']}")
