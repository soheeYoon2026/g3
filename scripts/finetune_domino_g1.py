#!/usr/bin/env python
"""G3 짝 학습 — G1(OpenFOAM) + LES, G2 없음 (2026-10-08). finetune_domino_paired.py 에서 갈라짐.

사용자: "G1 결과 써도 된다. G2 는 버리자." → NVIDIA 원본 DoMINO(DrivAerML) 에서 시작해 G1 작업 사이클 짝 +
LES GT-R 짝으로 학습. 바뀐 점:
  * 압력만 아는 사례 (G1: 벽 전단이 저장되지 않음, conditions g1.friction_known = false) 는 장 손실·짝 손실을
    압력 채널만, Cd 는 압력 몫만으로 (목표 su2_cd 도 압력 몫) 계산한다.
  * 사례가 수백 개라 GPU 에 다 올리지 않는다 — 전처리(인접 셀·SDF·고정 인코더 출력)를 사례마다 한 번 해서
    --cache 폴더에 저장하고, 쓸 때만 GPU 로 올린다.
  * 짝 ΔCd 항은 전체 표면 적분 (--delta-cd-full, 10/8 sweep_final FE10 에서 처음 항력 방향이 일반화된 방식).
  * 끝에 학습 짝·판정 짝의 ΔCd 를 같은 적분으로 보고 (G1 = 압력 몫 %, LES = 전체 Cd %).
  * --save-pre 로 시작 가중치(NVIDIA 원본)를 저장 — 판정에서 "학습 전" 비교용.
"""
import argparse, json, os, time, numpy as np, torch
from pathlib import Path
from huggingface_hub import snapshot_download
from physicsnemo.cfd.evaluation.datasets.adapters.drivaerml import DrivAerMLAdapter
from physicsnemo.cfd.evaluation.models.wrappers.domino.wrapper import DominoWrapper
from physicsnemo.models.domino.utils import normalize, unnormalize


def geo(root, rid):
    return json.loads(open(os.path.join(root, f"run_{rid}", f"conditions_{rid}.json")).read())


def pressure_only(g):
    return g.get("source") == "g1" or (g.get("g1") or {}).get("friction_known") is False


def to_dev(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_dev(v, device) for k, v in x.items()}
    return x


def head(model, d, enc, index):
    gl = model.surface_local_geo_encodings(0.5 * enc, d["surface_mesh_centers"][:, index], d["surf_grid"])
    pe = model.fc_p_surf(d["pos_surface_center_of_mass"][:, index])
    return model.solution_calculator_surf(
        d["surface_mesh_centers"][:, index], gl, pe,
        d["surface_mesh_neighbors"][:, index], d["surface_normals"][:, index],
        d["surface_neighbors_normals"][:, index],
        d["surface_areas"][:, index].unsqueeze(-1),
        d["surface_neighbors_areas"][:, index].unsqueeze(-1),
        d["global_params_values"], d["global_params_reference"])


def orientation_sign(dd):
    c, n, a = dd["surface_mesh_centers"][0], dd["surface_normals"][0], dd["surface_areas"][0]
    return -1.0 if float(torch.sum(torch.sum(c * n, dim=1) * a)) < 0 else 1.0


def force_part(pred, s, idx, factors, sign):
    """셀 idx 의 힘 계수 (x, z) — 압력만 아는 사례는 마찰 항을 뺀다."""
    cpcf = unnormalize(pred[0], factors[0], factors[1]) * (2.0 * s["g"]["density"])
    dd = s["dd"]
    normals = sign * dd["surface_normals"][0][idx]
    areas = dd["surface_areas"][0][idx]
    f = torch.sum((-cpcf[:, 0:1] * normals) * areas[:, None], dim=0)
    if not s["p_only"]:
        f = f - torch.sum(cpcf[:, 1:4] * areas[:, None], dim=0)
    return f / float(s["g"]["ref_area"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--pairs", type=Path, required=True, help='{"pairs": [{"baseline","variant"}], "held_pairs": [[b,v]]}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True, help="전처리 저장 폴더 (사례당 ~0.2 GB)")
    ap.add_argument("--save-pre", default=None, help="시작 가중치 state_dict 저장 경로")
    ap.add_argument("--base-checkpoint", default=None, help="없으면 NVIDIA 원본")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train-mode", choices=("decoder", "encoder-tail"), default="decoder")
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--abs-weight", type=float, default=1.0, help="절대 장 손실 무게")
    ap.add_argument("--delta-weight", type=float, default=1.0)
    ap.add_argument("--patch-weight", type=float, default=3.0)
    ap.add_argument("--delta-cd-weight", type=float, default=1.0)
    ap.add_argument("--delta-cd-scale", type=float, default=0.01)
    ap.add_argument("--delta-cd-chunk", type=int, default=16384, help="전체 표면 적분 조각 (작게 = GPU 메모리 적게, LES 와 같이 돌 때)")
    ap.add_argument("--delta-cl-weight", type=float, default=0.0, help="짝 ΔCl 전체 표면 항 (B 에서 Cl 이 무너져서)")
    ap.add_argument("--delta-cl-scale", type=float, default=0.02)
    ap.add_argument("--les-repeat", type=int, default=1, help="epoch 마다 LES 짝을 몇 번 넣을지 (G1 짝이 10배 많아서)")
    ap.add_argument("--dir-thr-g1", type=float, default=0.5, help="방향 정확도에 넣을 G1 짝 최소 |Δ항력| %%")
    ap.add_argument("--dir-thr-les", type=float, default=1.0, help="방향 정확도에 넣을 LES 짝 최소 |Δ항력| %% (빠른 평가 잡음 0.9 %%)")
    ap.add_argument("--pairs-per-epoch", type=int, default=0, help="0 = 전부, 아니면 epoch 마다 무작위 n 짝")
    ap.add_argument("--keep-last", action="store_true")
    ap.add_argument("--only-pre", action="store_true", help="전처리·학습 전 평가만")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0, help="GPU 메모리 상한 비율 (LES 와 같이 돌 때, 0 = 없음)")
    args = ap.parse_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = args.device
    if args.gpu_mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac, torch.device(dev))
    root = os.path.abspath(args.root)
    split = json.load(open(args.split))
    ids = {k: [int(r["run"]) for r in split.get(k, [])] for k in ("train_cases", "validation_cases", "test_cases")}
    P = json.load(open(args.pairs))
    train_pairs = [(int(p["baseline"]), int(p["variant"])) for p in P["pairs"]]
    held_pairs = [tuple(int(x) for x in p) for p in P.get("held_pairs", [])]

    ck = snapshot_download("nvidia/domino_drivaerml")
    surf = f"{ck}/domino_drivaerml_surface_checkpoint"
    w = DominoWrapper().load(checkpoint_path=f"{surf}/DoMINO.0.501.mdlus", stats_path=f"{surf}/scaling_factors.pkl",
                            device=dev, domino_config=f"{surf}/config.yaml")
    model, sf = w._model, w._surf_factors
    if args.base_checkpoint:
        model.load_state_dict(torch.load(args.base_checkpoint, map_location=dev))
    pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if args.save_pre:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_pre)), exist_ok=True)
        torch.save(pre, args.save_pre)
    ad = DrivAerMLAdapter(root=root)
    os.makedirs(args.cache, exist_ok=True)
    tag = "pre" if not args.base_checkpoint else Path(args.base_checkpoint).stem

    # ---------------------------------------------------------------- 전처리 (디스크 저장, 쓸 때만 GPU)
    meta = {}

    def prep(rid):
        f = os.path.join(args.cache, f"{rid}_{tag}.pt")
        g = geo(root, rid)
        if not os.path.exists(f):
            for key in ("speed", "density", "ref_area", "su2_cd", "su2_cl"):
                if key not in g or not np.isfinite(float(g[key])):
                    raise ValueError(f"run_{rid}: conditions {key} 없음")
            dd = w.prepare_inputs(ad.load_case(f"run_{rid}"))["data_dict"]
            smin, smax = dd["surface_min_max"][:, 0], dd["surface_min_max"][:, 1]
            gc = 2.0 * (dd["geometry_coordinates"] - smin) / (smax - smin) - 1
            with torch.no_grad():
                enc = model.geo_rep_surface(gc, dd["surf_grid"], dd["sdf_surf_grid"]).detach()
            tgt = normalize(dd["surface_fields"] / (g["speed"] ** 2 * g["density"]), sf[0], sf[1])
            keep = ("surface_mesh_centers", "surface_mesh_neighbors", "surface_normals", "surface_neighbors_normals",
                    "surface_areas", "surface_neighbors_areas", "pos_surface_center_of_mass", "surf_grid",
                    "global_params_values", "global_params_reference")
            obj = dict(dd={k: dd[k].detach().cpu() for k in keep}, enc=enc.cpu(), tgt=tgt.detach().cpu(),
                       gc=gc.detach().cpu(), sdf=dd["sdf_surf_grid"].detach().cpu())
            torch.save(obj, f + ".tmp"); os.replace(f + ".tmp", f)
            del dd, enc, tgt, gc, obj
            torch.cuda.empty_cache()
        meta[rid] = dict(g=g, p_only=pressure_only(g), file=f)

    def load(rid):
        obj = torch.load(meta[rid]["file"], map_location=dev)
        s = dict(dd=obj["dd"], enc=obj["enc"], tgt=obj["tgt"], gc=obj["gc"], sdf=obj["sdf"], rid=rid, **meta[rid])
        s["N"] = s["dd"]["surface_mesh_centers"].shape[1]
        if "nsign" not in meta[rid]:
            meta[rid]["nsign"] = orientation_sign(s["dd"])
        s["nsign"] = meta[rid]["nsign"]
        return s

    allids = sorted(set(sum(ids.values(), [])) | {r for pr in train_pairs + held_pairs for r in pr})
    t0 = time.time()
    for i, rid in enumerate(allids):
        prep(rid)
        if (i + 1) % 25 == 0:
            print(f"  전처리 {i + 1}/{len(allids)} ({time.time() - t0:.0f}s)", flush=True)
    for b, v in train_pairs + held_pairs:
        if meta[b]["p_only"] != meta[v]["p_only"]:
            raise SystemExit(f"짝 {b}->{v}: 압력만/전체 섞임")
    print(f"사례 {len(allids)} (압력만 {sum(m['p_only'] for m in meta.values())}), 학습 {len(ids['train_cases'])} "
          f"/ 검증 {len(ids['validation_cases'])} / 시험 {len(ids['test_cases'])}, 짝 학습 {len(train_pairs)} "
          f"/ 판정 {len(held_pairs)}, 전처리 {time.time() - t0:.0f}s", flush=True)

    K = 4096
    mse = torch.nn.MSELoss()

    def force_full(s, grad_scale=None):
        """전체 셀 (x, z) 힘 계수. grad_scale=(gx, gz) 면 gx·Cd + gz·Cl 기울기를 조각마다 역전파 (정확·메모리 한정)."""
        tot = torch.zeros(3, device=dev)
        for s0 in range(0, s["N"], args.delta_cd_chunk):
            index = torch.arange(s0, min(s0 + args.delta_cd_chunk, s["N"]), device=dev)
            with torch.set_grad_enabled(grad_scale is not None):
                part = force_part(head(model, s["dd"], s["enc"], index), s, index, sf, s["nsign"])
                if grad_scale is not None:
                    (grad_scale[0] * part[0] + grad_scale[1] * part[2]).backward()
            tot += part.detach()
        return float(tot[0]), float(tot[2])

    def evaluate(rids, title):
        model.eval(); ecd, ecl = [], []
        for rid in rids:
            s = load(rid)
            with torch.no_grad():
                cd, cl = force_full(s)
            ecd.append(abs(cd - s["g"]["su2_cd"])); ecl.append(abs(cl - s["g"]["su2_cl"]))
            del s
        r = {"cd_mae": float(np.mean(ecd)) if ecd else float("nan"), "cl_mae": float(np.mean(ecl)) if ecl else float("nan")}
        print(f"  [{title}] Cd MAE {r['cd_mae']:.5f} Cl MAE {r['cl_mae']:.5f} ({len(rids)} 사례)", flush=True)
        return r

    def pair_report(plist, title):
        model.eval(); rows = []
        cache = {}
        for b, v in plist:
            for r in (b, v):
                if r not in cache:
                    s = load(r)
                    with torch.no_grad():
                        cache[r] = force_full(s)
                    del s
            gb, gv = meta[b]["g"], meta[v]["g"]
            td = 100 * (gv["su2_cd"] * gv["ref_area"] / (gb["su2_cd"] * gb["ref_area"]) - 1)
            pd = 100 * (cache[v][0] * gv["ref_area"] / (cache[b][0] * gb["ref_area"]) - 1)
            rows.append((b, v, td, pd, gv["su2_cl"] - gb["su2_cl"], cache[v][1] - cache[b][1]))
        if not rows:
            return {}
        a = np.array([r[2:] for r in rows])
        td, pd, tl, pl = a.T
        thr = args.dir_thr_g1 if meta[plist[0][0]]["p_only"] else args.dir_thr_les
        big = np.abs(td) >= thr
        out = {"n_big": int(big.sum()), "cd_dir_big": int(np.sum(np.sign(td[big]) == np.sign(pd[big]))),
               "n": len(rows), "cd_corr": float(np.corrcoef(td, pd)[0, 1]) if len(rows) > 2 else float("nan"),
               "cd_dir": int(np.sum(np.sign(td) == np.sign(pd))), "cd_err": float(np.mean(np.abs(td - pd))),
               "cl_corr": float(np.corrcoef(tl, pl)[0, 1]) if len(rows) > 2 else float("nan"),
               "cl_dir": int(np.sum(np.sign(tl) == np.sign(pl))),
               "slope": float(np.polyfit(td, pd, 1)[0]) if len(rows) > 2 else float("nan"),
               "rows": [list(map(float, r)) for r in rows]}
        print(f"  [{title}] 방향 정확도 (|Δ|≥{thr}%) {out['cd_dir_big']}/{out['n_big']}"
              f" = {100 * out['cd_dir_big'] / max(out['n_big'], 1):.0f} %", flush=True)
        print(f"  [{title}] 짝 {len(rows)}: 항력 상관 {out['cd_corr']:+.2f}, 방향 {out['cd_dir']}/{len(rows)}, "
              f"오차 {out['cd_err']:.2f}%p, 기울기 {out['slope']:.2f} (예측 {pd.min():+.1f}~{pd.max():+.1f} 대 정답 "
              f"{td.min():+.1f}~{td.max():+.1f}) | Cl 상관 {out['cl_corr']:+.2f}, 방향 {out['cl_dir']}/{len(rows)}", flush=True)
        return out

    def group(plist):
        g1 = [p for p in plist if meta[p[0]]["p_only"]]
        les = [p for p in plist if not meta[p[0]]["p_only"]]
        return g1, les

    model.load_state_dict(pre); model.eval()
    report = {"pre": {}, "post": {}}
    report["pre"]["val"] = evaluate(ids["validation_cases"], "학습 전 검증")
    report["pre"]["test"] = evaluate(ids["test_cases"], "학습 전 시험")
    for nm, pl in (("held", held_pairs), ("train", train_pairs)):
        g1p, lesp = group(pl)
        report["pre"][f"{nm}_g1"] = pair_report(g1p, f"학습 전 {nm} G1")
        report["pre"][f"{nm}_les"] = pair_report(lesp, f"학습 전 {nm} LES")
    if args.only_pre:
        json.dump(report, open(args.out + ".report.json", "w"), indent=1)
        return

    for prm in model.parameters():
        prm.requires_grad_(False)
    for module in (model.fc_p_surf, model.solution_calculator_surf):
        for prm in module.parameters():
            prm.requires_grad_(True)
    if args.train_mode == "encoder-tail":
        for modules in (model.geo_rep_surface.geo_conv_out, model.geo_rep_surface.geo_processors,
                        model.geo_rep_surface.geo_processor_out):
            for prm in modules[-1].parameters():
                prm.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"train_mode={args.train_mode} trainable={sum(p.numel() for p in trainable):,}", flush=True)
    opt = torch.optim.Adam(trainable, lr=args.learning_rate)
    skipped = []

    def step(what):
        """기울기에 NaN/inf 가 있으면 그 걸음은 버린다 (한 사례가 가중치를 망가뜨리지 않게)."""
        norm = torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        if torch.isfinite(norm):
            opt.step()
        else:
            skipped.append(what)
            print(f"  [guard] 기울기 NaN — {what} 걸음 버림", flush=True)
        opt.zero_grad()

    best, best_score, hist = None, float("inf"), []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        # 절대 장 (사례마다 K 셀)
        for j in np.random.permutation(len(ids["train_cases"])):
            if args.abs_weight <= 0:
                break
            s = load(ids["train_cases"][j])
            idx = torch.randperm(s["N"], device=dev)[:min(K, s["N"])]
            enc = (model.geo_rep_surface(s["gc"], s["dd"]["surf_grid"], s["sdf"])
                   if args.train_mode == "encoder-tail" else s["enc"])
            pred = head(model, s["dd"], enc, idx)
            tgt = s["tgt"][:, idx]
            loss = args.abs_weight * (mse(pred[..., :1], tgt[..., :1]) if s["p_only"] else mse(pred, tgt))
            opt.zero_grad()
            if torch.isfinite(loss):
                loss.backward(); step(f"run_{s['rid']}")
            del s
        # 짝 (같은 셀 번호): ΔCp 장 + 전체 표면 ΔCd
        order = np.random.permutation(len(train_pairs))
        if args.pairs_per_epoch:
            order = order[:args.pairs_per_epoch]
        if args.les_repeat > 1:
            les_k = [k for k in range(len(train_pairs)) if not meta[train_pairs[k][0]]["p_only"]]
            order = np.random.permutation(np.concatenate([order] + [les_k] * (args.les_repeat - 1)))
        errs = []
        for k in order:
            b, v = train_pairs[k]
            sb, sv = load(b), load(v)
            if sb["N"] != sv["N"]:
                raise SystemExit(f"짝 {b}->{v}: 셀 수 다름 ({sb['N']} 대 {sv['N']})")
            idx = torch.randperm(sb["N"], device=dev)[:min(K, sb["N"])]
            pdl = head(model, sv["dd"], sv["enc"], idx) - head(model, sb["dd"], sb["enc"], idx)
            tdl = sv["tgt"][:, idx] - sb["tgt"][:, idx]
            if sb["p_only"]:
                pdl, tdl = pdl[..., :1], tdl[..., :1]
            mag = tdl.detach().abs()
            wgt = 1.0 + args.patch_weight * (mag / (mag.mean() + 1e-8)).clamp(max=5.0)
            loss = (wgt * (pdl - tdl) ** 2).mean() * args.delta_weight
            opt.zero_grad()
            if not torch.isfinite(loss):
                del sb, sv; continue
            loss.backward()
            if args.delta_cd_weight > 0 or args.delta_cl_weight > 0:
                with torch.no_grad():
                    fv, fb = force_full(sv), force_full(sb)
                rd = (fv[0] - fb[0] - (sv["g"]["su2_cd"] - sb["g"]["su2_cd"])) / args.delta_cd_scale
                rl = (fv[1] - fb[1] - (sv["g"]["su2_cl"] - sb["g"]["su2_cl"])) / args.delta_cl_scale
                if np.isfinite(rd) and np.isfinite(rl):
                    gx = 2.0 * args.delta_cd_weight * rd / args.delta_cd_scale
                    gz = 2.0 * args.delta_cl_weight * rl / args.delta_cl_scale
                    force_full(sv, (gx, gz)); force_full(sb, (-gx, -gz))
                    errs.append(rd * args.delta_cd_scale)
            step(f"짝 {b}->{v}")
            del sb, sv
        print(f"epoch {ep + 1}/{args.epochs} ({time.time() - t0:.0f}s): 짝 |ΔCd 오차| 평균 "
              f"{np.mean(np.abs(errs)) if errs else float('nan'):.4f} ({len(errs)} 짝)", flush=True)
        if ids["validation_cases"]:
            m = evaluate(ids["validation_cases"], f"검증 epoch {ep + 1}")
            hist.append({"epoch": ep + 1, **m})
            if m["cd_mae"] + m["cl_mae"] < best_score:
                best_score = m["cd_mae"] + m["cl_mae"]
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best is not None and not args.keep_last:
        model.load_state_dict(best)
    model.eval()
    report["post"]["val"] = evaluate(ids["validation_cases"], "학습 후 검증")
    report["post"]["test"] = evaluate(ids["test_cases"], "학습 후 시험")
    for nm, pl in (("held", held_pairs), ("train", train_pairs)):
        g1p, lesp = group(pl)
        report["post"][f"{nm}_g1"] = pair_report(g1p, f"학습 후 {nm} G1")
        report["post"][f"{nm}_les"] = pair_report(lesp, f"학습 후 {nm} LES")
    report["history"] = hist
    report["skipped_steps"] = skipped
    report["args"] = vars(args) | {"pairs": str(args.pairs)}
    torch.save(model.state_dict(), args.out)
    json.dump(report, open(args.out + ".report.json", "w"), indent=1, ensure_ascii=False)
    print(f"저장 {args.out}", flush=True)


if __name__ == "__main__":
    main()
