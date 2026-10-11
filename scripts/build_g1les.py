#!/usr/bin/env python3
"""G3 학습 묶음 g1les (2026-10-08): G1 작업 사이클 (g1_to_g3 산출) + LES GT-R 정렬본, G2 없음.

분할은 작업 단위 — 같은 작업의 사이클은 서로 거의 같은 차라 사례로 나누면 판정이 새 형상을 못 본다.
  시험 (판정):  차종마다 작업 하나 (작업이 3개 이상인 차종), 처음 보는 차 판정용으로 --unseen 차종 전부,
               LES 는 지난 판정과 같은 짝 6 (9009·9010·9011·9108·9109·9110)
  검증:        작업이 5개 이상인 차종에서 하나 더
  나머지 학습. 짝 = 같은 메쉬 첫 사이클 → 나머지 (g1_pairs.json) + LES 기준 → 변형.

    python build_g1les.py --g1 <g1 사례 폴더> --les <les-aligned-v2> --out <묶음 폴더> [--unseen Drivaer,Ahmed]
"""
import argparse
import json
import os
import re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--g1", required=True)
ap.add_argument("--les", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--unseen", default="Drivaer,Ahmed,Ahmed_new_bounds,Ahmed_body")
ap.add_argument("--les-held", default="9009,9010,9011,9108,9109,9110")
ap.add_argument("--les-extra", default="", help="추가 LES 정렬 폴더 (기준 run 번호 = 가장 작은 번호), 변형 3개 중 1개 판정용")
ap.add_argument("--extra-held-every", type=int, default=3, help="추가 LES 변형 몇 개 중 1개를 판정용으로 (0 = 전부 학습)")
a = ap.parse_args()

idx = json.load(open(os.path.join(a.g1, "g1_index.json")))
pairs = json.load(open(os.path.join(a.g1, "g1_pairs.json")))
fam = lambda job: re.sub(r"_\d+$", "", job)
jobs = defaultdict(set)
for r in idx:
    jobs[fam(r["job"])].add(r["job"])
unseen = set(a.unseen.split(","))
test_jobs, val_jobs = set(), set()
for f, js in sorted(jobs.items()):
    js = sorted(js, key=lambda j: int(j.rsplit("_", 1)[1]))
    if f in unseen:
        test_jobs |= set(js)
    elif len(js) >= 3:
        test_jobs.add(js[len(js) // 2])
        if len(js) >= 5:
            val_jobs.add(js[len(js) // 2 - 1])
role = {}
for r in idx:
    role[r["run_id"]] = "test" if r["job"] in test_jobs else "val" if r["job"] in val_jobs else "train"

les_ids = sorted(int(d.split("_")[1]) for d in os.listdir(a.les) if re.fullmatch(r"run_\d+", d))
les_held = {int(x) for x in a.les_held.split(",")}
les_pairs = [(9001, v) for v in les_ids if 9002 <= v <= 9011] + [(9101, v) for v in les_ids if 9102 <= v <= 9111]
les_src = {i: a.les for i in les_ids}
if a.les_extra:
    ex = sorted(int(d.split("_")[1]) for d in os.listdir(a.les_extra) if re.fullmatch(r"run_\d+", d))
    if ex:
        base, var = ex[0], ex[1:]
        les_pairs += [(base, v) for v in var]
        if a.extra_held_every > 0:
            les_held |= {v for j, v in enumerate(var) if j % a.extra_held_every == 1}
        les_ids += ex
        les_src.update({i: a.les_extra for i in ex})
for i in les_ids:
    role[i] = "test" if i in les_held else "train"

os.makedirs(a.out, exist_ok=True)
for rid in role:
    src = os.path.join(les_src[rid] if rid < 100000 else a.g1, f"run_{rid}")
    dst = os.path.join(a.out, f"run_{rid}")
    if not os.path.lexists(dst):
        os.symlink(src, dst)
split = {"note": "G1 작업 사이클 + LES GT-R, G2 없음 (2026-10-08); 분할은 작업 단위",
         "test_jobs": sorted(test_jobs), "val_jobs": sorted(val_jobs),
         "train_cases": [{"run": r} for r in sorted(role) if role[r] == "train"],
         "validation_cases": [{"run": r} for r in sorted(role) if role[r] == "val"],
         "test_cases": [{"run": r} for r in sorted(role) if role[r] == "test"]}
g1_train = [(p["base"], p["variant"]) for p in pairs if role[p["base"]] == "train"]
g1_held = [(p["base"], p["variant"]) for p in pairs if role[p["base"]] == "test"]
tr = g1_train + [p for p in les_pairs if p[1] not in les_held]
held = g1_held + [p for p in les_pairs if p[1] in les_held]
json.dump(split, open(os.path.join(a.out, "split.json"), "w"), indent=1, ensure_ascii=False)
json.dump({"pairs": [{"baseline": b, "variant": v} for b, v in tr], "held_pairs": [list(p) for p in held]},
          open(os.path.join(a.out, "pairs.json"), "w"), indent=1)
print(f"G1 작업 {sum(len(v) for v in jobs.values())} (시험 {len(test_jobs)}, 검증 {len(val_jobs)}), 사례 "
      f"학습 {len(split['train_cases'])} / 검증 {len(split['validation_cases'])} / 시험 {len(split['test_cases'])}, "
      f"짝 학습 {len(tr)} (G1 {len(g1_train)}) / 판정 {len(held)} (G1 {len(g1_held)})")
print("시험 작업:", ", ".join(sorted(test_jobs)))
