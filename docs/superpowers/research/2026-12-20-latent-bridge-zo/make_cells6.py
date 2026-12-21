# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from a concept_bridge full run (described or category).

Usage: make_cells6.py <concept_bridge summary json> <out json>
"""
import hashlib, json, sys
from collections import Counter
ps, out = sys.argv[1:3]
d = json.load(open(ps))
assert d["complete"] and d["planned_batched_forwards"]["total"] == d["batched_forwards"]
R = lambda x: round(x, 4)
def cnt(v, m=1):
    # deranged is the mean of four derangements: its total is 4 x n
    n = m * v["n"]
    c = round(v["accuracy"] * n)
    assert abs(c / n - v["accuracy"]) < 1e-9
    e = {"correct": [c, n], "logp_correct": R(v["logp_correct"])}
    lab = v.get("accuracy_by_correct_label")
    if lab:
        e["accuracy_by_correct_label"] = {k: R(x) for k, x in lab.items()}
    return e
controls, cells = {}, {}
for s in d["per_seed"]:
    sd = str(s["seed"])
    for reg, x in s["regimes"].items():
        controls.setdefault(reg, {})[sd] = {k: cnt(v) for k, v in x["controls"].items()}
        if "zero_overlap_fraction" in x:
            controls[reg][sd]["zero_overlap_fraction"] = R(x["zero_overlap_fraction"])
        controls[reg][sd]["checks"] = x["checks"]
        for c in x["cells"]:
            k = "|".join([reg, c["site"], "S%s" % c["sender_layer"], "T%s" % c["target_layer"], "rank_%s" % c["rank"]])
            e = cells.setdefault(k, {"per_seed": {}, "game_alpha_counts": Counter(), "game_alpha_at_lower_edge": 0, "game_alpha_at_upper_edge": 0, "fits": 0})
            p = {cond: cnt(v, 4 if cond == "deranged" else 1) for cond, v in c["conditions"].items()}
            p["paired"] = {pk: {u: {"accuracy_delta": R(w["accuracy"]["delta"]), "accuracy_ci95": [R(a) for a in w["accuracy"]["ci95"]],
                                   "logp_delta": R(w["logp_correct"]["delta"]), "logp_ci95": [R(a) for a in w["logp_correct"]["ci95"]],
                                   "n_clusters": w["n_clusters"]} for u, w in pv.items()} for pk, pv in c["paired"].items()}
            e["per_seed"][sd] = p
            grid = d["game_alpha_grid"]
            for f in c["fits"]:
                a = f["game"]["alpha"]
                e["game_alpha_counts"][str(a)] += 1
                e["game_alpha_at_lower_edge"] += a == min(grid)
                e["game_alpha_at_upper_edge"] += a == max(grid)
                assert bool(f["game"]["lambda_at_grid_edge"]) == (a in (min(grid), max(grid)))
                e["fits"] += 1
for e in cells.values():
    e["game_alpha_counts"] = dict(e["game_alpha_counts"])
ck = d["checks"]
json.dump({
    "source": {"file": ps.rsplit("/", 1)[-1], "sha256": hashlib.sha256(open(ps, "rb").read()).hexdigest(),
               "batched_forwards": d["batched_forwards"], "task": d["config"]["task"], "seeds": d["config"]["seeds"],
               "prescreen": d["config"]["prescreen"], "game_alpha_grid": d["game_alpha_grid"], "code_sha256": d["code_sha256"]},
    "note": "correct = [count, total]; counts are accuracy x total, checked exact (total is 4 x n for deranged, the mean of four derangements). Paired deltas are intact minus the named control, "
            "bootstrap over clusters within seed. Seeds share source states.",
    "items": {"kept": len(d["items"]), "by_kind": dict(Counter(i["kind"] for i in d["items"])),
              "raw": ck["raw"], "eligible_by_type": ck["eligible_by_type"], "token_rejected": ck["token_rejected"],
              "dropped_by_prescreen": sorted(ck.get("dropped", {}))},
    "controls": controls, "cells": cells}, open(out, "w"), indent=1, sort_keys=True)
print(len(cells), "cells")
