# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the compose_bridge full run (per query, never pooled).

Usage: make_cells5.py <compose_bridge summary json> <out json>
"""
import hashlib, json, sys
from collections import Counter
ps, out = sys.argv[1:3]
d = json.load(open(ps))
assert d["complete"] and all(s["complete"] for s in d["per_seed"])
R = lambda x: round(x, 4)
def q(v):
    # per query: [correct, total], presence, binding, donor follow if any
    r = []
    for p in v["per_query"]:
        e = {"correct": [round(p["accuracy"] * p["total"]), p["total"]], "presence": R(p["presence"]), "binding": R(p["binding"])}
        assert abs(e["correct"][0] / p["total"] - p["accuracy"]) < 1e-9
        if "donor_follow_rate" in p and p["donor_follow_rate"] is not None:
            e["donor_follow"] = [round(p["donor_follow_rate"] * p["total"]), p["total"]]
        r.append(e)
    return r
controls, cells = {}, {}
for s in d["per_seed"]:
    sd = str(s["seed"])
    controls[sd] = {k: q(v) for k, v in s["controls"].items() if isinstance(v, dict) and "per_query" in v}
    controls[sd]["no_message_predicted_labels"] = s["controls"]["no_message"]["predicted_labels"]
    controls[sd]["seen_pairs_two_slot_at_least_0_80"] = s["seen_pairs_two_slot_at_least_0_80"]
    for c in s["cells"]:
        k = "%s|S%s|R%s" % (c["source"], c["sender_block"], c["receiver_block"])
        for reg, x in c["regimes"].items():
            e = cells.setdefault(k + "|" + reg, {"per_seed": {}, "game_alpha_counts": Counter(), "game_alpha_at_grid_edge": 0, "fits": 0})
            e["per_seed"][sd] = {cond: q(v) for cond, v in x["conditions"].items()}
            sw = x["conditions"].get("swapped", {}).get("by_donor_fit_status")
            if sw:
                e["per_seed"][sd]["swapped_by_donor_fit_status"] = {st: q(v) for st, v in sw.items() if v and v.get("total")}
            for f in x["selections"]:
                e["game_alpha_counts"][str(f["game"]["alpha"])] += 1
                e["game_alpha_at_grid_edge"] += bool(f["game"]["grid_edge"])
                e["fits"] += 1
for e in cells.values():
    e["game_alpha_counts"] = dict(e["game_alpha_counts"])
json.dump({
    "source": {"file": ps.rsplit("/", 1)[-1], "sha256": hashlib.sha256(open(ps, "rb").read()).hexdigest(),
               "batched_forwards": d["batched_forwards"], "code_sha256": d["code_sha256"]},
    "note": "Per query (object_index 0 = first object, 1 = second). correct = [count, total]. "
            "Counts are accuracy x total, checked exact. Game grid of this run: 0.1, 1, 10, 100.",
    "control_thresholds": d["control_thresholds"],
    "controls": controls, "cells": cells}, open(out, "w"), indent=1, sort_keys=True)
print(len(cells), "cells")
