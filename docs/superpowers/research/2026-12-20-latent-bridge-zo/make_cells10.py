# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from a concept_bridge category run with held-out categories.

make_cells6.py plus: per-fold span controls, and a per-row recount with
splits by correct label (A or not A) and by category.

Usage: make_cells10.py <concept_bridge summary json> <rows jsonl.gz> <out json>
"""
import gzip, hashlib, json, sys
from collections import Counter
ps, pr, out = sys.argv[1:4]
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
# ---- per-fold span controls and fold composition
REG = "held_out_categories"
span = {}
for s in d["per_seed"]:
    for i, f in enumerate(s["regimes"][REG]["folds"]):
        assert f["same_category_donor_from_training"] is False
        span.setdefault(str(s["seed"]), []).append({k: {"correct": [v["correct"], v["n"]], "span_rank": v["span_rank"],
            "span_dimension": v["span_dimension"], "span_train_rows": v["span_train_rows"],
            "span_energy_fraction": R(v["span_energy_fraction"])} for k, v in f["controls"].items()})
# ---- recount from rows, split by correct label and by category
n, c, rows, fold_types = Counter(), Counter(), 0, {}
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line)
        if r.get("regime") is None: continue
        rows += 1
        cell = "controls" if "sender_layer" not in r else "S%s|T%s" % (r["sender_layer"], r["target_layer"])
        if r["regime"] == REG: fold_types.setdefault("%s|%s" % (r["seed"], r["fold"]), set()).add(r["type"])
        for cond, v in r["scores"].items():
            for k in ((r["regime"], cell, cond, r["seed"], "all"), (r["regime"], cell, cond, r["seed"], "A" if r["correct_label"] == "A" else "notA"),
                      (r["regime"], cell, cond, "pooled", r["type"])):
                n[k] += 1; c[k] += bool(v["correct"])
# ---- intact: share of A answers, and hits minus false alarms by category
pa, hit, fa = Counter(), Counter(), Counter()
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line)
        if r.get("regime") != REG: continue
        cell = "controls" if "sender_layer" not in r else "S%s|T%s" % (r["sender_layer"], r["target_layer"])
        for cond in ("intact", "mean_only/0", "mean_only/embed"):
            if cond not in r["scores"]: continue
            lab = r["scores"][cond]["predicted_label"]
            pred = r["candidates"]["ABCD".index(lab)]
            pa[(cell, cond, r["seed"], "n")] += 1; pa[(cell, cond, r["seed"], "A")] += lab == "A"
            for k in r["candidates"]:
                if k == r["type"]:
                    hit[(cond, k, "n")] += 1; hit[(cond, k, "c")] += pred == k
                else:
                    fa[(cond, k, "n")] += 1; fa[(cond, k, "c")] += pred == k
a_share = {}
for (cell, cond, sd, w), v in pa.items():
    if w == "n" and cond == "intact":
        sh = pa[(cell, cond, sd, "A")] / v
        a_share.setdefault(cell, {})[str(sd)] = {"predicted_A": [pa[(cell, cond, sd, "A")], v], "not_A_rate_if_category_ignored": R((1 - sh) / 3)}
hmf = {}
for (cond, k, w), v in hit.items():
    if w == "n":
        h, fl = hit[(cond, k, "c")] / v, fa[(cond, k, "c")] / fa[(cond, k, "n")]
        hmf.setdefault(cond, {})[k] = {"hit": R(h), "false_alarm": R(fl), "hit_minus_false_alarm": R(h - fl), "n_hit": v, "n_false_alarm": fa[(cond, k, "n")]}
mism = checked = 0
for s in d["per_seed"]:
    for reg, x in s["regimes"].items():
        for k, v in x["controls"].items():
            checked += 1; mism += (c[(reg, "controls", k, s["seed"], "all")], n[(reg, "controls", k, s["seed"], "all")]) != (v["correct"], v["n"])
        for cl in x["cells"]:
            for cond, v in cl["conditions"].items():
                if cond in ("deranged", "no_message"): continue
                kk = (reg, "S%s|T%s" % (cl["sender_layer"], cl["target_layer"]), cond, s["seed"], "all")
                checked += 1; mism += (c[kk], n[kk]) != (v["correct"], v["n"])
print("rows", rows, "entries checked", checked, "mismatch", mism)
by_label, by_category = {}, {}
for (reg, cell, cond, sd, part), tot in n.items():
    if reg != REG or cond.startswith("deranged/"): continue
    if sd == "pooled":
        by_category.setdefault(cell, {}).setdefault(cond, {})[part] = [c[(reg, cell, cond, sd, part)], tot]
    elif part != "all":
        by_label.setdefault(cell, {}).setdefault(cond, {}).setdefault(str(sd), {})[part] = [c[(reg, cell, cond, sd, part)], tot]
ck = d["checks"]
json.dump({
    "source": {"file": ps.rsplit("/", 1)[-1], "sha256": hashlib.sha256(open(ps, "rb").read()).hexdigest(),
               "rows_file": pr.rsplit("/", 1)[-1], "rows_sha256": hashlib.sha256(open(pr, "rb").read()).hexdigest(),
               "rows": rows, "recount_entries_checked": checked, "recount_mismatch": mism,
               "batched_forwards": d["batched_forwards"], "task": d["config"]["task"], "seeds": d["config"]["seeds"],
               "prescreen": d["config"]["prescreen"], "game_alpha_grid": d["game_alpha_grid"], "code_sha256": d["code_sha256"]},
    "note": "correct = [count, total]; counts are accuracy x total, checked exact (total is 4 x n for deranged, the mean of four derangements). Paired deltas are intact minus the named control, "
            "bootstrap over clusters within seed. Seeds share source states.",
    "items": {"kept": len(d["items"]), "by_kind": dict(Counter(i["kind"] for i in d["items"])),
              "raw": ck["raw"], "eligible_by_type": ck["eligible_by_type"], "token_rejected": ck["token_rejected"],
              "dropped_by_prescreen": sorted(ck.get("dropped", {}))},
    "held_out_categories_folds": {k: sorted(v) for k, v in sorted(fold_types.items())}, "span_oracle_by_fold": span,
    "held_out_categories_by_correct_label": by_label, "held_out_categories_by_category_pooled_seeds": by_category,
    "intact_A_share": a_share, "hits_minus_false_alarms_pooled_cells_seeds": hmf,
    "controls": controls, "cells": cells}, open(out, "w"), indent=1, sort_keys=True)
print(len(cells), "cells")
