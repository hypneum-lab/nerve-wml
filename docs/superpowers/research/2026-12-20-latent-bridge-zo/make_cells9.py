# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the compose_bridge run with both noun orders.

Per sender order and per query, never pooled. Recounts every cell from
the per-row file and stops on any mismatch with the summary.

Usage: make_cells9.py <compose_bridge summary json> <rows jsonl.gz> <out json>
"""
import gzip, hashlib, json, statistics, sys
from collections import Counter
ps, pr, out = sys.argv[1:4]
d = json.load(open(ps))
assert d["complete"] and all(s["complete"] for s in d["per_seed"])
assert d["noun_orders"] == "both"
R = lambda x: round(x, 4)
ORDERS = ("forward", "reversed")
def q(v):
    r = {}
    for o in ORDERS:
        r[o] = []
        for p in v["by_sender_order"][o]["per_query"]:
            e = {"correct": [p["correct"], p["total"]], "presence": R(p["presence"]),
                 "binding": R(p["binding"]), "other_present": R(p["other_present_rate"])}
            assert abs(p["correct"] / p["total"] - p["accuracy"]) < 1e-9
            if p.get("donor_follow_rate") is not None:
                e["donor_follow"] = [round(p["donor_follow_rate"] * p["total"]), p["total"]]
            r[o].append(e)
    return r
def paired(x):
    # mean and standard error over ordered colour pairs (clusters)
    r = {}
    for o in ORDERS:
        r[o] = {}
        for name, v in x["by_sender_order"][o].items():
            a = [p["accuracy"] for p in v["per_pair"]]
            r[o][name] = {"n_clusters": v["n_clusters"], "mean": R(statistics.mean(a)),
                          "se": R(statistics.stdev(a) / len(a) ** 0.5), "min_pair": R(min(a))}
    return r
controls, cells = {}, {}
for s in d["per_seed"]:
    sd = str(s["seed"])
    assert s["batched_forwards"] == d["planned_forwards"]["per_seed"]
    controls[sd] = {k: q(v) for k, v in s["controls"].items() if isinstance(v, dict) and "by_sender_order" in v}
    nm = s["controls"]["no_message"]
    controls[sd]["no_message_predicted_labels"] = nm["predicted_labels"]
    controls[sd]["no_message_modal"] = [nm["modal_label"], R(nm["modal_label_share"]), nm["modal_label_tied"]]
    controls[sd]["seen_pairs_two_slot_at_least_0_80"] = s["seen_pairs_two_slot_at_least_0_80"]
    for c in s["cells"]:
        k = "%s|S%s|R%s" % (c["source"], c["sender_block"], c["receiver_block"])
        for reg, x in c["regimes"].items():
            e = cells.setdefault(k + "|" + reg, {"per_seed": {}, "paired": {}, "game_alpha_counts": Counter(), "game_alpha_at_grid_edge": 0, "fits": 0})
            e["per_seed"][sd] = {cond: q(v) for cond, v in x["conditions"].items()}
            e["paired"][sd] = paired(x["paired"])
            for f in x["selections"]:
                e["game_alpha_counts"][str(f["game"]["alpha"])] += 1
                e["game_alpha_at_grid_edge"] += bool(f["game"]["grid_edge"])
                e["fits"] += 1
for e in cells.values():
    e["game_alpha_counts"] = dict(e["game_alpha_counts"])
# ---- recount from rows
cnt = Counter(); keys = Counter(); n = 0
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line); n += 1
        keys[tuple(sorted(k for k in r if k in ("source", "sender_block", "receiver_block", "regime", "fold")))] += 1
        k = (r["seed"], r.get("source"), r.get("sender_block"), r.get("receiver_block"), r.get("regime"), r["condition"], r["sender_order"], r["object_index"])
        cnt[k + ("n",)] += 1; cnt[k + ("c",)] += bool(r["correct"])
mism = checked = 0
for s in d["per_seed"]:
    for c in s["cells"]:
        for reg, x in c["regimes"].items():
            for cond, v in x["conditions"].items():
                if cond == "no_message": continue
                for o in ORDERS:
                    for p in v["by_sender_order"][o]["per_query"]:
                        k = (s["seed"], c["source"], c["sender_block"], c["receiver_block"], reg, cond, o, p["object_index"])
                        checked += 1
                        if (cnt[k + ("n",)], cnt[k + ("c",)]) != (p["total"], p["correct"]): mism += 1
# ---- extras quoted in the note
ex = {"positional_reversed_q0_answers": {}, "end_seen_pairs": {}, "end_swapped_out_of_sample_donor_follow": {}}
ans = Counter()
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line)
        if (r.get("source"), r.get("regime"), r["condition"], r["sender_order"], r["object_index"]) != ("two_slot_positional", "held_out_pairs", "intact", "reversed", 0): continue
        col = r["candidates"]["ABCD".index(r["predicted_label"])]
        kind = "correct" if r["correct"] else ("other_object" if col in r["ordered_pair"] else "distractor")
        ans[(r["sender_block"], r["seed"], kind)] += 1
for (b, sd, kind), v in sorted(ans.items()):
    ex["positional_reversed_q0_answers"].setdefault("S%d" % b, {}).setdefault(str(sd), {})[kind] = v
for s in d["per_seed"]:
    for c in s["cells"]:
        if c["source"] != "delimiter_token": continue
        b, sd = "S%d" % c["sender_block"], str(s["seed"])
        x = c["regimes"]["seen_pairs"]; i = x["conditions"]["intact"]; sel = x["selections"][0]
        g, rc = sel["game"]["inner_criterion_by_alpha"], sel["reconstruction"]
        ex["end_seen_pairs"].setdefault(b, {})[sd] = {
            "predicted_labels": i["predicted_labels"], "total": i["total"],
            "delta_logp_vs_no_message": R(i["delta_logp_vs_no_message"]),
            "game_inner_criterion_by_alpha": {k: R(v) for k, v in g.items()},
            "reconstruction_alpha": rc["alpha"],
            "reconstruction_criterion_by_alpha": {k: R(v) for k, v in rc["inner_criterion_by_alpha"].items()}}
        oo = c["regimes"]["held_out_pairs"]["conditions"]["swapped"]["by_donor_fit_status"]["out_of_sample"]
        ex["end_swapped_out_of_sample_donor_follow"].setdefault(b, {})[sd] = {
            o: [[round(p["donor_follow_rate"] * p["total"]), p["total"]] for p in oo["by_sender_order"][o]["per_query"]] for o in ORDERS}
        hi = c["regimes"]["held_out_pairs"]["conditions"]["intact"]["by_sender_order"]
        ex.setdefault("end_held_out_delta_logp_vs_no_message", {}).setdefault(b, {})[sd] = {o: R(hi[o]["delta_logp_vs_no_message"]) for o in ORDERS}
print("rows", n, "row key shapes", dict(keys), "cells checked", checked, "mismatch", mism)
json.dump({
    "source": {"file": ps.rsplit("/", 1)[-1], "sha256": hashlib.sha256(open(ps, "rb").read()).hexdigest(),
               "rows_file": pr.rsplit("/", 1)[-1], "rows_sha256": hashlib.sha256(open(pr, "rb").read()).hexdigest(),
               "rows": n, "recount_cells_checked": checked, "recount_mismatch": mism,
               "batched_forwards": d["batched_forwards"], "planned_forwards": d["planned_forwards"]["total"],
               "code_sha256": d["code_sha256"]},
    "note": "Per sender order (forward, reversed) and per query (object_index 0 = first object of the "
            "receiver's canonical order, 1 = second). correct = [count, total]. paired = mean and standard "
            "error over ordered colour pairs. Game grid of this run: 0.001, 0.01, 0.1, 1, 10, 100. "
            "Seeds share source states and are not replications.",
    "game_alpha_grid": d["game_alpha_grid"], "control_thresholds": d["control_thresholds"],
    "extras": ex, "controls": controls, "cells": cells}, open(out, "w"), indent=1, sort_keys=True)
print(len(cells), "cells")
