# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the compose_bridge run with single-order fits.

Counts are per sender order and per query. paired, delta_logp_vs_no_message
and intact_predicted_labels are per sender order with both queries pooled.
Recounts every per-query count of every condition from the per-row file
and stops on any mismatch with the summary.

Usage: make_cells14.py <compose_bridge summary json> <rows jsonl.gz> <out json>
"""
import gzip, hashlib, json, statistics, sys
from collections import Counter
ps, pr, out = sys.argv[1:4]
d = json.load(open(ps))
assert d["complete"] and all(s["complete"] for s in d["per_seed"])
assert d["noun_orders"] == "both"
ORDERS = ("forward", "reversed")
SOURCES = ("two_slot", "delimiter_token", "second_colour_token", "two_slot_positional")
CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second",
              "no_message", "mean_only")
REGIMES = ("seen_pairs", "held_out_pairs", "held_out_pairs_fit_forward", "seen_pairs_fit_forward",
           "held_out_pairs_fit_reversed", "seen_pairs_fit_reversed", "held_out_templates",
           "held_out_noun_pairs")
EXTRA_REGIMES = ("held_out_pairs", "held_out_pairs_fit_forward", "held_out_pairs_fit_reversed",
                 "seen_pairs_fit_forward", "seen_pairs_fit_reversed")
EXTRA_SOURCES = ("delimiter_token", "second_colour_token", "two_slot_positional")
ROW_ID = ("profile_id", "context", "sender_order", "object_index", "template", "question_template", "nouns")
assert len(d["per_seed"]) == 3
for s in d["per_seed"]:
    assert {(c["source"], c["sender_block"], c["receiver_block"]) for c in s["cells"]} == {
        (src, b, 0) for src in SOURCES for b in (11, 21)}
    assert len(s["cells"]) == 8
    for c in s["cells"]:
        assert set(c["regimes"]) == set(REGIMES)
        for x in c["regimes"].values():
            assert set(x["conditions"]) == set(CONDITIONS)
            assert ("intact_by_alpha" in x) == (c["source"] == "delimiter_token")
R = lambda x: round(x, 4)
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
def crit(g):
    return {k: R(v) for k, v in g.items()}
def selection(f):
    g = f["game"]
    e = {"fold": f["fold"], "game": {
        "alpha": g["alpha"], "grid_edge": g["grid_edge"], "edge_saturated": g["edge_saturated"],
        "inner_best_second_gap": R(g["inner_best_second_gap"]),
        "inner_criterion_by_alpha": crit(g["inner_criterion_by_alpha"])},
        "reconstruction_alpha": f["reconstruction"]["alpha"]}
    if "inner_criterion_by_alpha_by_sender_order" in g:
        e["game"]["inner_criterion_by_alpha_by_sender_order"] = {
            o: crit(v) for o, v in g["inner_criterion_by_alpha_by_sender_order"].items()}
    return e
def by_alpha(x):
    return {alpha: {o: [{"correct": [p["correct"], p["total"]], "mean_logp_correct": R(p["mean_logp_correct"]),
                         "presence": R(p["presence"]), "binding": R(p["binding"])}
                        for p in v["by_sender_order"][o]["per_query"]] for o in ORDERS}
            for alpha, v in x.items()}
def donor_status(v):
    # by_donor_fit_status exists only when the swapped donors mix both statuses
    if "by_donor_fit_status" not in v:
        return {"single_status": v.get("donor_fit_status")}
    return {status: {o: [[round(p["donor_follow_rate"] * p["total"]), p["total"]] for p in w["per_query"]]
                     for o, w in z["by_sender_order"].items()}
            for status, z in v["by_donor_fit_status"].items()}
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
            e = cells.setdefault(k + "|" + reg, {
                "fit_order": x["fit_order"], "per_seed": {}, "delta_logp_vs_no_message": {},
                "intact_predicted_labels": {}, "paired": {}, "selections": {},
                "game_alpha_counts": Counter(), "game_alpha_at_grid_edge": 0, "fits": 0})
            assert e["fit_order"] == x["fit_order"]
            v = x["conditions"]
            e["per_seed"][sd] = {cond: q(v[cond]) for cond in v}
            e["delta_logp_vs_no_message"][sd] = {
                cond: {o: R(v[cond]["by_sender_order"][o]["delta_logp_vs_no_message"]) for o in ORDERS} for cond in v}
            e["intact_predicted_labels"][sd] = {o: v["intact"]["by_sender_order"][o]["predicted_labels"] for o in ORDERS}
            e.setdefault("predicted_labels", {})[sd] = {
                cond: {o: v[cond]["by_sender_order"][o]["predicted_labels"] for o in ORDERS}
                for cond in ("intact", "mean_only", "no_message")}
            e["paired"][sd] = paired(x["paired"])
            e["selections"][sd] = [selection(f) for f in x["selections"]]
            for f in x["selections"]:
                e["game_alpha_counts"][str(f["game"]["alpha"])] += 1
                e["game_alpha_at_grid_edge"] += bool(f["game"]["grid_edge"])
                e["fits"] += 1
            if c["source"] == "delimiter_token":
                e.setdefault("intact_by_alpha", {})[sd] = by_alpha(x["intact_by_alpha"])
                e["intact_by_alpha_note"] = x["intact_by_alpha_note"]
                e.setdefault("swapped_donor_follow_by_fit_status", {})[sd] = donor_status(v["swapped"])
for e in cells.values():
    e["game_alpha_counts"] = dict(e["game_alpha_counts"])
# ---- recount from rows
# Row shapes: source-specific conditions carry source and sender_block; mean_only
# carries neither (shared by all sources of a receiver block and regime);
# no_message is a seed-level control with no regime, so its per-regime cells are
# recounted on the rows that share their identity with the cell's intact rows.
rid = lambda r: (r["seed"],) + tuple(tuple(r[n]) if isinstance(r[n], list) else r[n] for n in ROW_ID)
cnt = Counter(); keys = Counter(); ans = Counter(); n = 0
no_message, members = {}, {}
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line); n += 1
        cond, src, reg = r["condition"], r.get("source"), r.get("regime")
        keys[tuple(k for k in ("source", "sender_block", "receiver_block", "regime", "fold") if k in r)] += 1
        k = (r["seed"], src, r.get("sender_block"), r.get("receiver_block"), reg, cond, r["sender_order"], r["object_index"])
        cnt[k + ("n",)] += 1; cnt[k + ("c",)] += bool(r["correct"])
        if cond == "no_message":
            assert reg is None and rid(r) not in no_message
            no_message[rid(r)] = bool(r["correct"])
        if cond != "intact" or src is None:
            continue
        cell = (r["seed"], src, r["sender_block"], r["receiver_block"], reg)
        m = members.setdefault(cell, set())
        # one row per evaluation item: fold must not split or repeat an item
        assert rid(r) not in m
        m.add(rid(r))
        if src in EXTRA_SOURCES and reg in EXTRA_REGIMES:
            col = r["candidates"]["ABCD".index(r["predicted_label"])]
            kind = "correct" if r["correct"] else ("other_object" if col in r["ordered_pair"] else "distractor")
            ans[(src, reg, r["sender_block"], r["seed"], r["sender_order"], r["object_index"], kind)] += 1
for cell, m in members.items():
    for i in m:
        k = cell + ("no_message_joined", i[3], i[4])
        cnt[k + ("n",)] += 1; cnt[k + ("c",)] += no_message[i]
mism = checked = 0
checked_by_condition = Counter()
for s in d["per_seed"]:
    for c in s["cells"]:
        for reg, x in c["regimes"].items():
            for cond, v in x["conditions"].items():
                for o in ORDERS:
                    for p in v["by_sender_order"][o]["per_query"]:
                        cell = (s["seed"], c["source"], c["sender_block"], c["receiver_block"], reg)
                        if cond == "no_message":
                            k = cell + ("no_message_joined", o, p["object_index"])
                        elif cond == "mean_only":
                            k = (s["seed"], None, None, c["receiver_block"], reg, cond, o, p["object_index"])
                        else:
                            k = cell + (cond, o, p["object_index"])
                        checked += 1; checked_by_condition[cond] += 1
                        got = (cnt[k + ("n",)], cnt[k + ("c",)])
                        if got != (p["total"], p["correct"]):
                            mism += 1
                            if mism <= 10:
                                print("MISMATCH", k, "summary", (p["total"], p["correct"]), "rows", got)
print("rows", n, "row key shapes", dict(keys), "cells checked", checked, dict(checked_by_condition), "mismatch", mism)
if mism or not checked:
    sys.exit(1)
answers = {}
for (src, reg, b, sd, o, obj, kind), v in sorted(ans.items()):
    answers.setdefault(src, {}).setdefault(reg, {}).setdefault("S%d" % b, {}).setdefault(str(sd), {}) \
        .setdefault(o, {}).setdefault("q%d" % obj, {"correct": 0, "other_object": 0, "distractor": 0})[kind] = v
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
summary_sha = sha(ps)
print("summary sha256", summary_sha)
json.dump({
    "source": {"file": ps.rsplit("/", 1)[-1], "sha256": summary_sha,
               "rows_file": pr.rsplit("/", 1)[-1], "rows_sha256": sha(pr),
               "rows": n, "recount_cells_checked": checked, "recount_mismatch": mism,
               "batched_forwards": d["batched_forwards"], "planned_forwards": d["planned_forwards"]["total"],
               "code_sha256": d["code_sha256"]},
    "note": "Cell key = source|S<sender block>|R<receiver block>|<regime>. Per sender order (forward, "
            "reversed) and per query (list index = object_index: 0 = first object of the receiver's "
            "canonical order, 1 = second). correct = [count, total]. fit_order = sender orders used to "
            "fit the bridge; scoring always covers both. paired = accuracy difference (intact minus the "
            "named control), mean and standard error over ordered colour pairs, both queries pooled; "
            "delta_logp_vs_no_message, intact_predicted_labels and predicted_labels also pool both queries. The recount "
            "covers correct and total per query only; no_message and mean_only rows are shared across "
            "cells. selections = per seed and fold, criteria rounded. intact_by_alpha "
            "(delimiter_token only) is an outer-set diagnostic, not used for selection, and is not "
            "recounted from rows. mean_only is computed once per receiver block and regime, so it is "
            "identical across sources and sender blocks. extras.intact_answers splits intact answers "
            "into correct, other_object (the other colour of the ordered pair) and distractor. "
            "Game grid of this run: see game_alpha_grid. Seeds share source states and are not "
            "replications.",
    "game_alpha_grid": d["game_alpha_grid"], "control_thresholds": d["control_thresholds"],
    "extras": {"intact_answers": answers}, "controls": controls, "cells": cells},
    open(out, "w"), indent=1, sort_keys=True)
print(len(cells), "cells")
