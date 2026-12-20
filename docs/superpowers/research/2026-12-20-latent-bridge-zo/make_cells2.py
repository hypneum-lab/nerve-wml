# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the ridge per-row stratification and the two-object controls.

Usage: make_cells2.py <ridge_rows output json> <twoobj_controls json> <out json>
"""
import hashlib
import json
import sys

rows_p, ctl_p, out = sys.argv[1:4]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
R = lambda x: round(x, 4)  # noqa: E731
rows = json.load(open(rows_p))
ctl = json.load(open(ctl_p))
cells = {}

S = {"source": {"file": rows_p.split("/")[-1], "sha256": sha(rows_p), "inputs_sha256": rows["sha256"]},
     "cross_check": {k: rows["cross_check"][k] for k in ("cells_compared", "shared_controls_compared", "mismatches", "pairing_errors", "passed")},
     "cells": {}}
for c in rows["cells"]:
    if c["regime"] != "held_out_names":
        continue
    key = "|".join([c["regime"], c["site"], "S%s" % c["sender_layer"], "T%s" % c["target_layer"], "rank_%s" % c["rank"]])
    e = {}
    e["intact_acc_by_template_pooled"] = {t: R(v["intact"]["accuracy"]) for t, v in c["by_template"]["pooled"].items()}
    e["intact_acc_by_template_per_seed"] = {s: {t: R(v["intact"]["accuracy"]) for t, v in tv.items()} for s, tv in c["by_template"]["per_seed"].items()}
    e["native_acc_by_template_min"] = R(min(v["native"]["accuracy"] for v in c["by_template"]["pooled"].values()))
    e["intact_acc_by_correct_label"] = {k: R(v["accuracy"]) for k, v in c["by_correct_label"].items()}
    lab = c["by_correct_label"]
    e["intact_acc_correct_label_not_A"] = R(sum(lab[k]["correct"] for k in "BCD") / sum(lab[k]["total"] for k in "BCD"))
    conf = c["confusion_predicted_x_correct"]
    e["errors_total"] = sum(conf[p][t] for p in conf for t in conf[p] if p != t)
    e["errors_predicted_A"] = sum(conf["A"][t] for t in conf["A"] if t != "A")
    e["seed_centred_acc"] = {f: {b: {"mean": R(v["seed_centred"]["accuracy_intact"]["mean"]), "se": R(v["seed_centred"]["accuracy_intact"]["se"]), "n_names": v["seed_centred"]["accuracy_intact"]["n_names"]} for b, v in bins.items()} for f, bins in c["stratification"].items()}
    e["pooled_acc"] = {f: {b: R(v["accuracy_intact"]["mean"]) for b, v in bins.items()} for f, bins in c["stratification"].items()}
    e["closest_distractor"] = {k: {"errors": v["errors"], "unique_nearest_errors": v["unique_nearest_errors"], "unique_nearest_rate_by_name": {kk: (R(x) if isinstance(x, float) else x) for kk, x in v["name_clustered"]["unique_nearest_rate"].items()}} for k, v in c["closest_distractor_on_error"].items()}
    acc = [x["accuracy_intact"] for x in c["per_name"]]
    e["per_name_acc_min_max"] = [R(min(acc)), R(max(acc))]
    S["cells"][key] = e
cells["ridge_rows_full"] = S

C = {"source": {"file": ctl_p.split("/")[-1], "sha256": sha(ctl_p), "code_sha256": ctl["code_sha256"]},
     "seeds": ctl["config"]["seeds"], "planned_forward_passes": ctl["planned_forward_passes"], "actual_forward_passes": ctl["actual_forward_passes"]}
pp = ctl["position_probes"]["positions"]
C["probe_acc_by_position_block"] = {pos: {L: {t: R(b[t]["test_accuracy"]) for t in b if isinstance(b[t], dict) and "test_accuracy" in b[t]} for L, b in v.items()} for pos, v in pp.items()}
C["binding_acc"] = {L: {d: {t: R(x[t]["test_accuracy"]) for t in x} for d, x in v.items()} for L, v in ctl["binding"].items() if isinstance(v, dict)}
C["binding_noun_pairs_seen_in_training"] = ctl["binding"]["noun_pairs_seen_in_training"]
s = ctl["sensitivity"]
C["sensitivity"] = {"layer": s["layer"], "mean_dimension_std": s["mean_dimension_std"], "n_baselines_at_chance": s["n_baselines_at_chance"],
                    "smallest_detected_amplitude_per_draw": [d["smallest_detected_amplitude"] for d in s["draws"]],
                    "acc_at_smallest_amplitude_per_draw": [R(d["amplitudes"][0]["test_accuracy"]) for d in s["draws"]],
                    "baseline_acc_per_draw": [R(d["baseline"]["test_accuracy"]) for d in s["draws"]]}
abl = {}
for sd in ctl["per_seed"]:
    for c in sd["cells"]:
        e = abl.setdefault("|".join([c["slot"], c["condition"], "block_%s" % c["layer"]]), {"acc": [], "acc_per_query": []})
        e["acc"].append(R(c["accuracy"]))
        e["acc_per_query"].append([R(q["accuracy"]) for q in c["per_query"]])
C["ablation_acc_per_seed"] = abl
C["baseline_correct_per_seed"] = [sd["baseline"]["correct"] for sd in ctl["per_seed"]]
C["baseline_total"] = ctl["per_seed"][0]["baseline"]["total"]
C["colour_embedding_zero_acc_per_seed_per_query"] = [[[R(q["baseline_accuracy"]), R(q["ablated_accuracy"])] for q in sd["checks"]["colour_necessity"]["per_query"]] for sd in ctl["per_seed"]]
C["attention_mask_control"] = ctl["attention_mask_control"]
cells["twoobj_controls_full"] = C
cells["_notes"] = "Derived cells. Lists are per seed. Ablations replace one block output at one position in the full-text prompt."
json.dump(cells, open(out, "w"), indent=1, sort_keys=True)
print(len(S["cells"]), "row cells;", len(abl), "ablation cells")
