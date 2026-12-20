# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the schema-4 ridge_bridge run and its ridge_rows output.

Usage: make_cells4.py <ridge_bridge summary json> <ridge_rows json> <out json>
"""
import hashlib, json, sys
from collections import Counter
ps, pr, out = sys.argv[1:4]
R = lambda x: round(x, 4)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
d, r = json.load(open(ps)), json.load(open(pr))
assert d["complete"] and d["schema_version"] == 4 and r["cross_check"]["passed"]
assert r["sha256"]["summary"] == sha(ps)
key = lambda c, rank, mode: "|".join([c["regime"], c["site"], "S%s" % c["sender_layer"], "T%s" % c["target_layer"], "rank_%s" % rank, mode])
cells = {}
for s in d["per_seed"]:
    for reg, x in s["regimes"].items():
        for c in x["cells"]:
            ctl = x["shared_controls"][c["shared_controls_ref"]]
            for mode, m in c["selection_modes"].items():
                for rank, g in m["game"].items():
                    e = cells.setdefault(key(c, rank, mode), {"per_seed": {}, "alpha_counts": Counter(), "alpha_at_grid_edge": 0, "fits": 0})
                    co = g["conditions"]
                    e["per_seed"][str(s["seed"])] = {
                        "intact": [co["intact"]["correct"], co["intact"]["total"]],
                        "deranged": [co["deranged"]["correct"], co["deranged"]["total"]],
                        "deranged_in_candidates": [co["deranged_in_candidates"]["correct"], co["deranged_in_candidates"]["total"]],
                        "shuffled_fit": [co["shuffled_fit"]["correct"], co["shuffled_fit"]["total"]],
                        "no_message": [ctl["no_message"]["correct"], ctl["no_message"]["total"]],
                        "text": [ctl["text"]["correct"], ctl["text"]["total"]],
                        "native": [ctl["native"]["correct"], ctl["native"]["total"]],
                        "intact_logp_minus_no_message": R(co["intact"]["delta_logp_vs_no_message"]),
                        "paired_logp_intact_minus_deranged": R(g["paired_intact_minus_deranged"]["logp_correct"]),
                        "intact_predicted_A": co["intact"]["predicted_labels"][0],
                    }
                    for f in m.get("held_out_name_folds", []) if rank == "full" and isinstance(m.get("held_out_name_folds"), list) else []:
                        e["alpha_counts"][str(f["alpha"])] += 1
                        e["alpha_at_grid_edge"] += bool(f["lambda_at_grid_edge"])
                        e["fits"] += 1
for c in r["cells"]:
    e = cells[key(c, c["rank"], c["selection_mode"])]
    la = c["label_accuracy"]
    e["not_A"] = {cond: [x["not_A"]["correct"], x["not_A"]["total"]] for cond, x in la.items()}
    e["intact_acc_by_correct_label"] = {k: R(v["accuracy"]) for k, v in la["intact"]["by_correct_label"].items()}
    e["not_A_intact_minus_by_name"] = {k: {"mean": R(v["mean"]), "se": R(v["se"]), "n_names": v["n_names"]} for k, v in c["not_A_intact_minus"].items()}
for e in cells.values():
    e["alpha_counts"] = dict(e["alpha_counts"])
# --- derived contrasts cited in the note ---
import statistics as st
def paired(a, b):
    na = {x["name"]: x["accuracy_intact"] for x in a["per_name"]}
    nb = {x["name"]: x["accuracy_intact"] for x in b["per_name"]}
    assert na.keys() == nb.keys()
    v = [na[k] - nb[k] for k in sorted(na)]
    return {"mean": R(st.mean(v)), "se": R(st.stdev(v) / len(v) ** 0.5), "n_names": len(v)}
rc = {key(c, c["rank"], c["selection_mode"]): c for c in r["cells"]}
H = "held_out_names|name_last_token|%s|%s|rank_full|game"
contrasts = {"paired_accuracy_by_name": {
    "S11_embed_minus_T0_game": paired(rc[H % ("S11", "Tembed")], rc[H % ("S11", "T0")]),
    "S21_embed_minus_T0_game": paired(rc[H % ("S21", "Tembed")], rc[H % ("S21", "T0")]),
    "S21_minus_S11_T0_game": paired(rc[H % ("S21", "T0")], rc[H % ("S11", "T0")]),
    "S21_minus_S11_embed_game": paired(rc[H % ("S21", "Tembed")], rc[H % ("S11", "Tembed")]),
    "S23_minus_S11_T0_game": paired(rc[H % ("S23", "T0")], rc[H % ("S11", "T0")]),
    "game_minus_reconstruction_S11_T0": paired(rc[H % ("S11", "T0")], rc[(H % ("S11", "T0")).replace("|game", "|reconstruction")]),
}, "inner_logp_at_0.1_minus_at_1_mean_over_fits": {}, "donor_follow": {}, "main_game_cell_intact_by_seed_and_template": {}}
for s in d["per_seed"]:
    for c in s["regimes"]["held_out_names"]["cells"]:
        m = c["selection_modes"]["game"]
        k = key(c, "full", "game")
        contrasts["inner_logp_at_0.1_minus_at_1_mean_over_fits"].setdefault(k, []).extend(f["inner_criterion_by_alpha"]["0.1"] - f["inner_criterion_by_alpha"]["1.0"] for f in m["held_out_name_folds"])
        if k == H % ("S11", "T0"):
            for cond in ("deranged_in_candidates", "deranged"):
                x = m["game"]["full"]["conditions"][cond]
                contrasts["donor_follow"].setdefault(cond, {})[str(s["seed"])] = {"donor_present": x["donor_present"], "donor_chosen": x["donor_chosen"], "rate": R(x["donor_follow_rate"]), "rate_no_message": R(x["donor_follow_rate_no_message"])}
contrasts["inner_logp_at_0.1_minus_at_1_mean_over_fits"] = {k: {"mean": R(st.mean(v)), "n_fits": len(v)} for k, v in contrasts["inner_logp_at_0.1_minus_at_1_mean_over_fits"].items()}
for seed, x in rc[H % ("S11", "T0")]["by_template"]["per_seed"].items():
    contrasts["main_game_cell_intact_by_seed_and_template"][seed] = {t: [v["intact"]["correct"], v["intact"]["total"]] for t, v in x.items()}
lows = [min(e["per_seed"], key=lambda s: e["per_seed"][s]["intact"][0]) for k, e in cells.items() if k.startswith("held_out_names")]
contrasts["lowest_seed_counts_held_out"] = dict(Counter(lows))
src = {"summary": {"file": ps.split("/")[-1], "sha256": sha(ps)}, "ridge_rows": {"file": pr.split("/")[-1], "sha256": sha(pr), "inputs_sha256": r["sha256"]},
       "cross_check": {k: r["cross_check"][k] for k in ("cells_compared", "conditions_compared", "shared_controls_compared", "mismatches", "pairing_errors", "passed")},
       "game_alpha_grid": d["game_alpha_grid"], "alpha_grid": d["alpha_grid"], "seeds": d["config"]["seeds"], "n_names": len(d["names"])}
json.dump({"ridge_full2": {"source": src, "cells": cells, "contrasts": contrasts}, "_notes": "Counts are [correct, total]. Deranged pools four draws. Alpha counts are over (seed, outer fold) fits of the held-out-name regime and are listed on the rank_full key only. Seeds share source states."}, open(out, "w"), indent=1, sort_keys=True)
print(len(cells))
