# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Cells for the described-concept run with lexical folds (full7).

Usage: make_cells11.py <summary json> <rows jsonl.gz> <out json>
Every count is recomputed from the per-row file and compared with the
summary. Lexical regimes: per seed and pooled over seeds (the seeds test
disjoint groups of concepts there). Paired differences are bootstrapped
over concepts, 4,000 draws, seed 1. label_marginal_expectation is the
accuracy of an answerer with the same predicted-label shares that
ignores the row; not_A_label_marginal_expected_correct is its expected
number of correct answers on rows whose correct label is not A.
"""
import collections, gzip, hashlib, json, random, sys
fs, fr, out = sys.argv[1:4]
S = json.load(open(fs))
ctl, cells = {}, collections.defaultdict(dict)
with gzip.open(fr, "rt") as g:
    for l in g:
        r = json.loads(l)
        if "regime" not in r:
            continue
        k = (r["seed"], r["regime"], r["concept"], r["variant"], r["frame"])
        if "site" in r:
            d = cells[(r["regime"], r["site"], r["sender_layer"], str(r["target_layer"]))]
        else:
            d = ctl
        assert k not in d
        d[k] = r
R = lambda x: round(x, 4)
# recount against the summary
mism = n_ent = 0
for ps in S["per_seed"]:
    s = ps["seed"]
    for reg, v in ps["regimes"].items():
        for name, e in v["controls"].items():
            c = sum(r["scores"][name]["correct"] for k, r in ctl.items() if k[0] == s and k[1] == reg)
            n = sum(1 for k in ctl if k[0] == s and k[1] == reg)
            n_ent += 1; mism += (c, n) != (e["correct"], e["n"])
        for cell in v["cells"]:
            rows = [r for k, r in cells[(reg, cell["site"], cell["sender_layer"], str(cell["target_layer"]))].items() if k[0] == s]
            for name, e in cell["conditions"].items():
                if "correct" not in e or name == "no_message":
                    continue
                c = sum(r["scores"][name]["correct"] for r in rows)
                n_ent += 1; mism += (c, len(rows)) != (e["correct"], e["n"])
def boot(byc, B=4000):
    rnd = random.Random(1); m = [sum(v) / len(v) for v in byc.values()]; n = len(m)
    bs = sorted(sum(m[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {"delta": R(sum(m) / n), "ci95": [R(bs[int(.025 * B)]), R(bs[int(.975 * B) - 1])], "n_clusters": n}
def block(keys, rows, matched=None):
    n = len(keys); e = {"n": n, "concepts": len({k[2] for k in keys})}
    cnt = collections.Counter(); pa = collections.Counter(); notA = collections.Counter()
    pred = collections.Counter(); corr = collections.Counter()
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    lp = collections.Counter(); follow = tot = 0
    dpred = collections.Counter(); dlab = collections.Counter()
    ndon = collections.Counter(); ov = collections.Counter()
    for k in keys:
        r, c = rows[k], ctl[k]
        assert r["candidates"] == c["candidates"] and r["correct_label"] == c["correct_label"]
        sc = dict(c["scores"]); sc.update(r["scores"])
        i = sc["intact"]["correct"]; der = sum(sc["deranged/%d" % j]["correct"] for j in range(4)) / 4
        for name, v in sc.items():
            cnt[name] += v["correct"]; pa[name] += v["predicted_label"] == "A"; lp[name] += v["logp_correct"]
            if r["correct_label"] != "A":
                notA[name] += v["correct"]
        pred[sc["intact"]["predicted_label"]] += 1; corr[r["correct_label"]] += 1
        mo = "mean_only/%s" % r["target_layer"]
        ov[r["content_overlap"]] += 1
        ndon[len({r["donors"]["deranged/%d" % j] for j in range(4)})] += 1
        for j in range(4):
            dl = "ABCD"[r["candidates"].index(r["donors"]["deranged/%d" % j])] if r["donors"]["deranged/%d" % j] in r["candidates"] else None
            pl = sc["deranged/%d" % j]["predicted_label"]
            follow += pl == dl; tot += 1; dpred[pl] += 1; dlab[dl] += 1
        d["logp_vs_shuffled_fit"][k[2]].append(sc["intact"]["logp_correct"] - sc["shuffled_fit"]["logp_correct"])
        d["zz_shuffled_fit_logp_vs_no_message"][k[2]].append(sc["shuffled_fit"]["logp_correct"] - sc["no_message"]["logp_correct"])
        d["zz_mean_only_logp_vs_no_message"][k[2]].append(sc[mo]["logp_correct"] - sc["no_message"]["logp_correct"])
        d["mean_only"][k[2]].append(i - sc[mo]["correct"])
        d["no_message_where_sender_text_%s" % ("correct" if sc["sender_text"]["correct"] else "wrong")][k[2]].append(i - sc["no_message"]["correct"])
        d["no_message_%s" % ("occupation" if r["type"] == "occupation" else "other_types")][k[2]].append(i - sc["no_message"]["correct"])
        for name in ("no_message", "keyword_last", "keyword_text", "keyword_map", "keyword_state", "shuffled_fit", "sender_text", "description_text"):
            if name in sc:
                d[name][k[2]].append(i - sc[name]["correct"])
        d["deranged_mean4"][k[2]].append(i - der)
        d["logp_vs_no_message"][k[2]].append(sc["intact"]["logp_correct"] - sc["no_message"]["logp_correct"])
        d["logp_vs_deranged0"][k[2]].append(sc["intact"]["logp_correct"] - sc["deranged/0"]["logp_correct"])
        if "keyword_map" in sc:
            d["keyword_map_vs_its_deranged"][k[2]].append(sc["keyword_map"]["correct"] - sc["keyword_map_deranged"]["correct"])
            d["keyword_map_vs_no_message"][k[2]].append(sc["keyword_map"]["correct"] - sc["no_message"]["correct"])
            d["keyword_state_vs_no_message"][k[2]].append(sc["keyword_state"]["correct"] - sc["no_message"]["correct"])
        d["keyword_last_vs_no_message"][k[2]].append(sc["keyword_last"]["correct"] - sc["no_message"]["correct"])
        if matched is not None:
            d["clean_minus_matched"][k[2]].append(i - matched[k[:1] + ("lexical_matched",) + k[2:]]["scores"]["intact"]["correct"])
    e["correct"] = dict(sorted(cnt.items())); e["predicted_A"] = dict(sorted(pa.items()))
    e["not_A_rows"] = n - corr["A"]; e["not_A_correct"] = dict(sorted(notA.items()))
    e["mean_logp_correct"] = {k: R(v / n) for k, v in sorted(lp.items())}
    e["intact_predicted_labels"] = dict(sorted(pred.items())); e["correct_labels"] = dict(sorted(corr.items()))
    e["label_marginal_expectation"] = R(sum(pred[l] * corr[l] for l in "ABCD") / n / n)
    e["not_A_label_marginal_expected_correct"] = R(sum(pred[l] * corr[l] for l in "BCD") / n)
    e["deranged_predicts_donor_label"] = {"count": follow, "of": tot, "label_share_expectation": R(sum(dpred[l] * dlab[l] for l in "ABCD") / tot / tot), "donor_not_in_candidates": dlab[None]}
    e["distinct_deranged_donors_per_row"] = {str(a): b for a, b in sorted(ndon.items())}
    e["content_overlap_histogram"] = {str(a): b for a, b in sorted(ov.items())}
    e["mean_content_overlap"] = R(sum(a * b for a, b in ov.items()) / n)
    e["sender_text_rows"] = [sum(ctl[k]["scores"]["sender_text"]["correct"] for k in keys), n]
    e["intact_minus"] = {k: boot(v) for k, v in sorted(d.items())}
    return e
res = {}
for cell, rows in sorted(cells.items()):
    reg = cell[0]
    if reg == "seen_descriptions":
        continue
    matched = cells[("lexical_matched",) + cell[1:]] if reg == "lexical_clean" else None
    e = res["%s|%s|S%s|T%s" % cell] = {}
    for s in range(5):
        e[str(s)] = block([k for k in rows if k[0] == s], rows, matched)
    if reg.startswith("lexical"):
        e["pooled"] = block(list(rows), rows, matched)
        by = collections.defaultdict(list)
        for k in rows: by[rows[k]["type"]].append(k)
        e["pooled_by_type"] = {t: {x: b[x] for x in ("n", "concepts", "correct")} for t, b in ((t, block(ks, rows)) for t, ks in sorted(by.items()))}
        for t in e["pooled_by_type"].values():
            t["correct"] = {k: v for k, v in t["correct"].items() if k in ("intact", "no_message", "keyword_last", "keyword_map", "keyword_state", "deranged/0", "shuffled_fit", "description_text", "sender_text")}
folds = {}
for ps in S["per_seed"]:
    for reg in ("lexical_clean", "lexical_matched"):
        v = ps["regimes"][reg]
        folds["%s|%d" % (reg, ps["seed"])] = {
            "n_folds": len(v["folds"]), "zero_overlap_fraction": R(v["zero_overlap_fraction"]),
            "train_items": [len(f["split"]["train_names"]) for f in v["folds"]],
            "left_out": [f.get("excluded_count", f.get("not_drawn_count")) for f in v["folds"]],
            "group_indices": ps["lexical_group_indices"],
            "game_alpha": {"%s|S%s|T%s" % (c["site"], c["sender_layer"], c["target_layer"]): [f["game"]["alpha"] for f in c["fits"]] for c in v["cells"]},
            "keyword_game_alpha": {"%s|S%s|T%s" % (c["site"], c["sender_layer"], c["target_layer"]): [f["keyword_game"]["alpha"] for f in c["fits"] if "keyword_game" in f] for c in v["cells"]},
        }
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"source": {"summary": fs.rsplit("/", 1)[-1], "summary_sha256": h(fs), "rows": fr.rsplit("/", 1)[-1], "rows_sha256": h(fr)},
           "code_sha256_concept_bridge": S["code_sha256"].get("concept_bridge.py"),
           "batched_forwards": [S["batched_forwards"], S["planned_batched_forwards"]["total"]],
           "recount": {"entries": n_ent, "mismatches": mism, "rows": len(ctl) + sum(len(v) for v in cells.values())},
           "items_after_prescreen": len(S["items"]), "lexical_groups_total": S["per_seed"][0]["lexical_groups_total"],
           "seen_positive_control_passed": [ps["seen_positive_control_passed"] for ps in S["per_seed"]],
           "note": "Differences are intact minus the named condition, paired on rows, clustered by concept; keys starting with zz_ are the named control minus no message; no_message_where_* and no_message_occupation/other_types are intact minus no message on that subset of rows. keyword_last, keyword_text, description_text, sender_text are text controls; keyword_map is a map fitted on sender states of the last content word alone; keyword_state is the main map applied to those states.",
           "lexical_folds": folds, "cells": res}, open(out, "w"), indent=1, sort_keys=True)
print("recount", n_ent, mism)
