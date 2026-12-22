"""Derive cells for the category run with the lexicon identity map.

Usage: make_cells12.py <summary.json> <rows.jsonl.gz> <out.json>

Every count is recomputed from the per-row file and compared with the
run summary. Bootstraps resample whole clusters (category or exemplar)
after pooling the five covering partitions; seeds share source states
and are not independent replications.
"""
import collections
import gzip
import hashlib
import json
import random
import sys

N_BOOT = 2000


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cell_key(r):
    if "site" in r:
        return f"S{r['sender_layer']}/{r['target_layer']}"
    return "controls"


def boot(pairs, rng):
    """pairs: {cluster: [sum_delta, n]}; equal-weight cluster means."""
    means = [s / n for s, n in pairs.values()]
    k = len(means)
    point = sum(means) / k
    draws = []
    for _ in range(N_BOOT):
        draws.append(sum(means[rng.randrange(k)] for _ in range(k)) / k)
    draws.sort()
    return {"delta": point, "ci95": [draws[int(0.025 * N_BOOT)],
                                     draws[int(0.975 * N_BOOT) - 1]],
            "n_clusters": k}


def main():
    summary_path, rows_path, out_path = sys.argv[1:4]
    summary = json.load(open(summary_path))
    rows, markers = [], 0
    with gzip.open(rows_path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if "regime" in r:
                rows.append(r)
            else:
                markers += 1

    # ---- recount against the summary -------------------------------
    cnt = collections.defaultdict(lambda: [0, 0, 0.0])
    for r in rows:
        for cond, s in r["scores"].items():
            a = cnt[(r["seed"], r["regime"], cell_key(r), cond)]
            a[0] += 1
            a[1] += bool(s["correct"])
            a[2] += s["logp_correct"]
    checked = mismatch = 0
    for ps in summary["per_seed"]:
        for rn, reg in ps["regimes"].items():
            for cond, v in reg["controls"].items():
                if cond.startswith("span_oracle") and "n" not in v:
                    continue
                a = cnt.get((ps["seed"], rn, "controls", cond))
                checked += 1
                if (a is None or a[0] != v["n"] or a[1] != v["correct"]
                        or abs(a[2] / a[0] - v["logp_correct"]) > 1e-9):
                    mismatch += 1
            for c in reg["cells"]:
                ck = f"S{c['sender_layer']}/{c['target_layer']}"
                for cond, v in c["conditions"].items():
                    if cond in ("deranged", "no_message"):
                        continue
                    a = cnt.get((ps["seed"], rn, ck, cond))
                    checked += 1
                    if (a is None or a[0] != v["n"] or a[1] != v["correct"]
                            or abs(a[2] / a[0] - v["logp_correct"]) > 1e-9):
                        mismatch += 1

    # ---- pooled tables ----------------------------------------------
    pooled = collections.defaultdict(
        lambda: {"n": 0, "correct": 0, "logp_sum": 0.0, "predicted_A": 0})
    per_seed = collections.defaultdict(dict)
    for (seed, rn, ck, cond), a in cnt.items():
        p = pooled[(rn, ck, cond)]
        p["n"] += a[0]
        p["correct"] += a[1]
        p["logp_sum"] += a[2]
        per_seed[(rn, ck, cond)][seed] = a[1]
    for r in rows:
        for cond, s in r["scores"].items():
            pooled[(r["regime"], cell_key(r), cond)]["predicted_A"] += (
                s["predicted_label"] == "A")
    tables = {}
    for (rn, ck, cond), p in sorted(pooled.items()):
        seeds = per_seed[(rn, ck, cond)]
        tables.setdefault(rn, {}).setdefault(ck, {})[cond] = {
            "n": p["n"], "correct": p["correct"],
            "accuracy": p["correct"] / p["n"],
            "logp_correct": p["logp_sum"] / p["n"],
            "predicted_A": p["predicted_A"],
            "correct_by_seed": [seeds[s] for s in sorted(seeds)],
        }

    # ---- held-out categories: paired contrasts ---------------------
    hoc = [r for r in rows if r["regime"] == "held_out_categories"]
    ctrl = {}
    for r in hoc:
        if "site" not in r:
            ctrl[(r["seed"], r["fold"], r["exemplar"], r["frame"])] = r
    contrasts = [
        ("intact", "ctrl:no_message"), ("intact", "shuffled_fit"),
        ("intact", "ctrl:mean_only/{t}"), ("intact", "same_category_donor"),
        ("identity_bridge", "intact"), ("identity_bridge", "ctrl:no_message"),
        ("lexicon_bridge", "identity_bridge"),
        ("lexicon_bridge", "ctrl:identity_oracle/{t}"),
        ("lexicon_bridge", "ctrl:literal_exemplar"),
        ("ctrl:span_oracle/{t}", "ctrl:no_message"),
        ("intact", "ctrl:span_oracle/{t}"),
        ("ctrl:lexicon_mean/{t}", "ctrl:no_message"),
    ]
    rng = random.Random(20261222)
    paired = {}
    extra = {}
    for ck in sorted({cell_key(r) for r in hoc if "site" in r}):
        cell_rows = [r for r in hoc if "site" in r and cell_key(r) == ck]
        t = str(cell_rows[0]["target_layer"])

        def score(r, name, t=t):
            if name.startswith("ctrl:"):
                c = ctrl[(r["seed"], r["fold"], r["exemplar"], r["frame"])]
                return c["scores"][name[5:].replace("{t}", t)]
            return r["scores"][name]

        out = {}
        for a, b in contrasts:
            acc = {"category": collections.defaultdict(lambda: [0.0, 0]),
                   "exemplar": collections.defaultdict(lambda: [0.0, 0])}
            lp = {"category": collections.defaultdict(lambda: [0.0, 0]),
                  "exemplar": collections.defaultdict(lambda: [0.0, 0])}
            for r in cell_rows:
                sa, sb = score(r, a), score(r, b)
                for unit, key in (("category", r["type"]),
                                  ("exemplar", r["exemplar"])):
                    acc[unit][key][0] += sa["correct"] - sb["correct"]
                    acc[unit][key][1] += 1
                    lp[unit][key][0] += (sa["logp_correct"]
                                         - sb["logp_correct"])
                    lp[unit][key][1] += 1
            name = (a + "_minus_" + b).replace("ctrl:", "").replace(
                "/{t}", "")
            out[name] = {
                unit: {"accuracy": boot(acc[unit], rng),
                       "logp_correct": boot(lp[unit], rng)}
                for unit in ("category", "exemplar")}
        paired[ck] = out

        # rows whose correct label is not A, donor following, categories
        not_a = [r for r in cell_rows if r["correct_label"] != "A"]
        na = {"n": len(not_a)}
        for name in ("intact", "shuffled_fit", "identity_bridge",
                     "lexicon_bridge", "same_category_donor",
                     "ctrl:no_message", "ctrl:mean_only/{t}",
                     "ctrl:span_oracle/{t}", "ctrl:lexicon_mean/{t}"):
            pred = collections.Counter()
            gold = collections.Counter()
            hit = 0
            for r in not_a:
                s = score(r, name)
                pred[s["predicted_label"]] += 1
                gold[r["correct_label"]] += 1
                hit += bool(s["correct"])
            exp = sum(pred[lab] * gold[lab] for lab in "BCD") / len(not_a)
            na[name.replace("ctrl:", "").replace("/{t}", "")] = {
                "correct": hit, "label_marginal_expected_correct": exp}
        follow = {}
        for name in ("deranged_in_candidates", "lexicon_bridge_deranged",
                     "deranged/0"):
            n = f = 0
            for r in cell_rows:
                dt = r["donor_types"][name]
                if dt in r["candidates"]:
                    n += 1
                    lab = "ABCD"[r["candidates"].index(dt)]
                    f += r["scores"][name]["predicted_label"] == lab
            follow[name] = {"rows_with_donor_category_in_candidates": n,
                            "predicts_donor_category": f}
        by_cat = collections.defaultdict(
            lambda: collections.defaultdict(lambda: [0, 0]))
        for r in cell_rows:
            for name in ("intact", "identity_bridge", "lexicon_bridge",
                         "ctrl:literal_exemplar", "ctrl:no_message"):
                a2 = by_cat[r["type"]][name.replace("ctrl:", "")]
                a2[0] += 1
                a2[1] += bool(score(r, name)["correct"])
        extra[ck] = {
            "not_A_rows": na, "donor_following": follow,
            "correct_by_category": {
                c: {k: {"n": v[0], "correct": v[1]} for k, v in d.items()}
                for c, d in sorted(by_cat.items())}}

    # ---- penalty selection -----------------------------------------
    sel = collections.defaultdict(lambda: collections.Counter())
    span = collections.defaultdict(list)
    lex_rec = []
    for ps in summary["per_seed"]:
        for rn, reg in ps["regimes"].items():
            for c in reg["cells"]:
                for fit in c["fits"]:
                    for name, g in fit.items():
                        if not isinstance(g, dict) or "alpha" not in g:
                            continue
                        grid = [float(a) for a in g["inner_criterion_by_alpha"]]
                        edge = ("lower" if g["alpha"] == min(grid) else
                                "upper" if g["alpha"] == max(grid) else
                                "interior")
                        sel[f"{rn}/{name}"][
                            f"{edge}{'/saturated' if g.get('edge_saturated') else ''}"] += 1
                        if name == "lexicon_game":
                            lex_rec.append(
                                (str(c["target_layer"]),
                                 g["relative_reconstruction_error"]))
            for fold in reg["folds"]:
                for k, v in fold.get("controls", {}).items():
                    if k.startswith("span_oracle"):
                        span[k].append([v["span_rank"],
                                        v["span_energy_fraction"]])
    lex = {w for w, _ in summary["lexicon"]["entries"]}
    exemplars = {r["exemplar"] for r in rows}
    cats = {c for r in rows for c in r["candidates"]}
    p5 = {w[:5] for w in exemplars | cats}

    by_len = {}
    for label, keep in (("three_letters_or_fewer", lambda w: len(w) <= 3),
                        ("four_letters_or_more", lambda w: len(w) >= 4)):
        n = hit = 0
        for r in hoc:
            if "site" in r and keep(r["exemplar"]):
                n += 1
                hit += bool(r["scores"]["lexicon_bridge"]["correct"])
        tn = th = 0
        for r in ctrl.values():
            if keep(r["exemplar"]):
                tn += 1
                th += bool(r["scores"]["literal_exemplar"]["correct"])
        by_len[label] = {
            "exemplars": len({r["exemplar"] for r in ctrl.values()
                              if keep(r["exemplar"])}),
            "lexicon_bridge_six_cells": {"n": n, "correct": hit},
            "literal_exemplar": {"n": tn, "correct": th}}
    share = collections.Counter()
    for ps in summary["per_seed"]:
        for fold in ps["category_partition"]:
            for i, a in enumerate(sorted(fold)):
                for b in sorted(fold)[i + 1:]:
                    share[(a, b)] += 1
    n_cat = len(cats)
    hist = collections.Counter(share.values())
    hist[0] = n_cat * (n_cat - 1) // 2 - len(share)
    lexicon_words = sorted(lex)

    out = {
        "category_pairs_by_times_sharing_a_fold": {
            str(k): v for k, v in sorted(hist.items())},
        "lexicon_sample_first_40_sorted": lexicon_words[:40],
        "lexicon_hand_probe_of_near_words_present": sorted(
            lex & {"salt", "tomato", "plane", "angry", "math", "fever",
                   "shirt", "juice", "silver", "wine", "horse", "eagle",
                   "happy", "train", "table", "physics", "soccer",
                   "drink", "glass", "brew", "cloth", "wear", "knife",
                   "fork", "door", "house", "corn"}),
        "sources": {"summary_sha256": sha(summary_path),
                    "rows_sha256": sha(rows_path)},
        "code_sha256_concept_bridge": summary["code_sha256"][
            "concept_bridge.py"],
        "config": {k: summary["config"][k] for k in (
            "task", "seeds", "sender_layers", "target_layers",
            "game_alphas", "category_folds", "lexicon_size",
            "sender_rev", "receiver_rev")},
        "forwards": {"planned": summary["planned_batched_forwards"]["total"],
                     "done_in_seeds": sum(p["batched_forwards"]
                                          for p in summary["per_seed"])},
        "rows": {"scored": len(rows), "markers": markers},
        "recount": {"summary_entries_checked": checked,
                    "mismatches": mismatch},
        "category_partitions": [p["category_partition"]
                                for p in summary["per_seed"]],
        "exemplars": len(exemplars), "categories": sorted(cats),
        "lexicon": {
            "size": len(lex), "eligible": summary["lexicon"]["eligible"],
            "sha256": summary["lexicon"]["sha256"],
            "exact_overlap_with_exemplars_or_categories":
                sorted(lex & (exemplars | cats)),
            "five_letter_prefix_overlap":
                sorted(w for w in lex if len(w) >= 5 and w[:5] in p5),
            "relative_reconstruction_error_range_by_target": {
                t: [min(e for tt, e in lex_rec if tt == t),
                    max(e for tt, e in lex_rec if tt == t)]
                for t in sorted({tt for tt, _ in lex_rec})}},
        "held_out_categories_by_exemplar_length": by_len,
        "tables": tables,
        "held_out_categories_paired": paired,
        "held_out_categories_extra": extra,
        "penalty_selection": {k: dict(v) for k, v in sorted(sel.items())},
        "span_oracle_rank_and_energy": {
            k: {"rank_range": [min(x[0] for x in v), max(x[0] for x in v)],
                "energy_fraction_range": [min(x[1] for x in v),
                                          max(x[1] for x in v)],
                "folds": len(v)} for k, v in span.items()},
        "bootstrap": {"draws": N_BOOT, "seed": 20261222,
                      "note": "cluster means weighted equally"},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("recount", checked, "mismatch", mismatch, "rows", len(rows))


if __name__ == "__main__":
    main()
