"""Derive cells for the described-concept run with word maps and the
lexical paraphrase regime.

Usage: make_cells13.py <summary.json> <rows.jsonl.gz> <out.json>

Every count is recomputed from the per-row file and compared with the
run summary. Lexical test groups are disjoint across seeds, so the
pooled lexical tables hold each concept once per regime; bootstraps
resample whole concepts with equal weight.
"""
import collections
import gzip
import hashlib
import json
import random
import sys

N_BOOT = 10000
SINGLE = ("last", "penultimate", "antepenultimate")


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


def boot(clusters, rng):
    means = [s / n for s, n in clusters.values()]
    k = len(means)
    draws = sorted(sum(means[rng.randrange(k)] for _ in range(k)) / k
                   for _ in range(N_BOOT))
    return {"delta": sum(means) / k, "n_clusters": k,
            "ci95": [draws[int(0.025 * N_BOOT)],
                     draws[int(0.975 * N_BOOT) - 1]]}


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
    def table(sel):
        agg = collections.defaultdict(
            lambda: {"n": 0, "correct": 0, "logp_sum": 0.0,
                     "predicted_A": 0})
        for r in sel:
            for cond, s in r["scores"].items():
                a = agg[(cell_key(r), cond)]
                a["n"] += 1
                a["correct"] += bool(s["correct"])
                a["logp_sum"] += s["logp_correct"]
                a["predicted_A"] += s["predicted_label"] == "A"
        out = {}
        for (ck, cond), a in sorted(agg.items()):
            out.setdefault(ck, {})[cond] = {
                "n": a["n"], "correct": a["correct"],
                "accuracy": a["correct"] / a["n"],
                "logp_correct": a["logp_sum"] / a["n"],
                "predicted_A": a["predicted_A"]}
        return out

    by_regime = collections.defaultdict(list)
    for r in rows:
        by_regime[r["regime"]].append(r)
    tables = {rn: table(rs) for rn, rs in by_regime.items()}
    tables["lexical_paraphrase_zero_overlap"] = table(
        [r for r in by_regime["lexical_paraphrase"]
         if r["content_overlap"] == 0])
    per_seed_counts = collections.defaultdict(dict)
    for (seed, rn, ck, cond), a in cnt.items():
        if cond in ("intact", "no_message", "keyword_map/bag",
                    "keyword_map/target", "fitted_variant"):
            per_seed_counts[f"{rn}/{ck}/{cond}"][seed] = [a[1], a[0]]

    # ---- paired contrasts over concepts -----------------------------
    rng = random.Random(20261223)
    paired, extra = {}, {}
    contrast_sets = {
        "lexical_clean": [
            ("intact", "ctrl:no_message"), ("intact", "shuffled_fit"),
            ("intact", "ctrl:mean_only/{t}"),
            ("intact", "keyword_map"), ("intact", "keyword_state"),
            ("intact", "keyword_map/penultimate"),
            ("intact", "keyword_map/antepenultimate"),
            ("intact", "keyword_inner_best"),
            ("intact", "keyword_test_max"), ("intact", "keyword_map/bag"),
            ("keyword_map/bag", "keyword_map"),
            ("keyword_map/bag", "ctrl:no_message"),
            ("keyword_map/bag", "ctrl:mean_only/{t}"),
            ("keyword_map/bag", "keyword_map_deranged/bag"),
            ("keyword_map", "ctrl:no_message"),
            ("keyword_map/penultimate", "ctrl:no_message"),
            ("keyword_map/antepenultimate", "ctrl:no_message"),
            ("keyword_inner_best", "ctrl:no_message"),
            ("keyword_state", "ctrl:no_message"),
            ("keyword_map/target", "ctrl:no_message"),
            ("keyword_map/target", "ctrl:text"),
            ("ctrl:mean_only/{t}", "ctrl:no_message"),
            ("shuffled_fit", "ctrl:no_message"),
        ],
        "lexical_paraphrase": [
            ("intact", "ctrl:no_message"), ("intact", "shuffled_fit"),
            ("intact", "ctrl:mean_only/{t}"),
            ("fitted_variant", "intact"),
            ("ctrl:mean_only/{t}", "ctrl:no_message"),
        ],
    }
    for rn, contrasts in contrast_sets.items():
        ctrl = {(r["seed"], r["fold"], r["concept"], r["frame"]): r
                for r in by_regime[rn] if "site" not in r}
        for subset in ("all", "zero_overlap"):
            if subset == "zero_overlap" and rn != "lexical_paraphrase":
                continue
            for ck in sorted({cell_key(r) for r in by_regime[rn]
                              if "site" in r}):
                cell_rows = [
                    r for r in by_regime[rn]
                    if "site" in r and cell_key(r) == ck
                    and (subset == "all" or r["content_overlap"] == 0)]
                t = str(cell_rows[0]["target_layer"])

                def score(r, name, t=t, ctrl=ctrl):
                    if name.startswith("ctrl:"):
                        c = ctrl[(r["seed"], r["fold"], r["concept"],
                                  r["frame"])]
                        return c["scores"][name[5:].replace("{t}", t)]
                    return r["scores"][name]

                out = {}
                for a, b in contrasts:
                    acc = collections.defaultdict(lambda: [0.0, 0])
                    lp = collections.defaultdict(lambda: [0.0, 0])
                    for r in cell_rows:
                        sa, sb = score(r, a), score(r, b)
                        acc[r["concept"]][0] += sa["correct"] - sb["correct"]
                        acc[r["concept"]][1] += 1
                        lp[r["concept"]][0] += (sa["logp_correct"]
                                                - sb["logp_correct"])
                        lp[r["concept"]][1] += 1
                    name = (a + "_minus_" + b).replace("ctrl:", "").replace(
                        "/{t}", "")
                    out[name] = {"accuracy": boot(acc, rng),
                                 "logp_correct": boot(lp, rng)}
                tag = rn if subset == "all" else rn + "_zero_overlap"
                paired.setdefault(tag, {})[ck] = out

                # rows whose answer is not A; label-marginal expectation
                names = [n for n in (
                    "intact", "shuffled_fit", "keyword_map",
                    "keyword_state", "keyword_inner_best",
                    "keyword_test_max", "keyword_map/bag",
                    "keyword_map/target", "fitted_variant",
                    "ctrl:no_message", "ctrl:mean_only/{t}")
                    if n.startswith("ctrl:") or n in cell_rows[0]["scores"]]
                not_a = [r for r in cell_rows if r["correct_label"] != "A"]
                na = {"n": len(not_a)}
                for name in names:
                    pred = collections.Counter()
                    gold = collections.Counter()
                    hit = 0
                    for r in not_a:
                        s = score(r, name)
                        pred[s["predicted_label"]] += 1
                        gold[r["correct_label"]] += 1
                        hit += bool(s["correct"])
                    exp = sum(pred[lab] * gold[lab]
                              for lab in "BCD") / len(not_a)
                    na[name.replace("ctrl:", "").replace("/{t}", "")] = {
                        "correct": hit,
                        "label_marginal_expected_correct": exp}
                by_type = collections.defaultdict(
                    lambda: collections.defaultdict(lambda: [0, 0]))
                for r in cell_rows:
                    for name in names:
                        a2 = by_type[r["type"]][
                            name.replace("ctrl:", "").replace("/{t}", "")]
                        a2[0] += 1
                        a2[1] += bool(score(r, name)["correct"])
                follow = {}
                for name in ("deranged/0", "keyword_map_deranged/bag",
                             "keyword_map_deranged/target"):
                    if name not in cell_rows[0]["scores"]:
                        continue
                    dkey = name if name in cell_rows[0]["donors"] \
                        else "deranged/0"
                    n = f = 0
                    for r in cell_rows:
                        donor = r["donors"][dkey]
                        if donor in r["candidates"]:
                            n += 1
                            lab = "ABCD"[r["candidates"].index(donor)]
                            f += r["scores"][name]["predicted_label"] == lab
                    follow[name] = {"rows_with_donor_in_candidates": n,
                                    "predicts_donor": f}
                extra.setdefault(tag, {})[ck] = {
                    "not_A_rows": na, "donor_following": follow,
                    "correct_by_type": {
                        ty: {k: {"n": v[0], "correct": v[1]}
                             for k, v in d.items()}
                        for ty, d in sorted(by_type.items())}}

    # paraphrase minus clean: per concept, not paired by row
    pmc = {}
    for ck in sorted({cell_key(r) for r in by_regime["lexical_clean"]
                      if "site" in r}):
        for subset in ("all", "zero_overlap"):
            clus = collections.defaultdict(lambda: [[0, 0], [0, 0]])
            for i, rn in enumerate(("lexical_paraphrase", "lexical_clean")):
                for r in by_regime[rn]:
                    if "site" not in r or cell_key(r) != ck:
                        continue
                    if (i == 0 and subset == "zero_overlap"
                            and r["content_overlap"] != 0):
                        continue
                    clus[r["concept"]][i][0] += bool(
                        r["scores"]["intact"]["correct"])
                    clus[r["concept"]][i][1] += 1
            d = {c: [v[0][0] / v[0][1] - v[1][0] / v[1][1], 1]
                 for c, v in clus.items() if v[0][1] and v[1][1]}
            pmc.setdefault(subset, {})[ck] = boot(d, rng)

    # ---- penalty selection ------------------------------------------
    sel = collections.defaultdict(collections.Counter)
    inner_best = collections.Counter()
    for ps in summary["per_seed"]:
        for rn, reg in ps["regimes"].items():
            for c in reg["cells"]:
                ck = f"S{c['sender_layer']}/{c['target_layer']}"
                for fit in c["fits"]:
                    for name, g in fit.items():
                        if name == "keyword_inner_best":
                            inner_best[f"{ck}/{g}"] += 1
                            continue
                        if not isinstance(g, dict) or "alpha" not in g:
                            continue
                        grid = [float(a)
                                for a in g["inner_criterion_by_alpha"]]
                        edge = ("lower" if g["alpha"] == min(grid) else
                                "upper" if g["alpha"] == max(grid) else
                                "interior")
                        if g.get("edge_saturated"):
                            edge += "/flat_within_0.01"
                        sel[f"{rn}/{name}"][edge] += 1

    import re
    bag_tokens = src_tokens = same_text = 0
    clean_ctrl = [r for r in by_regime["lexical_clean"] if "site" not in r]
    for r in clean_ctrl:
        bag = r["keyword_words"]["bag"].split()
        src = re.sub(r"[^a-z0-9' -]", "", r["source"].lower()).split()
        bag_tokens += len(bag)
        src_tokens += len(src)
        same_text += bag == src
    train_sizes = []
    for ps in summary["per_seed"]:
        for fold in ps["regimes"]["lexical_clean"]["folds"]:
            train_sizes.append(sum(fold["train_count_by_type"].values()))

    out = {
        "bag_versus_description": {
            "rows": len(clean_ctrl), "bag_word_tokens": bag_tokens,
            "description_word_tokens": src_tokens,
            "bags_equal_to_lowercased_unpunctuated_description": same_text},
        "lexical_clean_fitted_concepts_per_fold": [min(train_sizes),
                                                   max(train_sizes)],
        "sources": {"summary_sha256": sha(summary_path),
                    "rows_sha256": sha(rows_path)},
        "code_sha256_concept_bridge": summary["code_sha256"][
            "concept_bridge.py"],
        "config": {k: summary["config"][k] for k in (
            "task", "seeds", "sender_layers", "target_layers",
            "game_alphas", "keyword_alphas", "keyword_words",
            "lexical_folds", "lexical_paraphrase", "regimes", "sites",
            "sender_rev", "receiver_rev")},
        "forwards": {
            "planned": summary["planned_batched_forwards"]["total"],
            "done": summary["batched_forwards"]},
        "rows": {"scored": len(rows), "markers": markers,
                 "by_regime": {k: len(v) for k, v in by_regime.items()}},
        "recount": {"summary_entries_checked": checked,
                    "mismatches": mismatch},
        "items": len(summary["items"]),
        "lexical_concepts": len({r["concept"]
                                 for r in by_regime["lexical_clean"]}),
        "lexical_groups_by_seed": [len(p["lexical_group_indices"])
                                   for p in summary["per_seed"]],
        "seen_positive_control_passed": [
            p["seen_positive_control_passed"] for p in summary["per_seed"]],
        "paraphrase_content_overlap_histogram": dict(sorted(
            collections.Counter(
                str(r["content_overlap"])
                for r in by_regime["lexical_paraphrase"]
                if "site" not in r).items())),
        "same_final_word_rows": dict(collections.Counter(
            str(r["same_final_word"]) for r in by_regime["lexical_clean"]
            if "site" not in r)),
        "tables": tables,
        "correct_and_n_by_seed": {k: [v[s] for s in sorted(v)]
                                  for k, v in sorted(per_seed_counts.items())},
        "paired_over_concepts": paired,
        "paraphrase_minus_clean_intact_accuracy": pmc,
        "extra": extra,
        "penalty_selection": {k: dict(v) for k, v in sorted(sel.items())},
        "keyword_inner_best_word_by_fold": dict(sorted(inner_best.items())),
        "bootstrap": {"draws": N_BOOT, "seed": 20261223,
                      "note": "concept means weighted equally"},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("recount", checked, "mismatch", mismatch, "rows", len(rows))


if __name__ == "__main__":
    main()
