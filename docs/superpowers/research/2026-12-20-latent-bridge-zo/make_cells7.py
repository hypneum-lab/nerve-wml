# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Per-row additions for the described-concept run (held-out concepts).

Usage: make_cells7.py <concept_bridge described rows jsonl.gz> <out json>
Bridge minus keyword_last paired by concept, zero-overlap rows, rate of
predicting A. Bootstrap over concepts within seed, 4,000 draws, seed 1.
"""
import collections, gzip, hashlib, json, random, sys
f, out = sys.argv[1:3]
ctl, cells = {}, collections.defaultdict(dict)
with gzip.open(f, "rt") as g:
    for l in g:
        r = json.loads(l)
        if "seed" not in r or r.get("regime") != "held_out_concepts":
            continue
        k = (r["seed"], r["concept"], r["variant"], r["frame"])
        (cells[(r["site"], r["sender_layer"], r["target_layer"])] if "site" in r else ctl)[k] = r
assert len(ctl) == 3340 and all(len(v) == 3340 for v in cells.values())
R = lambda x: round(x, 4)
def boot(byc, B=4000):
    rnd = random.Random(1); m = [sum(v) / len(v) for v in byc.values()]; n = len(m)
    bs = sorted(sum(m[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {"delta": R(sum(m) / n), "ci95": [R(bs[int(.025 * B)]), R(bs[int(.975 * B) - 1])], "n_clusters": n}
res = {}
for cell, rows in sorted(cells.items(), key=str):
    e = res["held_out_concepts|%s|S%s|T%s|rank_full" % cell] = {}
    for s in range(5):
        kl, dr = collections.defaultdict(list), collections.defaultdict(list)
        z = {"rows": 0, "concepts": set(), "intact": 0, "keyword_last": 0, "no_message": 0, "deranged_of_4x": 0}
        na = n = 0
        for k, r in rows.items():
            if k[0] != s: continue
            c, sc = ctl[k]["scores"], r["scores"]
            assert ctl[k]["candidates"] == r["candidates"] and ctl[k]["correct_label"] == r["correct_label"]
            i = sc["intact"]["correct"]; d = [sc["deranged/%d" % j]["correct"] for j in range(4)]
            kl[r["concept"]].append(i - c["keyword_last"]["correct"]); dr[r["concept"]].append(i - sum(d) / 4)
            na += sc["intact"]["predicted_label"] == "A"; n += 1
            if r["content_overlap"] == 0:
                z["rows"] += 1; z["concepts"].add(r["concept"]); z["intact"] += i
                z["keyword_last"] += c["keyword_last"]["correct"]; z["no_message"] += c["no_message"]["correct"]; z["deranged_of_4x"] += sum(d)
        z["concepts"] = len(z["concepts"])
        e[str(s)] = {"intact_minus_keyword_last": boot(kl), "intact_minus_deranged": boot(dr),
                     "intact_predicted_A": [na, n], "zero_overlap": z}
pa = {name: {str(s): [sum(c["scores"][name]["predicted_label"] == "A" for k, c in ctl.items() if k[0] == s), 668] for s in range(5)}
      for name in ("no_message", "keyword_last", "description_text")}
json.dump({"source": {"file": f.rsplit("/", 1)[-1], "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()},
           "note": "Accuracy differences paired by concept, same rows and candidates. deranged_of_4x counts correct answers over the four derangements (total 4 x rows).",
           "control_predicted_A": pa, "cells": res}, open(out, "w"), indent=1, sort_keys=True)
