"""Re-evaluate Test (12) on inputs that were never used for training.

scripts/transmission_full_protocol.py restarts the task generator with
the training seed, so its 512 evaluation rows overlap the stream the
substrates were trained on. This script repeats the same training with the
same seeds and evaluates on fresh rows: same centroids and hyperplanes,
independent generator.

Paths:
  a      continuous logits (idealised)
  c      full discrete protocol, Gumbel-sampled transducer (as published)
  c_det  same trained transducer, argmax instead of sampling at evaluation

Each is compared with the accuracy ceiling of a cluster-only code. One-sided
exact binomial tests, Bonferroni over seeds x 4 columns. CPU only.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

import scripts.transmission_full_protocol as tfp
from scripts.check_ksg_lower_bound import exact_cluster_floor
from scripts.measure_info_transmission import _train_pair
from track_p.transducer import Transducer
from track_w.tasks.hard_flow_proxy import HardFlowProxyTask

TRAIN_STEPS, TRANSDUCER_STEPS, PUBLISHED_BATCH = 800, 400, 512


class FreshEvalTask(HardFlowProxyTask):
    """Training batches unchanged; larger batches come from a new stream."""

    def __init__(self, *args, seed=None, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self._fresh = torch.Generator().manual_seed(1_000_000 + seed)

    def sample(self, batch: int = 64):
        if batch == 64:
            return super().sample(batch)
        train_stream, self._gen = self._gen, self._fresh
        try:
            return super().sample(batch)
        finally:
            self._gen = train_stream


def overlap_with_training(seed: int) -> int:
    """Published evaluation rows that also occur in substrate training."""
    task = HardFlowProxyTask(dim=16, n_classes=12, seed=seed)
    seen = {row.tobytes() for _ in range(TRAIN_STEPS)
            for row in task.sample(batch=64)[0].numpy()}
    task = HardFlowProxyTask(dim=16, n_classes=12, seed=seed)
    for _ in range(TRANSDUCER_STEPS):
        task.sample(batch=64)
    x, _ = task.sample(batch=PUBLISHED_BATCH)
    return sum(row.tobytes() in seen for row in x.numpy())


def run_seed(job: tuple[int, int]) -> dict:
    seed, n_eval = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mlp, lif, encoder = _train_pair(seed, steps=TRAIN_STEPS)

    def paths(batch):
        a = tfp.path_a_idealised(mlp, lif, encoder, seed,
                                 steps_transducer=TRANSDUCER_STEPS, batch=batch)
        c = tfp.path_bc_real_protocol(mlp, lif, seed, train_transducer=True,
                                      steps_transducer=TRANSDUCER_STEPS,
                                      batch=batch)
        return a, c

    row = {"seed": seed, "ceiling": exact_cluster_floor(seed),
           "published_rows_seen_in_training": overlap_with_training(seed)}
    a, c = paths(PUBLISHED_BATCH)
    row["rerun_published_eval"] = {
        "direct": a["acc_direct"], "a": a["acc_roundtrip"], "c": c["acc_roundtrip"]}

    tfp.HardFlowProxyTask = FreshEvalTask
    a, c = paths(n_eval)
    sampled_forward = Transducer.forward

    def argmax_when_hard(self, src_code, *, hard=True, tau=1.0):
        if hard:
            return self.logits[src_code].argmax(-1)
        return sampled_forward(self, src_code, hard=False, tau=tau)

    Transducer.forward = argmax_when_hard
    try:
        _, c_det = paths(n_eval)
    finally:
        Transducer.forward = sampled_forward
        tfp.HardFlowProxyTask = HardFlowProxyTask
    row["fresh_eval"] = {"direct": a["acc_direct"], "a": a["acc_roundtrip"],
                         "c": c["acc_roundtrip"], "c_det": c_det["acc_roundtrip"]}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--published", type=Path, default=Path(
        "papers/paper1/figures/transmission_full_protocol.json"))
    ap.add_argument("--out", type=Path, default=Path(
        "papers/paper1/figures/transmission_independent_eval.json"))
    args = ap.parse_args()
    if args.n_eval < 1 or args.n_eval == 64:
        ap.error("--n-eval must be positive and differ from the training batch, 64")

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_seed, [(s, args.n_eval) for s in range(args.seeds)]))

    published = {r["seed"]: r for r in json.loads(args.published.read_text())["rows"]}
    keys = ("direct", "a", "c", "c_det")
    level = 0.05 / (len(keys) * len(rows))
    for r in rows:
        r["p_above_ceiling"] = {k: float(binomtest(
            round(r["fresh_eval"][k] * args.n_eval), args.n_eval, r["ceiling"],
            alternative="greater").pvalue) for k in keys}
    summary = {
        "n_eval": args.n_eval, "bonferroni_level": level,
        "ceiling_mean": float(np.mean([r["ceiling"] for r in rows])),
        "published_rows_seen_in_training": [
            min(r["published_rows_seen_in_training"] for r in rows),
            max(r["published_rows_seen_in_training"] for r in rows)],
        "max_abs_diff_with_published_json": max(
            abs(r["rerun_published_eval"][k] - published[r["seed"]][k]["acc_roundtrip"])
            for r in rows for k in ("a", "c")),
        "fresh_mean": {k: float(np.mean([r["fresh_eval"][k] for r in rows]))
                       for k in keys},
        "seeds_above_ceiling": {k: [r["seed"] for r in rows
                                    if r["p_above_ceiling"][k] < level] for k in keys},
        "n_seeds_below_ceiling": {k: sum(r["fresh_eval"][k] < r["ceiling"]
                                         for r in rows) for k in keys},
    }
    print(json.dumps(summary, indent=1))
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
