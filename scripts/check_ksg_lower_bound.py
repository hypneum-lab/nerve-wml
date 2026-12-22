"""Check the "VQ amplifies ~10x" reading of ADR-0001 on the saved codes.

The emitted codes are deterministic functions of the saved embeddings
(scripts/save_codes_for_checks.py), so by the data-processing inequality
I(c_MLP; c_LIF) <= I(X; Y), with X and Y the pre-argmax MLP and LIF
embeddings. A pre-argmax estimate BELOW the code MI is therefore an
estimator failure, not evidence that the argmax created information.

Reported per seed, all in nats:
  - I(c_MLP; c_LIF), Panzeri-Treves debiased;
  - KSG on raw embeddings (the ADR-0001 value) and on per-dimension
    standardised embeddings, each with a row-permutation null.
    Standardising is invertible, so it leaves the true MI unchanged;
  - what the codes share: I(code; input cluster), I(codes | cluster);
  - held-out task accuracy from the cluster alone and from each code,
    the floor against which round-trip accuracies should be read;
  - for each seed of transmission_full_protocol.json, the exact accuracy
    reachable from the cluster alone, and whether each path exceeds it.

Known-answer control: K well-separated Gaussian clusters with noise
independent between X and Y, so that I(X; Y) = log K, at equal scales
and with Y multiplied by 10; plus an independent pair (I = 0).

X and Y are noiseless functions of one input, so the finite KSG values
are NOT estimates of a well-defined "true" pre-argmax MI. Only the
inequality is used. CPU only, no training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import digamma
from scipy.stats import binomtest

from nerve_wml.methodology.mi_estimators import (
    entropy_discrete,
    mi_kraskov_ksg_continuous,
    mi_panzeri_treves_discrete,
)
from track_w.tasks.hard_flow_proxy import HardFlowProxyTask

N_CLUSTERS = 6  # HardFlowProxyTask(n_classes=12): label = xor * 6 + cluster


def mi_nats(a: np.ndarray, b: np.ndarray) -> float:
    """Panzeri-Treves debiased MI in nats."""
    return float(mi_panzeri_treves_discrete(a, b) * entropy_discrete(a))


def zscore(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(0)) / (a.std(0) + 1e-12)


def conditional_mi_nats(a, b, cluster) -> float:
    """I(a; b | cluster), averaged over clusters by their frequency."""
    return float(sum(
        (cluster == c).mean() * mi_nats(a[cluster == c], b[cluster == c])
        for c in range(N_CLUSTERS)))


def lookup_accuracy(symbols, labels) -> float:
    """Majority label per symbol, fitted on one half, scored on the other."""
    half = len(labels) // 2
    table = {
        s: np.bincount(labels[:half][symbols[:half] == s]).argmax()
        for s in np.unique(symbols[:half])
    }
    pred = np.array([table.get(s, -1) for s in symbols[half:]])
    return float((pred == labels[half:]).mean())


def exact_cluster_floor(seed: int) -> float:
    """Best accuracy when only the input cluster is known.

    The label adds one XOR bit: whether isotropic noise falls on the same
    side of two hyperplanes, which has probability 1 - angle / pi whatever
    the cluster.
    """
    task = HardFlowProxyTask(dim=16, n_classes=12, seed=seed)
    w1, w2 = task._w1.double().numpy(), task._w2.double().numpy()
    cos = w1 @ w2 / (np.linalg.norm(w1) * np.linalg.norm(w2))
    angle = float(np.arccos(np.clip(cos, -1, 1)))
    return max(angle, np.pi - angle) / np.pi


def transmission_vs_floor(path: Path) -> dict:
    """Compare round-trip accuracies with the exact floor, seed by seed.

    One-sided exact binomial tests, Bonferroni over seeds x 2 paths.
    """
    d = json.loads(path.read_text())
    n = d["config"]["batch"]
    level = 0.05 / (2 * len(d["rows"]))
    rows = []
    for r in d["rows"]:
        floor = exact_cluster_floor(r["seed"])
        row = {"seed": r["seed"], "floor": floor,
               "acc_direct": r["a"]["acc_direct"]}
        for key in ("a", "c"):
            acc = r[key]["acc_roundtrip"]
            row[f"acc_{key}"] = acc
            row[f"p_above_floor_{key}"] = float(binomtest(
                round(acc * n), n, floor, alternative="greater").pvalue)
        rows.append(row)
    out = {
        "n_eval": n, "bonferroni_level": level,
        "floor_mean": float(np.mean([r["floor"] for r in rows])),
        "acc_direct_mean": float(np.mean([r["acc_direct"] for r in rows])),
    }
    for key in ("a", "c"):
        out[f"acc_{key}_mean"] = float(np.mean([r[f"acc_{key}"] for r in rows]))
        out[f"seeds_above_floor_{key}"] = [
            r["seed"] for r in rows if r[f"p_above_floor_{key}"] < level]
        out[f"n_seeds_below_floor_{key}"] = sum(
            r[f"acc_{key}"] < r["floor"] for r in rows)
        out[f"min_p_above_floor_{key}"] = min(
            r[f"p_above_floor_{key}"] for r in rows)
    out["rows"] = rows
    return out


def permute_within(b, cluster, rng):
    """Shuffle b inside each cluster, keeping I(b; cluster) unchanged."""
    out = b.copy()
    for c in range(N_CLUSTERS):
        idx = np.flatnonzero(cluster == c)
        out[idx] = b[rng.permutation(idx)]
    return out


def ksg_with_null(x, y, n_perm, rng, k=3):
    """KSG (algorithm 1) plus a null that permutes the rows of y.

    Distances are computed once and re-indexed. The observed value is
    checked against the repository estimator.
    """
    n = len(x)
    dx, dy = cdist(x, x, "chebyshev"), cdist(y, y, "chebyshev")
    np.fill_diagonal(dx, np.inf)
    np.fill_diagonal(dy, np.inf)

    def estimate(dyp):
        eps = np.partition(np.maximum(dx, dyp), k - 1, axis=1)[:, k - 1][:, None]
        counts = digamma((dx < eps).sum(1) + 1) + digamma((dyp < eps).sum(1) + 1)
        return float(max(digamma(k) + digamma(n) - counts.mean(), 0.0))

    obs = estimate(dy)
    if abs(obs - mi_kraskov_ksg_continuous(x, y, k=k)) > 1e-3:
        raise RuntimeError("KSG disagrees with the repository estimator")
    null = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        null.append(estimate(dy[np.ix_(p, p)]))
    return {
        "nats": obs,
        "null_max_nats": max(null),
        "p_value": (sum(v >= obs for v in null) + 1) / (n_perm + 1),
    }


def cluster_control(n_clusters, y_scale, n, rng, dim=16):
    """I(X; Y) = log K when clusters separate and noise is independent."""
    ids = rng.integers(n_clusters, size=n)
    centres = 20.0 * rng.normal(size=(2, n_clusters, dim))
    x = centres[0][ids] + rng.normal(size=(n, dim))
    y = y_scale * (centres[1][ids] + rng.normal(size=(n, dim)))
    return {
        "n_clusters": n_clusters,
        "y_scale": y_scale,
        "true_mi_nats": float(np.log(n_clusters)),
        "ksg_raw_nats": mi_kraskov_ksg_continuous(x, y, k=3),
        "ksg_standardised_nats": mi_kraskov_ksg_continuous(
            zscore(x), zscore(y), k=3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--codes", type=Path,
                    default=Path("tests/golden/codes_mlp_lif.npz"))
    ap.add_argument("--transmission", type=Path, default=Path(
        "papers/paper1/figures/transmission_full_protocol.json"))
    ap.add_argument("--n-perm", type=int, default=99)
    ap.add_argument("--n-kraskov", type=int, default=2000)
    ap.add_argument("--out", type=Path,
                    default=Path("papers/paper1/figures/mi_ksg_lower_bound.json"))
    args = ap.parse_args()
    if args.n_perm < 1:
        ap.error("--n-perm must be at least 1")
    d = np.load(args.codes)
    n = min(args.n_kraskov, d["mlp_codes"].shape[1])

    per_seed = []
    for i, seed in enumerate(d["seeds"].tolist()):
        x = d["mlp_embeddings"][i].astype(np.float64)
        y = d["lif_embeddings"][i].astype(np.float64)
        a, b = d["mlp_codes"][i], d["lif_codes"][i]
        rng = np.random.default_rng(seed)

        # Same task, same seed: regenerates the evaluation inputs. The LIF
        # embedding is affine in the input, which verifies the match.
        inputs, labels = HardFlowProxyTask(
            dim=16, n_classes=12, seed=seed).sample(batch=len(a))
        design = np.c_[inputs.numpy().astype(np.float64), np.ones(len(a))]
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = float(np.abs(design @ coef - y).max())
        if residual > 1e-3:
            raise RuntimeError(f"regenerated inputs do not match: {residual}")
        cluster = labels.numpy() % N_CLUSTERS

        row = {
            "seed": seed,
            "code_mi_nats": mi_nats(a, b),
            "h_a_nats": entropy_discrete(a),
            "std_mlp_embedding": float(x.std()),
            "std_lif_embedding": float(y.std()),
            "ksg_raw": ksg_with_null(x[:n], y[:n], args.n_perm, rng),
            "ksg_standardised": ksg_with_null(
                zscore(x[:n]), zscore(y[:n]), args.n_perm, rng),
            "mi_mlp_code_cluster_nats": mi_nats(a, cluster),
            "mi_lif_code_cluster_nats": mi_nats(b, cluster),
            "code_mi_given_cluster_nats": conditional_mi_nats(a, b, cluster),
            "code_mi_given_cluster_null_max_nats": max(
                conditional_mi_nats(a, permute_within(b, cluster, rng), cluster)
                for _ in range(args.n_perm)),
            "accuracy_cluster_only": lookup_accuracy(cluster, labels.numpy()),
            "accuracy_mlp_code": lookup_accuracy(a, labels.numpy()),
            "accuracy_lif_code": lookup_accuracy(b, labels.numpy()),
            "input_match_max_residual": residual,
        }
        per_seed.append(row)
        print(json.dumps(row))

    rng = np.random.default_rng(0)
    controls = [cluster_control(k, s, n, rng)
                for k, s in ((1, 1.0), (6, 1.0), (6, 10.0))]
    for c in controls:
        print(json.dumps(c))

    transmission = transmission_vs_floor(args.transmission)
    print(json.dumps({k: v for k, v in transmission.items() if k != "rows"}))

    summary = {
        "raw_ksg_below_code_mi_all_seeds": all(
            r["ksg_raw"]["nats"] < r["code_mi_nats"] for r in per_seed),
        "standardised_ksg_above_code_mi_all_seeds": all(
            r["ksg_standardised"]["nats"] >= r["code_mi_nats"] for r in per_seed),
        "cluster_controls_within_0.05_nats": all(
            abs(c[key] - c["true_mi_nats"]) < 0.05
            for c in controls
            for key in ("ksg_raw_nats", "ksg_standardised_nats")),
        "n_perm": args.n_perm,
        "n_kraskov": n,
    }
    print(json.dumps(summary))
    args.out.write_text(json.dumps(
        {"per_seed": per_seed, "cluster_controls": controls,
         "transmission_vs_cluster_floor": transmission,
         "summary": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
