"""Training-free relative-anchor transfer between frozen causal decoders."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from . import stage0
from .anchor_texts import ANCHOR_TEXTS
from .episodes import (
    LABELS,
    NAMES,
    TEMPLATES,
    Episode,
    ProbeExample,
    derange_targets,
    generate_episodes,
    probe_split,
    stage_rng,
)
from .graft import (
    MODES,
    Forward,
    capture_states,
    check_capture_consistency,
    graft_forward,
    wilson_interval,
)
from .hf_backend import HFBackend

POOL_K = 256
LEAK_TEXTS = tuple(template.format(name=name) for template in TEMPLATES for name in NAMES)
SELECTION_SEEDS = (0, 1)
CONFIRMATION_SEEDS = (2, 3, 4)
CONDITIONS = (
    "intact", "deranged", "receiver_anchors_permuted", "random", "constant", "no_message",
)
RECONSTRUCTION_RTOL = 1e-2


@dataclass(frozen=True)
class Weighting:
    name: str
    tau: float
    top_m: int | None = None


WEIGHTINGS = (
    Weighting("softmax_0.02", 0.02),
    Weighting("softmax_0.05", 0.05),
    Weighting("softmax_0.1", 0.1),
    Weighting("top4", 0.05, 4),
    Weighting("top16", 0.05, 16),
)
TOP1 = Weighting("top1", 0.05, 1)


@dataclass(frozen=True)
class Config:
    receiver: str
    sender: str
    receiver_rev: str
    sender_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_episodes: int = 300
    sender_layers: tuple[int, ...] = (8, 16, 23)
    receiver_layers: tuple[int, ...] = (4, 9, 14, 27)
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False

    def stage0_config(self) -> stage0.Config:
        return stage0.Config(
            self.receiver, self.sender, self.receiver_rev, self.sender_rev, self.out,
            n_episodes=self.n_episodes, seeds=self.seeds, batch_size=self.batch_size,
            device=self.device, stages=("b",), smoke=self.smoke,
        )

    def validate(self) -> None:
        self.stage0_config().validate()
        if not set(SELECTION_SEEDS + CONFIRMATION_SEEDS) <= set(self.seeds):
            raise ValueError(
                "Seeds must include selection seeds 0, 1 and confirmation seeds 2, 3, 4"
            )
        for layers in (self.sender_layers, self.receiver_layers):
            if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
                raise ValueError("Expected distinct nonnegative layer indices")


@dataclass(frozen=True)
class CenteredAnchors:
    mean: Tensor
    centered: Tensor

    @classmethod
    def from_states(cls, states: Tensor) -> CenteredAnchors:
        # Double precision preserves tiny positive softmax weights and avoids
        # spurious cosine ties near 1. Capture and injection retain model dtype.
        states = states.double()
        mean = states.mean(dim=0)
        return cls(mean, states - mean)

    def similarities(self, states: Tensor) -> Tensor:
        return (
            normalize(states.to(self.mean) - self.mean, dim=-1)
            @ normalize(self.centered, dim=-1).T
        )

    def reconstruct(self, weights: Tensor, permutation: Sequence[int] | None = None) -> Tensor:
        anchors = self.centered if permutation is None else self.centered[list(permutation)]
        return self.mean + weights.to(anchors) @ anchors


def anchor_weights(scores: Tensor, tau: float, top_m: int | None = None) -> Tensor:
    """Softmax over all anchors, or over exactly the m highest cosines."""
    if scores.ndim != 2 or scores.shape[1] == 0 or not torch.isfinite(scores).all():
        raise ValueError("Expected finite similarity scores [rows, anchors]")
    if tau <= 0 or (top_m is not None and not 1 <= top_m <= scores.shape[1]):
        raise ValueError("Invalid temperature or top-m")
    scaled = scores.double() / tau
    if top_m is None:
        return scaled.softmax(dim=-1)
    values, indices = scaled.topk(top_m, dim=-1)
    return torch.zeros_like(scaled).scatter_(1, indices, values.softmax(dim=-1))


def template_identity_retrieval(states: Tensor, model: str, layer: int) -> dict[str, Any]:
    """For each template, retrieve identities using only the other templates."""
    if len(states) != len(LEAK_TEXTS):
        raise ValueError("Expected the complete template-major leak anchor grid")
    identities = torch.arange(len(NAMES), device=states.device).repeat(len(TEMPLATES))
    templates = torch.arange(len(TEMPLATES), device=states.device).repeat_interleave(len(NAMES))
    correct = 0
    for template in range(len(TEMPLATES)):
        held_out = templates == template
        anchors = CenteredAnchors.from_states(states[~held_out])
        nearest = anchors.similarities(states[held_out]).argmax(dim=-1)
        correct += int((identities[~held_out][nearest] == identities[held_out]).sum())
    return {
        "model": model, "layer": layer, "correct": correct, "total": len(states),
        "accuracy": correct / len(states), "chance": 1 / len(NAMES),
    }


def check_reconstruction(source: Tensor, reconstructed: Tensor, layer: int) -> dict[str, Any]:
    """Gate the same-model leak lookup on the actual vectors to be grafted."""
    if source.shape != reconstructed.shape:
        raise RuntimeError(f"Same-model reconstruction shape mismatch at layer {layer}")
    source = source.double()
    errors = (reconstructed - source).abs().amax(dim=-1)
    norms = source.norm(dim=-1)
    relative = errors / norms
    if not torch.isfinite(relative).all() or float(relative.max()) >= RECONSTRUCTION_RTOL:
        raise RuntimeError(
            f"Same-model reconstruction failed at layer {layer}: "
            f"max relative error {float(relative.max())} (limit {RECONSTRUCTION_RTOL}), "
            f"max absolute error {float(errors.max())}"
        )
    return {
        "layer": layer, "total": len(source), "max_abs_error": float(errors.max()),
        "max_relative_error": float(relative.max()), "relative_tolerance": RECONSTRUCTION_RTOL,
    }


def centroid_probe(
    weights: Tensor, train: Sequence[ProbeExample], test: Sequence[ProbeExample],
) -> dict[str, int]:
    """Train one Euclidean centroid per identity using only training templates."""
    centroids = torch.stack([
        weights[[row.template * len(NAMES) + row.target for row in train if row.target == name]]
        .mean(dim=0)
        for name in range(len(NAMES))
    ])
    test_weights = weights[[row.template * len(NAMES) + row.target for row in test]]
    targets = torch.tensor([row.target for row in test], device=weights.device)
    predictions = torch.cdist(test_weights, centroids).argmin(dim=-1)
    return {"correct": int((predictions == targets).sum()), "total": len(test)}


def weight_diagnostics(
    scores: Tensor, weights: Tensor, receiver_anchors: CenteredAnchors,
    probe: dict[str, int],
) -> dict[str, Any]:
    median_norm = float(receiver_anchors.centered.norm(dim=-1).quantile(0.5))
    mean_deviation = float((weights @ receiver_anchors.centered).norm(dim=-1).mean())
    ratio = mean_deviation / median_norm if median_norm else None
    return {
        "mean_effective_anchors": float(weights.square().sum(dim=-1).reciprocal().mean()),
        "median_centered_anchor_norm": median_norm,
        "mean_weighted_deviation_norm": mean_deviation,
        "mean_deviation_to_median_anchor_norm": ratio,
        "mean_cosine_std_across_episodes": float(scores.std(dim=0, correction=0).mean()),
        "identity_centroid_probe": probe,
    }


@dataclass(frozen=True)
class Configuration:
    variant: str
    sender_layer: int
    receiver_layer: int
    mode: str
    weighting: str


@dataclass(frozen=True)
class QuestionBatch:
    rows: Sequence[Episode]
    indices: slice
    run: Forward
    references: dict[int, Tensor]


def count_summary(counts: stage0.PredictionCounts, total: int) -> dict[str, Any]:
    return {
        "correct": counts.correct,
        "total": counts.total,
        "accuracy": counts.correct / total,
        "wilson_95": wilson_interval(counts.correct, counts.total),
        **counts.diagnostics("b", total),
    }


def prepare_questions(
    receiver: stage0.Backend, episodes: list[Episode], config: Config,
) -> tuple[list[QuestionBatch], dict[str, Any]]:
    """Measure the unhooked baseline and separately capture graft references."""
    question_batches = []
    baseline = stage0.PredictionCounts()
    start = 0
    for rows in stage0.batches(episodes, config.batch_size):
        run = receiver.prepare([episode.question for episode in rows]).run
        baseline.add(run(), rows)
        _, references = capture_states(receiver.blocks, run, config.receiver_layers)
        end = start + len(rows)
        question_batches.append(QuestionBatch(rows, slice(start, end), run, references))
        start = end
    return question_batches, {
        **count_summary(baseline, len(episodes)),
        "mean_injected_norm": None, "mean_injected_deviation_norm": None,
    }


def extract_checked_sender(
    backend: stage0.Backend, prompts: Sequence[str], config: Config,
) -> tuple[dict[int, Tensor], dict[str, Any]]:
    first = prompts[:config.batch_size]
    prepared = backend.prepare(first)
    # The last block can be post-normalized in the model's hidden-state API.
    # Include block zero so a last-layer-only grid still checks a nonlast block.
    layers = sorted(set(config.sender_layers) | {0})
    _, captured = capture_states(backend.blocks, prepared.run, layers)
    errors = check_capture_consistency(backend.blocks, prepared.hidden_states, captured)
    remaining = prompts[len(first):]
    states = {layer: captured[layer].cpu() for layer in config.sender_layers}
    if remaining:
        rest = stage0.extract_states(backend, remaining, config.sender_layers, config.batch_size)
        states = {layer: torch.cat((state, rest[layer])) for layer, state in states.items()}
    return states, {"rows": len(first), "max_abs_errors": errors}


def evaluate_vectors(
    receiver: stage0.Backend, question_batches: list[QuestionBatch], layer: int,
    vectors: dict[str, Tensor], deranged_targets: list[str], anchor_mean: Tensor,
) -> dict[str, dict[str, Any]]:
    """Evaluate every supplied intervention in both graft modes."""
    counts = {(mode, condition): stage0.PredictionCounts()
              for mode in MODES for condition in vectors}
    for batch in question_batches:
        for condition, source in vectors.items():
            vector = source[batch.indices].to(batch.references[layer])
            foreign_targets = deranged_targets[batch.indices] if condition == "deranged" else None
            for mode in MODES:
                result = graft_forward(receiver.blocks, batch.run, layer, vector, mode)
                counts[mode, condition].add(result, batch.rows, foreign_targets)
    norms = {
        condition: {
            "mean_injected_norm": float(vector.double().norm(dim=-1).mean()),
            "mean_injected_deviation_norm": float((vector - anchor_mean).norm(dim=-1).mean()),
        }
        for condition, vector in vectors.items()
    }
    return {
        mode: {
            condition: {
                **count_summary(counts[mode, condition], len(deranged_targets)), **norms[condition],
            }
            for condition in vectors
        }
        for mode in MODES
    }


def reconstructed_vectors(
    weights: Tensor, receiver_anchors: CenteredAnchors,
    derangement: Sequence[int], anchor_permutation: Sequence[int], rng: np.random.Generator,
) -> dict[str, Tensor]:
    intact = receiver_anchors.reconstruct(weights)
    deviations = weights.to(receiver_anchors.centered) @ receiver_anchors.centered
    noise = torch.from_numpy(rng.standard_normal(tuple(intact.shape))).to(intact)
    random = (
        receiver_anchors.mean + deviations.norm(dim=-1, keepdim=True) * normalize(noise, dim=-1)
    )
    return {
        "intact": intact,
        "deranged": intact[list(derangement)],
        "receiver_anchors_permuted": receiver_anchors.reconstruct(weights, anchor_permutation),
        "random": random,
    }


@torch.no_grad()
def measure_seed(
    config: Config, receiver: stage0.Backend, sender: stage0.Backend, seed: int,
) -> tuple[dict[str, Any], dict[Configuration, dict[str, Any]]]:
    rng = stage_rng(seed, "b")
    episodes = generate_episodes(config.n_episodes, rng)
    checks = stage0.receiver_checks(receiver, episodes, config.stage0_config(), seed)
    # Keep these two RNG operations in stage0's order; anchor draws come later.
    derangement = derange_targets(episodes, rng).tolist()
    deranged_targets = [episodes[i].target for i in derangement]
    pool_indices = rng.choice(len(ANCHOR_TEXTS), POOL_K, replace=False).tolist()
    anchor_texts = {
        "pool": [ANCHOR_TEXTS[i] for i in pool_indices],
        "leak": LEAK_TEXTS,
    }
    permutations = {variant: rng.permutation(len(texts)).tolist()
                    for variant, texts in anchor_texts.items()}

    prompts = [episode.source for episode in episodes]
    sender_sources, sender_checks = extract_checked_sender(sender, prompts, config)
    receiver_sources = stage0.extract_states(
        receiver, prompts, config.receiver_layers, config.batch_size,
    )
    receiver_leak = stage0.extract_states(
        receiver, LEAK_TEXTS, config.receiver_layers, config.batch_size,
    )
    sender_leak = stage0.extract_states(
        sender, LEAK_TEXTS, config.sender_layers, config.batch_size,
    )
    retrieval = [
        template_identity_retrieval(states, model, layer)
        for model, captures in (("receiver", receiver_leak), ("sender", sender_leak))
        for layer, states in captures.items()
    ]
    train, test = probe_split(stage_rng(seed, "c"))
    question_batches, no_message = prepare_questions(receiver, episodes, config)
    measurements: dict[Configuration, dict[str, Any]] = {}
    diagnostics = []
    reconstruction_checks = []

    def measure_relative(
        anchor_variant: str, cell_variant: str, k: int, j: int, weighting: Weighting,
        scores: Tensor, weights: Tensor, probe: dict[str, int],
        receiver_basis: CenteredAnchors, constant: dict[str, dict[str, Any]],
    ) -> None:
        vectors = reconstructed_vectors(
            weights, receiver_basis, derangement, permutations[anchor_variant], rng,
        )
        if cell_variant == "same_model":
            reconstruction_checks.append(
                check_reconstruction(receiver_sources[j], vectors["intact"], j)
            )
        diagnostics.append({
            "variant": cell_variant, "anchor_variant": anchor_variant,
            "sender_layer": k, "receiver_layer": j, "weighting": weighting.name,
            **weight_diagnostics(scores, weights, receiver_basis, probe),
        })
        evaluations = evaluate_vectors(
            receiver, question_batches, j, vectors, deranged_targets, receiver_basis.mean,
        )
        for mode in MODES:
            key = Configuration(cell_variant, k, j, mode, weighting.name)
            measurements[key] = {
                **evaluations[mode], **constant[mode], "no_message": no_message,
            }
    # Check the leak lookup before running the larger pool grid.
    for variant in ("leak", "pool"):
        texts = anchor_texts[variant]
        receiver_states = receiver_leak if variant == "leak" else stage0.extract_states(
            receiver, texts, config.receiver_layers, config.batch_size,
        )
        sender_states = sender_leak if variant == "leak" else stage0.extract_states(
            sender, texts, config.sender_layers, config.batch_size,
        )
        receiver_anchors = {j: CenteredAnchors.from_states(states)
                            for j, states in receiver_states.items()}
        sender_anchors = {k: CenteredAnchors.from_states(states)
                          for k, states in sender_states.items()}

        # The constant condition depends on the receiver layer and anchor set only.
        constants = {
            j: evaluate_vectors(
                receiver, question_batches, j,
                {"constant": basis.mean.expand(len(episodes), -1)}, deranged_targets, basis.mean,
            )
            for j, basis in receiver_anchors.items()
        }
        # Same-model codes distinguish inadequate anchor coverage from failed
        # correspondence between the two models' anchor-relative codes.
        same_variant = "same_model" if variant == "leak" else "same_model_pool"
        same_weightings = (TOP1,) if variant == "leak" else WEIGHTINGS
        for j, basis in receiver_anchors.items():
            source = receiver_sources[j]
            scores = basis.similarities(source)
            probe_scores = basis.similarities(receiver_leak[j])
            for weighting in same_weightings:
                weights = anchor_weights(scores, weighting.tau, weighting.top_m)
                probe_weights = anchor_weights(probe_scores, weighting.tau, weighting.top_m)
                measure_relative(
                    variant, same_variant, j, j, weighting, scores, weights,
                    centroid_probe(probe_weights, train, test), basis, constants[j],
                )
            if variant == "leak":
                direct = evaluate_vectors(
                    receiver, question_batches, j,
                    {"intact": source, "deranged": source[derangement]},
                    deranged_targets, basis.mean,
                )
                for mode in MODES:
                    measurements[Configuration("self_graft", j, j, mode, "direct")] = {
                        **direct[mode], "no_message": no_message,
                    }

        for k, basis in sender_anchors.items():
            scores = basis.similarities(sender_sources[k])
            probe_scores = basis.similarities(sender_leak[k])
            for weighting in WEIGHTINGS:
                weights = anchor_weights(scores, weighting.tau, weighting.top_m)
                probe_weights = anchor_weights(probe_scores, weighting.tau, weighting.top_m)
                probe = centroid_probe(probe_weights, train, test)
                for j in config.receiver_layers:
                    measure_relative(
                        variant, variant, k, j, weighting, scores, weights, probe,
                        receiver_anchors[j], constants[j],
                    )

    return {
        "seed": seed,
        "pool_indices": pool_indices,
        "anchor_permutations": permutations,
        "episode_derangement": derangement,
        "receiver_checks": checks,
        "sender_capture_consistency": sender_checks,
        "leave_one_template_out_retrieval": retrieval,
        "same_model_reconstruction_checks": reconstruction_checks,
        "weight_probe_split": {
            "train_templates": sorted({row.template for row in train}),
            "test_templates": sorted({row.template for row in test}),
        },
        "weight_diagnostics": diagnostics,
    }, measurements


def control_gap(rows: Sequence[dict[str, Any]]) -> float:
    def accuracy(condition: str) -> float:
        counts = [row["conditions"][condition] for row in rows]
        return sum(count["correct"] for count in counts) / sum(count["total"] for count in counts)

    return accuracy("intact") - max(
        accuracy("deranged"), accuracy("receiver_anchors_permuted"), accuracy("random"),
    )


def selection_tables(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Select separately for pool and leak using only seeds 0 and 1."""
    selection_table = []
    confirmation_table = []
    matched_leak_confirmation = []
    selected = {}
    for variant in ("pool", "leak"):
        candidates = []
        for cell in cells:
            if cell["configuration"]["variant"] != variant:
                continue
            by_seed = {row["seed"]: row["conditions"] for row in cell["per_seed"]}
            if not all(seed in by_seed for seed in SELECTION_SEEDS):
                continue
            rows = [{"seed": seed, "conditions": by_seed[seed]} for seed in SELECTION_SEEDS]
            intact = sum(row["conditions"]["intact"]["correct"] for row in rows)
            deranged = sum(row["conditions"]["deranged"]["correct"] for row in rows)
            total = sum(row["conditions"]["intact"]["total"] for row in rows)
            entry = {
                "configuration": cell["configuration"], "per_seed": rows,
                "intact_correct": intact, "deranged_correct": deranged, "total": total,
                "intact_minus_deranged": (intact - deranged) / total,
            }
            selection_table.append(entry)
            candidates.append((entry, cell))
        if candidates:
            # Ties use the first configuration in the declared grid order.
            best, cell = max(candidates, key=lambda pair: pair[0]["intact_minus_deranged"])
            best["intact_minus_max_controls"] = control_gap(best["per_seed"])
            selected[variant] = best["configuration"]
            for row in cell["per_seed"]:
                if row["seed"] in CONFIRMATION_SEEDS:
                    confirmation_table.append({
                        "configuration": cell["configuration"], **row,
                        "intact_minus_max_controls": control_gap([row]),
                    })
    # Also compare the leak coverage control at the ordinary-pool winner's
    # hyperparameters. This matched comparison requires no further selection.
    if "pool" in selected:
        matched = {**selected["pool"], "variant": "leak"}
        for cell in cells:
            if cell["configuration"] == matched:
                matched_leak_confirmation = [
                    {
                        "configuration": matched, **row,
                        "intact_minus_max_controls": control_gap([row]),
                    }
                    for row in cell["per_seed"] if row["seed"] in CONFIRMATION_SEEDS
                ]
    return {
        "selection_seeds": SELECTION_SEEDS,
        "confirmation_seeds": CONFIRMATION_SEEDS,
        "selected_configurations": selected,
        "selection_table": selection_table,
        "confirmation_table": confirmation_table,
        "matched_leak_confirmation": matched_leak_confirmation,
    }


def check_output_available(out: str) -> None:
    path = Path(out)
    if path.exists():
        raise FileExistsError(f"Result already exists: {path}")
    for candidate in path.parent.iterdir():
        if candidate.name.startswith(path.name + ".seed-") and candidate.name.endswith(".partial"):
            raise FileExistsError(f"Partial result already exists: {candidate}")


def run_anchors(
    config: Config, receiver: stage0.Backend, sender: stage0.Backend,
) -> dict[str, Any]:
    config.validate()
    check_output_available(config.out)
    for layers, backend in ((config.sender_layers, sender), (config.receiver_layers, receiver)):
        if max(layers) >= len(backend.blocks):
            raise ValueError("Requested layer index is outside the model's decoder blocks")
    per_seed = []
    results: dict[Configuration, list[dict[str, Any]]] = {}

    def snapshot(complete: bool) -> dict[str, Any]:
        cells = [{"configuration": asdict(key), "per_seed": rows} for key, rows in results.items()]
        return {
            "schema_version": 2,
            "complete": complete,
            "config": asdict(config),
            "models": {
                "receiver": {"revision": config.receiver_rev, "n_layers": len(receiver.blocks),
                             **receiver.metadata()},
                "sender": {"revision": config.sender_rev, "n_layers": len(sender.blocks),
                           **sender.metadata()},
            },
            "identities": NAMES, "labels": LABELS, "templates": TEMPLATES,
            "layer_convention": "zero-based raw transformer block output at final token",
            "same_model_layer_convention": (
                "sender_layer holds a receiver layer for same_model, same_model_pool and self_graft"
            ),
            "pool_size": len(ANCHOR_TEXTS), "pool_k": POOL_K, "leak_texts": LEAK_TEXTS,
            "leak_semantics": "anchors identical to evaluation sources; lookup upper bound",
            "anchor_draw_semantics": (
                "Pool anchors are redrawn per seed, so selection on seeds 0-1 and confirmation "
                "on seeds 2-4 use different anchor draws; leak texts are fixed."
            ),
            "injected_norm_semantics": (
                "Norms describe vectors supplied to graft_forward before mode-specific scaling; "
                "no_message supplies no vector and has null norms."
            ),
            "weight_diagnostic_semantics": (
                "Cosine standard deviation uses the population convention over episodes; "
                "the deviation ratio is null if the median centered anchor norm is zero. "
                "The centroid probe uses Euclidean distance with two whole templates held out."
            ),
            "weightings": [asdict(weighting) for weighting in (*WEIGHTINGS, TOP1)],
            "conditions": CONDITIONS,
            "per_seed": per_seed,
            "cells": cells,
            **selection_tables(cells),
        }

    for seed in config.seeds:
        metadata, measurements = measure_seed(config, receiver, sender, seed)
        if results and set(measurements) != set(results):
            raise RuntimeError("Seed measurement grid changed")
        per_seed.append(metadata)
        for key, conditions in measurements.items():
            results.setdefault(key, []).append({"seed": seed, "conditions": conditions})
        stage0.write_partial(f"{config.out}.seed-{seed}", snapshot(False))
    return snapshot(True)


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-episodes", type=int, default=300)
    parser.add_argument("--sender-layers", nargs="+", type=int)
    parser.add_argument("--receiver-layers", nargs="+", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.n_episodes = min(args.n_episodes, 16)
    args.sender_layers = tuple(args.sender_layers or ((8,) if args.smoke else (8, 16, 23)))
    args.receiver_layers = tuple(args.receiver_layers or ((4,) if args.smoke else (4, 9, 14, 27)))
    args.seeds = tuple(args.seeds)
    config = Config(**vars(args))
    config.validate()
    return config


def write_final(out: str, result: dict[str, Any]) -> None:
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with Path(out).open("x", encoding="utf-8") as file:
        file.write(payload)


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    check_output_available(config.out)
    receiver = HFBackend(config.receiver, config.receiver_rev, config.device)
    sender = HFBackend(config.sender, config.sender_rev, config.device)
    write_final(config.out, run_anchors(config, receiver, sender))


if __name__ == "__main__":
    main()
