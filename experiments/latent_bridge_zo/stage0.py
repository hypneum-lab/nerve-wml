"""Stage 0 receiver competence, self-graft map and identity readouts."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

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
    IDENTITY_ATOL,
    MODES,
    ForwardResult,
    PreparedBatch,
    capture_states,
    check_forward,
    check_grafts,
    graft_forward,
    wilson_interval,
)
from .hf_backend import HFBackend


class Backend(Protocol):
    blocks: Sequence[nn.Module]

    def prepare(self, contents: Sequence[str]) -> PreparedBatch: ...
    def render(self, content: str) -> str: ...
    def metadata(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Config:
    receiver: str
    sender: str
    receiver_rev: str
    sender_rev: str
    out: str
    n_episodes: int = 300
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    layer_stride: int = 1
    batch_size: int = 64
    device: str = "cuda"
    stages: tuple[str, ...] = ("a", "b", "c")
    smoke: bool = False

    def validate(self) -> None:
        if self.n_episodes < 2 or self.layer_stride < 1 or self.batch_size < 1:
            raise ValueError("Need at least two episodes, positive stride and positive batch size")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if not self.stages or not set(self.stages) <= {"a", "b", "c"}:
            raise ValueError("Expected stages a, b and/or c")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("Duplicate stages")


@dataclass
class PredictionCounts:
    correct: int = 0
    total: int = 0
    predicted_labels: list[int] = field(default_factory=lambda: [0] * len(LABELS))
    label_mass_sum: float = 0.0
    source_target_present: int = 0
    source_target_chosen: int = 0

    def add(
        self, result: ForwardResult, episodes: Sequence[Episode],
        source_targets: Sequence[str] | None = None,
    ) -> None:
        check_forward(result)
        predictions = result.label_logits.argmax(dim=-1).tolist()
        if len(predictions) != len(episodes):
            raise ValueError("Prediction count does not match episode rows")
        if source_targets is not None and len(source_targets) != len(episodes):
            raise ValueError("Source target count does not match episode rows")
        self.total += len(predictions)
        self.label_mass_sum += float(result.label_mass.sum(dtype=torch.float64))
        for i, (prediction, episode) in enumerate(zip(predictions, episodes, strict=True)):
            self.correct += int(prediction == episode.correct_label)
            self.predicted_labels[prediction] += 1
            if source_targets is not None:
                target = source_targets[i]
                if target != episode.target and target in episode.candidates:
                    self.source_target_present += 1
                    self.source_target_chosen += int(prediction == episode.candidates.index(target))

    def diagnostics(self, stage: str, expected_total: int) -> dict[str, Any]:
        if self.total != expected_total or sum(self.predicted_labels) != self.total:
            raise RuntimeError("Measured prediction total does not match the episode count")
        if not 0 <= self.source_target_chosen <= self.source_target_present <= self.total:
            raise RuntimeError("Invalid source-target counts")
        if stage == "a":
            return {
                "predicted_labels": self.predicted_labels,
                "mean_label_mass": self.label_mass_sum / self.total,
            }
        return {
            "predicted_labels": self.predicted_labels,
            "source_target_present": self.source_target_present,
            "source_target_chosen": self.source_target_chosen,
        }


class Results:
    def __init__(self) -> None:
        self.cells: dict[tuple, list[dict[str, Any]]] = {}

    def record(self, cell: tuple, seed: int, correct: int, total: int, **diagnostics: Any) -> None:
        if not 0 <= correct <= total or total < 1:
            raise ValueError("Invalid measurement counts")
        self.cells.setdefault(cell, []).append(
            {"seed": seed, "correct": correct, "total": total, **diagnostics}
        )

    def summarize(self, completed: dict[str, list[int]]) -> list[dict[str, Any]]:
        cells = []
        for key, counts in self.cells.items():
            if [row["seed"] for row in counts] != completed[key[0]]:
                raise RuntimeError(f"Missing or duplicate seed measurements for {key}")
            correct = sum(row["correct"] for row in counts)
            total = sum(row["total"] for row in counts)
            fields = {
                "a": ("condition",),
                "b": ("source_layer", "target_layer", "mode", "condition"),
                "c": ("model", "layer"),
            }[key[0]]
            pooled = {
                "correct": correct, "total": total, "accuracy": correct / total,
                "wilson_95": wilson_interval(correct, total),
            }
            if key[0] in ("a", "b"):
                pooled["predicted_labels"] = [
                    sum(row["predicted_labels"][i] for row in counts) for i in range(len(LABELS))
                ]
            if key[0] == "a":
                pooled["mean_label_mass"] = sum(
                    row["mean_label_mass"] * row["total"] for row in counts
                ) / total
            elif key[0] == "b":
                for name in ("source_target_present", "source_target_chosen"):
                    pooled[name] = sum(row[name] for row in counts)
            cells.append({
                "stage": key[0],
                **dict(zip(fields, key[1:], strict=True)),
                "per_seed": counts,
                "pooled": pooled,
            })
        return cells


def batches[T](rows: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def layer_grid(n_layers: int, stride: int) -> list[int]:
    return sorted(set(range(0, n_layers, stride)) | {n_layers - 1})


def check_batches[T](rows: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Keep check batches at least two rows, merging any singleton tail."""
    size = max(size, 2)
    if len(rows) < 2:
        raise ValueError("Cross-prompt checks require at least two episodes")
    start = 0
    while start < len(rows):
        end = min(start + size, len(rows))
        if len(rows) - end == 1:
            end += 1
        yield rows[start:end]
        start = end


@torch.no_grad()
def receiver_competence(
    receiver: Backend, episodes: list[Episode], config: Config, seed: int, results: Results
) -> None:
    for condition in ("text", "no_info"):
        counts = PredictionCounts()
        for rows in batches(episodes, config.batch_size):
            prompts = [e.text if condition == "text" else e.question for e in rows]
            counts.add(receiver.prepare(prompts).run(), rows)
        results.record(
            ("a", condition), seed, counts.correct, counts.total,
            **counts.diagnostics("a", len(episodes)),
        )


def extract_states(
    backend: Backend, prompts: Sequence[str], layers: Sequence[int], batch_size: int
) -> dict[int, Tensor]:
    parts: dict[int, list[Tensor]] = {layer: [] for layer in layers}
    for rows in batches(prompts, batch_size):
        _, states = capture_states(backend.blocks, backend.prepare(rows).run, layers)
        for layer, state in states.items():
            parts[layer].append(state.cpu())
    return {layer: torch.cat(chunks) for layer, chunks in parts.items()}


@torch.no_grad()
def self_graft(
    receiver: Backend, episodes: list[Episode], permutation: Sequence[int],
    config: Config, seed: int, results: Results,
) -> None:
    layers = layer_grid(len(receiver.blocks), config.layer_stride)
    sources = extract_states(receiver, [e.source for e in episodes], layers, config.batch_size)
    # Derange once over the seed's entire episode batch, independent of
    # inference minibatch boundaries (including a possibly singleton tail).
    counts = {
        ("b", k, j, mode, condition): PredictionCounts()
        for k in layers for j in layers for mode in MODES
        for condition in ("intact", "deranged")
    }
    for indices in batches(list(range(len(episodes))), config.batch_size):
        rows = [episodes[i] for i in indices]
        run = receiver.prepare([episode.question for episode in rows]).run
        # Determine the activation device/dtype from a real block output.
        _, reference = capture_states(receiver.blocks, run, layers[:1])
        for k in layers:
            for condition, source_indices in (
                ("intact", list(indices)),
                ("deranged", [int(permutation[i]) for i in indices]),
            ):
                vectors = sources[k][source_indices].to(reference[layers[0]])
                source_targets = [episodes[i].target for i in source_indices]
                for j in layers:
                    for mode in MODES:
                        result = graft_forward(receiver.blocks, run, j, vectors, mode)
                        counts[("b", k, j, mode, condition)].add(result, rows, source_targets)
    for cell, count in counts.items():
        results.record(
            cell, seed, count.correct, count.total, **count.diagnostics("b", len(episodes))
        )


def readout(
    backend: Backend, model: str, train: list[ProbeExample], test: list[ProbeExample],
    config: Config, seed: int, results: Results,
) -> None:
    layers = list(range(len(backend.blocks)))
    train_states = extract_states(backend, [row.source for row in train], layers, config.batch_size)
    test_states = extract_states(backend, [row.source for row in test], layers, config.batch_size)
    train_y = [row.target for row in train]
    test_y = torch.tensor([row.target for row in test])
    for layer in layers:
        classifier = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000)
        probe = make_pipeline(StandardScaler(), classifier)
        probe.fit(train_states[layer].numpy(), train_y)
        if list(classifier.classes_) != list(range(len(NAMES))):
            raise RuntimeError("Probe did not train on all identities")
        if max(classifier.n_iter_) >= classifier.max_iter:
            raise RuntimeError(f"Probe did not converge for {model} block {layer}")
        predicted = torch.from_numpy(probe.predict(test_states[layer].numpy()))
        results.record(("c", model, layer), seed, int((predicted == test_y).sum()), len(test))


def receiver_checks(
    receiver: Backend, episodes: list[Episode], config: Config, seed: int
) -> dict[str, Any]:
    identity_errors: dict[int, float] = {}
    capture_errors: dict[int, float] = {}
    reach = 0.0
    transplant_error = 0.0
    smallest_transplant_change = float("inf")
    mass_sum = 0.0
    total = 0
    for rows in check_batches(episodes, config.batch_size):
        checks = check_grafts(
            receiver.blocks, receiver.prepare([e.question for e in rows])
        )
        for layer, error in checks.identity_errors.items():
            identity_errors[layer] = max(identity_errors.get(layer, error), error)
        for layer, error in checks.capture_errors.items():
            capture_errors[layer] = max(capture_errors.get(layer, error), error)
        reach = max(reach, checks.zero_change)
        transplant_error = max(transplant_error, checks.transplant_error)
        smallest_transplant_change = min(
            smallest_transplant_change, checks.transplant_baseline_change
        )
        total += checks.baseline.label_logits.shape[0]
        mass_sum += float(checks.baseline.label_mass.sum(dtype=torch.float64))
    if total != len(episodes):
        raise RuntimeError("Check batch row count does not match episode count")
    if reach <= IDENTITY_ATOL:
        raise RuntimeError("Zero-vector graft did not change receiver label logits above tolerance")
    return {
        "seed": seed,
        "rows": len(episodes),
        "mean_label_mass": mass_sum / total,
        "identity": [
            {"layer": layer, "max_abs_error": error, "passed": True}
            for layer, error in identity_errors.items()
        ],
        "zero_graft": {
            "layer": len(receiver.blocks) // 2, "max_abs_change": reach, "passed": True,
        },
        "last_block_transplant": {
            "layer": len(receiver.blocks) - 1, "max_abs_error": transplant_error,
            "min_batch_max_baseline_change": smallest_transplant_change, "passed": True,
        },
        "capture_consistency": [
            {"layer": layer, "max_abs_error": error, "passed": True}
            for layer, error in capture_errors.items()
        ],
    }


def write_partial(out: str, result: dict[str, Any]) -> None:
    path = Path(out + ".partial")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@torch.no_grad()
def run_stage0(config: Config, receiver: Backend, sender: Backend | None) -> dict[str, Any]:
    config.validate()
    if not receiver.blocks or ("c" in config.stages and (sender is None or not sender.blocks)):
        raise ValueError("Requested model must expose decoder blocks")
    results = Results()
    checks = []
    splits = []
    completed: dict[str, list[int]] = {stage: [] for stage in config.stages}
    check_stage = "b" if "b" in config.stages else "a"
    example = generate_episodes(1, stage_rng(config.seeds[0], check_stage))[0]
    text_example = generate_episodes(1, stage_rng(config.seeds[0], "a"))[0]
    probe_example = probe_split(stage_rng(config.seeds[0], "c"))[0][0].source
    source_example = (
        probe_example if "c" in config.stages and "b" not in config.stages else example.source
    )
    rendered_prompts = {
        "receiver": {
            "text": receiver.render(text_example.text),
            "question": receiver.render(example.question),
            "source": receiver.render(source_example),
        },
        "sender": {"source": sender.render(probe_example)} if sender is not None else None,
    }

    def snapshot(complete: bool) -> dict[str, Any]:
        if complete and any(seeds != list(config.seeds) for seeds in completed.values()):
            raise RuntimeError("Final result is missing completed seed/stage pairs")
        return {
            "schema_version": 2,
            "complete": complete,
            "completed": completed,
            "config": asdict(config),
            "identities": NAMES, "labels": LABELS, "templates": TEMPLATES,
            "layer_convention": "zero-based raw transformer block output",
            "layer_grid": {
                "layers": layer_grid(len(receiver.blocks), config.layer_stride),
                "always_includes_last_block": True,
            },
            "derangement_scope": "entire seed episode batch",
            "rendered_prompts": rendered_prompts,
            "models": {
                "receiver": {"n_layers": len(receiver.blocks), **receiver.metadata()},
                "sender": ({"n_layers": len(sender.blocks), **sender.metadata()}
                           if sender is not None else None),
            },
            "checks": {
                "identity_atol": IDENTITY_ATOL, "zero_min_change": IDENTITY_ATOL,
                "transplant_atol": IDENTITY_ATOL, "capture_atol": IDENTITY_ATOL,
                "episode_stage": check_stage,
                "batching": "at least two rows; singleton tail merged into preceding batch",
                "per_seed": checks,
            },
            "probe": {
                "standardizer": "StandardScaler (fit on training templates only)",
                "solver": "lbfgs", "C": 1.0, "max_iter": 2000, "splits": splits,
            },
            "cells": results.summarize(completed),
        }

    def save_stage(seed: int, stage: str) -> None:
        completed[stage].append(seed)
        write_partial(config.out, snapshot(False))

    for seed in config.seeds:
        rng = stage_rng(seed, check_stage)
        check_episodes = generate_episodes(config.n_episodes, rng)
        checks.append(receiver_checks(receiver, check_episodes, config, seed))
        if "a" in config.stages:
            episodes_a = (check_episodes if check_stage == "a" else
                          generate_episodes(config.n_episodes, stage_rng(seed, "a")))
            receiver_competence(receiver, episodes_a, config, seed, results)
            save_stage(seed, "a")
        if "b" in config.stages:
            permutation = derange_targets(check_episodes, rng)
            self_graft(receiver, check_episodes, permutation.tolist(), config, seed, results)
            save_stage(seed, "b")
        if "c" in config.stages:
            if sender is None:
                raise RuntimeError("Stage c requires a sender")
            train, test = probe_split(stage_rng(seed, "c"))
            splits.append({
                "seed": seed,
                "train_templates": sorted({row.template for row in train}),
                "test_templates": sorted({row.template for row in test}),
                "train_rows": len(train), "test_rows": len(test),
            })
            readout(sender, "sender", train, test, config, seed, results)
            readout(receiver, "receiver", train, test, config, seed, results)
            save_stage(seed, "c")

    return snapshot(True)


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--n-episodes", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--layer-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stages", choices=("a", "b", "c"), nargs="+", default=["a", "b", "c"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds = [0, 1]
        args.n_episodes = 16
        args.layer_stride = 8
    args.seeds = tuple(args.seeds)
    args.stages = tuple(args.stages)
    config = Config(**vars(args))
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    path = Path(config.out)
    if path.exists():
        raise FileExistsError(f"Result already exists: {path}")
    receiver = HFBackend(config.receiver, config.receiver_rev, config.device)
    sender = (
        HFBackend(config.sender, config.sender_rev, config.device) if "c" in config.stages else None
    )
    result = run_stage0(config, receiver, sender)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(payload)


if __name__ == "__main__":
    main()
