"""Measure identity readout in variance-ranked and class-mean subspaces."""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from .episodes import NAMES, TEMPLATES, ProbeExample, probe_split, stage_rng
from .graft import IDENTITY_ATOL, Forward, HiddenForward, _hidden, check_forward, wilson_interval
from .hf_backend import HFBackend
from .stage0 import Backend, batches, extract_states, layer_grid, write_partial

KEEP = (1, 2, 4, 8, 16, 32, 64, 128)
REMOVE = (1, 2, 4, 8, 16, 32, 64)
CLASS_MEAN = (1, 2, 4, 8, 15)
CHANCE = 1 / len(NAMES)
DRAWS = 5
RECONSTRUCTION_RTOL = 1e-6
ORTHONORMALITY_ATOL = 1e-8

type ProbeKey = tuple[str, int | str] | tuple[str, int | str, int]
type ProbeCounts = dict[str, Any]


class PositionBackend(Backend, Protocol):
    tokenizer: Any
    model: nn.Module


@dataclass(frozen=True)
class Config:
    receiver: str
    sender: str
    receiver_rev: str
    sender_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False

    def validate(self) -> None:
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if self.batch_size < 1:
            raise ValueError("Expected positive batch size")


def source_prompts(rows: Sequence[ProbeExample], replacement: str | None = None) -> list[str]:
    return [TEMPLATES[row.template].format(name=replacement or NAMES[row.target]) for row in rows]


def name_positions(
    backend: PositionBackend, rows: Sequence[ProbeExample], replacement: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Find the last token of each name in the actual left-padded rendered prompt."""
    sources = source_prompts(rows, replacement)
    prompts = [backend.render(source) for source in sources]
    batch = backend.tokenizer(
        prompts, add_special_tokens=False, padding=True, return_attention_mask=True,
        return_tensors="pt", return_offsets_mapping=True,
    )
    ids, mask, offsets = batch["input_ids"], batch["attention_mask"], batch["offset_mapping"]
    if ids.ndim != 2 or mask.shape != ids.shape or offsets.shape != (*ids.shape, 2):
        raise ValueError("Invalid tokenization shapes for name capture")
    if ids.shape[0] != len(rows) or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Invalid tokenization rows or attention mask")
    if not torch.all(mask[:, -1] == 1) or not torch.all(mask[:, 1:] >= mask[:, :-1]):
        raise ValueError("Expected nonempty left-padded prompts")

    positions = []
    for i, (row, source, prompt) in enumerate(zip(rows, sources, prompts, strict=True)):
        name = replacement or NAMES[row.target]
        if source not in prompt or name not in source:
            raise ValueError(f"Cannot locate {name!r} in the rendered source")
        start = prompt.index(source) + source.index(name)
        end = start + len(name)
        span = [
            j for j, (left, right) in enumerate(offsets[i].tolist())
            if mask[i, j] and left < right and left < end and right > start
        ]
        if (
            not span or span != list(range(span[0], span[-1] + 1))
            or offsets[i, span[0], 0] > start or offsets[i, span[-1], 1] < end
        ):
            raise ValueError(f"Cannot locate a complete token span for {name!r}")
        decoded = backend.tokenizer.decode(
            ids[i, span].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        if decoded.strip() != name:
            raise ValueError(f"Name span for {name!r} decodes to {decoded!r}")
        positions.append(span[-1])
    return torch.tensor(positions, dtype=torch.long), ids.detach().clone()


def _at_positions(hidden: Tensor, positions: Tensor) -> Tensor:
    if (
        hidden.ndim != 3 or positions.ndim != 1 or positions.dtype != torch.long
        or len(positions) != hidden.shape[0] or torch.any(positions < 0)
        or torch.any(positions >= hidden.shape[1])
    ):
        raise ValueError("Invalid per-row capture positions")
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), positions.to(hidden.device)]


@torch.no_grad()
def capture_positions(
    blocks: Sequence[nn.Module], run: Forward, layers: Sequence[int], positions: Tensor,
) -> dict[int, Tensor]:
    """Capture raw block outputs at a potentially different token index per row."""
    states: dict[int, Tensor] = {}
    handles = []

    def capture(layer: int) -> Callable:
        def hook(_module: nn.Module, _args: tuple, output: object) -> None:
            if layer in states:
                raise RuntimeError(f"Block {layer} executed more than once")
            states[layer] = _at_positions(_hidden(output), positions).detach().clone()

        return hook

    if len(set(layers)) != len(layers) or any(not 0 <= k < len(blocks) for k in layers):
        raise ValueError("Invalid capture layers")
    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(capture(layer)))
        result = run()
    finally:
        for handle in handles:
            handle.remove()
    check_forward(result)
    if set(states) != set(layers):
        raise RuntimeError("Not all requested blocks executed")
    for state in states.values():
        if len(state) != len(result.label_logits) or not torch.isfinite(state).all():
            raise ValueError("Invalid captured name-token state")
    return states


@torch.no_grad()
def check_position_capture(
    blocks: Sequence[nn.Module], hidden_forward: HiddenForward,
    states: dict[int, Tensor], positions: Tensor,
) -> dict[int, float]:
    hidden_states = hidden_forward()
    if len(hidden_states) != len(blocks) + 1:
        raise RuntimeError("Unexpected number of model hidden states")
    errors = {}
    for layer, captured in states.items():
        if layer == len(blocks) - 1:
            continue  # The final returned state may be normalized.
        reference = _at_positions(hidden_states[layer + 1], positions)
        if reference.shape != captured.shape or not torch.isfinite(reference).all():
            raise RuntimeError("Invalid name-token hidden-state reference")
        error = float((reference - captured).abs().max())
        if error > IDENTITY_ATOL:
            raise RuntimeError(f"Name capture consistency failed at block {layer}: {error}")
        errors[layer] = error
    if not errors:
        raise RuntimeError("Name capture requires a checked block below the last block")
    return errors


def extract_name_states(
    backend: PositionBackend, examples: Sequence[ProbeExample],
    layers: Sequence[int], batch_size: int, replacement: str | None = None,
) -> tuple[dict[int, Tensor], dict[int, float]]:
    parts: dict[int, list[Tensor]] = {layer: [] for layer in layers}
    errors: dict[int, float] = {}
    for rows in batches(examples, batch_size):
        positions, expected_ids = name_positions(backend, rows, replacement)
        prepared = backend.prepare(source_prompts(rows, replacement))
        calls = 0

        def verify_ids(
            _module: nn.Module, _args: tuple, kwargs: dict, expected: Tensor = expected_ids,
        ) -> None:
            nonlocal calls
            actual = kwargs.get("input_ids")
            if not isinstance(actual, Tensor) or not torch.equal(actual.cpu(), expected.cpu()):
                raise RuntimeError("Name position input_ids differ from the actual model forward")
            calls += 1

        handle = backend.model.register_forward_pre_hook(verify_ids, with_kwargs=True)
        try:
            states = capture_positions(backend.blocks, prepared.run, layers, positions)
            if calls != 1:
                raise RuntimeError("Expected one verified name capture forward")
            batch_errors = check_position_capture(
                backend.blocks, prepared.hidden_states, states, positions,
            )
            if calls != 2:
                raise RuntimeError("Expected one verified hidden-state reference forward")
        finally:
            handle.remove()
        for layer, error in batch_errors.items():
            errors[layer] = max(errors.get(layer, error), error)
        for layer, state in states.items():
            parts[layer].append(state.cpu())
    return {layer: torch.cat(chunks) for layer, chunks in parts.items()}, errors


def participation_ratio(eigenvalues: NDArray) -> float:
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues < 0) or eigenvalues.sum() <= 0:
        raise ValueError("Participation ratio requires finite nonnegative eigenvalues and variance")
    fractions = eigenvalues / eigenvalues.sum()
    return float(1 / np.sum(fractions**2))


def fit_probe(train: NDArray, train_y: NDArray, *, strict: bool = False) -> Pipeline | None:
    classifier = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000)
    probe = make_pipeline(StandardScaler(), classifier)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            probe.fit(train, train_y)
    except ConvergenceWarning as error:
        if strict:
            raise RuntimeError("Raw full-width probe did not converge") from error
        return None
    if list(classifier.classes_) != list(range(len(NAMES))):
        raise RuntimeError("Probe did not train on all identities")
    if max(classifier.n_iter_) >= classifier.max_iter:
        if strict:
            raise RuntimeError("Raw full-width probe did not converge")
        return None
    return probe


def prediction_counts(predicted: NDArray | None, test_y: NDArray) -> ProbeCounts:
    if predicted is None:
        return {"converged": False}
    return {"correct": int(np.count_nonzero(predicted == test_y)), "total": len(test_y)}


def probe_counts(
    train: NDArray, test: NDArray, train_y: NDArray, test_y: NDArray,
) -> ProbeCounts:
    probe = fit_probe(train, train_y)
    return prediction_counts(probe.predict(test) if probe is not None else None, test_y)


def project_out(states: NDArray, basis: NDArray) -> NDArray:
    return states - (states @ basis.T) @ basis


def pca_checks(centered: NDArray, scores: NDArray, basis: NDArray) -> dict[str, float]:
    reconstruction = float(np.linalg.norm(centered - scores @ basis) / np.linalg.norm(centered))
    orthonormality = float(np.max(np.abs(basis @ basis.T - np.eye(len(basis)))))
    if not reconstruction < RECONSTRUCTION_RTOL:
        raise RuntimeError(f"PCA relative reconstruction error: {reconstruction}")
    if not orthonormality < ORTHONORMALITY_ATOL:
        raise RuntimeError(f"PCA orthonormality error: {orthonormality}")
    return {"relative_reconstruction_error": reconstruction,
            "orthonormality_max_abs_error": orthonormality}


def random_directions(span: NDArray, rng: np.random.Generator) -> NDArray:
    """Uniform orthonormal basis inside the numerical row span of training states."""
    rotation, triangular = np.linalg.qr(rng.standard_normal((len(span), len(span))))
    rotation *= np.sign(np.diag(triangular))
    return rotation.T @ span


def class_mean_basis(train: NDArray, labels: NDArray) -> NDArray:
    means = np.stack([train[labels == i].mean(axis=0) for i in range(len(NAMES))])
    _, _, basis = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
    return basis[:CLASS_MEAN[-1]]


def variance_fraction(states: NDArray, basis: NDArray) -> float | None:
    # Centre each split on its own mean for the variance diagnostic only.
    centered = states - states.mean(axis=0)
    total = np.sum(centered**2)
    return float(np.sum((centered @ basis.T)**2) / total) if total > 0 else None


def measure_states(
    train: NDArray, test: NDArray, train_y: NDArray, test_y: NDArray,
    *, anonymous_test: NDArray, random_train_y: NDArray,
    class_null_labels: Sequence[NDArray], rng: np.random.Generator,
) -> tuple[dict[str, Any], dict[ProbeKey, ProbeCounts]]:
    """Fit bases on training states only and evaluate held-out templates."""
    train, test = np.asarray(train, dtype=np.float64), np.asarray(test, dtype=np.float64)
    anonymous_test = np.asarray(anonymous_test, dtype=np.float64)
    if (
        train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
        or len(train) != len(train_y) or len(test) != len(test_y)
        or anonymous_test.shape != test.shape
        or not all(np.isfinite(a).all() for a in (train, test, anonymous_test))
    ):
        raise ValueError("Invalid train/test state arrays")
    if len(class_null_labels) != DRAWS:
        raise ValueError("Expected five class-mean label permutations")
    available = min(len(train) - 1, train.shape[1])
    if available < CLASS_MEAN[-1]:
        raise ValueError("Insufficient dimensions for the 15-direction class-mean basis")
    mean = train.mean(axis=0)
    centered_train, centered_test = train - mean, test - mean
    _, singular, directions = np.linalg.svd(centered_train, full_matrices=False)
    directions = directions[:available]
    eigenvalues = singular[:available] ** 2 / (len(train) - 1)
    ratio = participation_ratio(eigenvalues)
    train_scores, test_scores = centered_train @ directions.T, centered_test @ directions.T
    checks = pca_checks(centered_train, train_scores, directions)
    rank = int(np.count_nonzero(
        singular[:available] > singular[0] * max(train.shape) * np.finfo(np.float64).eps
    ))

    raw = fit_probe(train, train_y, strict=True)
    assert raw is not None
    raw_prediction = raw.predict(test)
    full = fit_probe(train_scores, train_y)
    full_prediction = full.predict(test_scores) if full is not None else None
    probes: dict[ProbeKey, ProbeCounts] = {
        ("raw", "all"): prediction_counts(raw_prediction, test_y),
        ("keep", "all"): prediction_counts(full_prediction, test_y),
        ("someone", "all"): prediction_counts(raw.predict(anonymous_test), test_y),
        ("random_labels", "raw"): probe_counts(train, test, random_train_y, test_y),
        ("random_labels", "keep_8"): probe_counts(
            train_scores[:, :8], test_scores[:, :8], random_train_y, test_y,
        ),
        ("random_labels", "keep_all"): probe_counts(
            train_scores, test_scores, random_train_y, test_y,
        ),
    }
    someone = probes["someone", "all"]
    someone["at_chance"] = someone["correct"] * len(NAMES) == someone["total"]
    agreement = (float(np.mean(raw_prediction == full_prediction))
                 if full_prediction is not None else None)
    for m in KEEP:
        if m <= available:
            probes["keep", m] = probe_counts(
                train_scores[:, :m], test_scores[:, :m], train_y, test_y,
            )
    for m in REMOVE:
        if m <= available:
            basis = directions[:m]
            probes["remove_raw", m] = probe_counts(
                project_out(centered_train, basis), project_out(centered_test, basis),
                train_y, test_y,
            )
        if m < available:
            probes["remove_scores", m] = probe_counts(
                train_scores[:, m:], test_scores[:, m:], train_y, test_y,
            )

    for draw in range(DRAWS):
        random_basis = random_directions(directions[:rank], rng)
        random_train = centered_train @ random_basis.T
        random_test = centered_test @ random_basis.T
        for m in (*KEEP, "all"):
            n = available if m == "all" else m
            if n <= rank:
                probes["random_keep", m, draw] = probe_counts(
                    random_train[:, :n], random_test[:, :n], train_y, test_y,
                )
        for m in REMOVE:
            if m <= rank:
                probes["random_remove_raw", m, draw] = probe_counts(
                    project_out(centered_train, random_basis[:m]),
                    project_out(centered_test, random_basis[:m]), train_y, test_y,
                )
            if m < rank:
                probes["random_remove_scores", m, draw] = probe_counts(
                    random_train[:, m:], random_test[:, m:], train_y, test_y,
                )

    class_basis = class_mean_basis(train, train_y)
    class_train = centered_train @ class_basis.T
    class_test = centered_test @ class_basis.T
    for m in CLASS_MEAN:
        probes["class_mean", m] = probe_counts(
            class_train[:, :m], class_test[:, :m], train_y, test_y,
        )
    probes["class_mean_remove_raw", 15] = probe_counts(
        project_out(centered_train, class_basis), project_out(centered_test, class_basis),
        train_y, test_y,
    )
    null_fractions = []
    for draw, labels in enumerate(class_null_labels):
        null_basis = class_mean_basis(train, labels)
        null_fractions.append({"draw": draw, "train": variance_fraction(train, null_basis),
                               "test": variance_fraction(test, null_basis)})
        null_train, null_test = centered_train @ null_basis.T, centered_test @ null_basis.T
        probes["class_mean_permuted", 15, draw] = probe_counts(
            null_train, null_test, labels, test_y,
        )
        probes["class_mean_permuted_basis", 15, draw] = probe_counts(
            null_train, null_test, train_y, test_y,
        )
    reported = min(256, available)
    spectrum = {
        "width": train.shape[1], "all_available": available, "numerical_rank": rank,
        "max_reported_components": reported,
        "explained_variance_ratio": (eigenvalues[:reported] / eigenvalues.sum()).tolist(),
        "participation_ratio": ratio,
        "class_mean_variance_fraction": variance_fraction(train, class_basis),
        "class_mean_test_variance_fraction": variance_fraction(test, class_basis),
        "class_mean_permuted_variance_fractions": null_fractions,
        "raw_pca_prediction_agreement_rate": agreement,
        "pca_checks": checks,
        "unavailable_keep": [m for m in KEEP if m > available],
        "unavailable_remove": [m for m in REMOVE if m > available],
        "unavailable_remove_scores": [m for m in REMOVE if m >= available],
        "unavailable_random_keep": [m for m in KEEP if m > rank] + (
            ["all"] if available > rank else []
        ),
        "unavailable_random_remove_raw": [m for m in REMOVE if m > rank],
        "unavailable_random_remove_scores": [m for m in REMOVE if m >= rank],
    }
    return spectrum, probes


def summarize(
    counts: dict[tuple, list[ProbeCounts]], completed: Sequence[int],
) -> list[dict[str, Any]]:
    cells = []
    for key, per_seed in counts.items():
        model, position, layer, method, components, *draw = key
        # A rank-deficient seed can have fewer available random directions.
        seeds = [row["seed"] for row in per_seed]
        if seeds != [seed for seed in completed if seed in seeds]:
            raise RuntimeError(f"Invalid or duplicate seed counts for {key}")
        if seeds != list(completed) and method not in (
            "random_keep", "random_remove_raw", "random_remove_scores",
        ):
            raise RuntimeError(f"Missing seed counts for {key}")
        converged = [row for row in per_seed if row.get("converged", True)]
        correct = sum(row["correct"] for row in converged)
        total = sum(row["total"] for row in converged)
        pooled = {
            "correct": correct, "total": total, "accuracy": correct / total if total else None,
            "wilson_95": wilson_interval(correct, total) if total else None,
            "converged_seeds": len(converged), "nonconverged_seeds": len(per_seed) - len(converged),
            "unavailable_seeds": [seed for seed in completed if seed not in seeds],
        }
        if method == "someone":
            pooled["at_chance"] = len(converged) == len(completed) and all(
                row["at_chance"] for row in converged
            )
        cell = {"model": model, "position": position, "layer": layer, "method": method,
                "components": components, "per_seed": per_seed, "pooled": pooled}
        if draw:
            cell["draw"] = draw[0]
        cells.append(cell)
    return cells


def wilson_at_level(correct: int, total: int, level: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = correct / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def random_label_summary(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple, list[dict]] = {}
    for cell in cells:
        if cell["method"] == "random_labels":
            key = (cell["model"], cell["position"], cell["components"])
            groups.setdefault(key, []).append(cell["pooled"])
    level = 1 - 0.05 / len(groups) if groups else None
    tests = []
    for (model, position, variant), rows in groups.items():
        correct = sum(row["correct"] for row in rows)
        total = sum(row["total"] for row in rows)
        missing = sum(row["nonconverged_seeds"] + len(row["unavailable_seeds"]) for row in rows)
        interval = wilson_at_level(correct, total, level) if total else None
        passed = interval is not None and missing == 0 and interval[0] <= CHANCE <= interval[1]
        tests.append({"model": model, "position": position, "variant": variant,
                      "correct": correct, "total": total,
                      "accuracy": correct / total if total else None,
                      "wilson_interval": interval, "missing_layer_seed_cells": missing,
                      "passed": passed})
    return {"random_labels_passed": bool(tests) and all(t["passed"] for t in tests),
            "n_pooled_tests": len(groups), "wilson_level": level, "tests": tests}


def run_dims(config: Config, receiver: PositionBackend, sender: PositionBackend) -> dict[str, Any]:
    config.validate()
    models = {"receiver": receiver, "sender": sender}
    if any(len(backend.blocks) < 2 for backend in models.values()):
        raise ValueError("Each model must expose at least two blocks")
    stride = 8 if config.smoke else 1
    grids = {name: layer_grid(len(b.blocks), stride) for name, b in models.items()}
    spectra = []
    counts: dict[tuple, list[ProbeCounts]] = {}
    completed: list[int] = []
    splits = []
    capture_checks = []

    def snapshot(complete: bool) -> dict[str, Any]:
        cells = summarize(counts, completed)
        random_labels = random_label_summary(cells)
        return {
            "schema_version": 2, "complete": complete, "completed": completed,
            "config": asdict(config), "identities": NAMES, "templates": TEMPLATES,
            "layer_convention": "zero-based raw transformer block output",
            "positions": {"final": "last rendered-prompt token", "name": "last target-name token"},
            "models": {
                name: {**b.metadata(), "revision": getattr(config, f"{name}_rev"),
                       "n_layers": len(b.blocks), "layers": grids[name]}
                for name, b in models.items()
            },
            "spectrum": {
                "fit": "centred training states only",
                "max_reported_components": max(r["max_reported_components"] for r in spectra),
                "all_available_formula": "min(n_train - 1, width)",
                "participation_ratio_formula": "(sum(lambda_i))**2 / sum(lambda_i**2)",
                "class_mean_variance_fraction_formula": "sum((X_centered @ B.T)**2) / "
                "sum(X_centered**2), B = top 15 centred training class-mean directions; "
                "each split centred on its own mean for this diagnostic",
                "per_seed": spectra,
            },
            "probe": {
                "standardizer": "StandardScaler (fit on training templates only)",
                "solver": "lbfgs", "C": 1.0, "max_iter": 2000, "splits": splits,
                "keep": [*KEEP, "all"], "remove": REMOVE, "class_mean": CLASS_MEAN,
                "random_labels": "permuted training labels, true test labels; "
                "raw, keep 8, keep all",
                "random_directions": "five seeded orthonormal bases in the numerical training span;"
                " nested prefixes for keep, complements for remove_scores, ambient residuals for "
                "remove_raw; empty complements and dimensions beyond rank are unavailable",
                "class_mean_null": "five permuted training label bases; class_mean_permuted fits "
                "the shuffled labels, class_mean_permuted_basis fits true labels; both evaluate "
                "true test labels",
                "someone": "raw real-prompt probe evaluated on matching templates with name "
                "replaced by someone (last token of someone at the name site)",
                "chance": CHANCE,
                "wilson_note": "Pooled Wilson intervals are optimistic because seeds reuse the "
                "same 128 prompts; pooled random-label tests also reuse examples across layers.",
            },
            "checks": {
                "capture_atol": IDENTITY_ATOL, "per_seed": capture_checks,
                "pca_reconstruction_rtol": RECONSTRUCTION_RTOL,
                "pca_orthonormality_atol": ORTHONORMALITY_ATOL,
                "random_labels_passed": random_labels["random_labels_passed"] if complete else None,
                "random_labels": random_labels,
            },
            "cells": cells,
        }

    for seed in config.seeds:
        rng = stage_rng(seed, "c")
        train, test = probe_split(rng)
        train_y, test_y = np.array([r.target for r in train]), np.array([r.target for r in test])
        random_train_y = rng.permutation(train_y)
        class_null_labels = [rng.permutation(train_y) for _ in range(DRAWS)]
        splits.append({
            "seed": seed, "train_templates": sorted({r.template for r in train}),
            "test_templates": sorted({r.template for r in test}),
            "train_rows": len(train), "test_rows": len(test),
        })
        for model, backend in models.items():
            layers = grids[model]
            for position in ("final", "name"):
                if position == "final":
                    train_states = extract_states(backend, [r.source for r in train], layers,
                                                  config.batch_size)
                    test_states = extract_states(backend, [r.source for r in test], layers,
                                                 config.batch_size)
                    anonymous_states = extract_states(
                        backend, source_prompts(test, "someone"), layers, config.batch_size,
                    )
                else:
                    train_states, train_errors = extract_name_states(
                        backend, train, layers, config.batch_size,
                    )
                    test_states, test_errors = extract_name_states(
                        backend, test, layers, config.batch_size,
                    )
                    anonymous_states, anonymous_errors = extract_name_states(
                        backend, test, layers, config.batch_size, replacement="someone",
                    )
                    capture_checks.append({"seed": seed, "model": model,
                                           "train": train_errors, "test": test_errors,
                                           "someone": anonymous_errors})
                for layer in layers:
                    try:
                        spectrum, probes = measure_states(
                            train_states[layer].numpy(), test_states[layer].numpy(),
                            train_y, test_y, anonymous_test=anonymous_states[layer].numpy(),
                            random_train_y=random_train_y, class_null_labels=class_null_labels,
                            rng=rng,
                        )
                    except RuntimeError as error:
                        raise RuntimeError(
                            f"{model} {position} block {layer}, seed {seed}: {error}"
                        ) from error
                    spectra.append({"seed": seed, "model": model, "position": position,
                                    "layer": layer, **spectrum})
                    for probe_key, count in probes.items():
                        key = (model, position, layer, *probe_key)
                        counts.setdefault(key, []).append({"seed": seed, **count})
        completed.append(seed)
        write_partial(config.out, snapshot(False))
    return snapshot(True)


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--smoke", action="store_true", help="Use at most two seeds and layer stride 8",
    )
    args = parser.parse_args(argv)
    args.seeds = tuple(args.seeds[:2] if args.smoke else args.seeds)
    config = Config(**vars(args))
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    path = Path(config.out)
    if path.exists():
        raise FileExistsError(f"Result already exists: {path}")
    receiver = HFBackend(config.receiver, config.receiver_rev, config.device)
    sender = HFBackend(config.sender, config.sender_rev, config.device)
    result = run_dims(config, receiver, sender)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(payload)


if __name__ == "__main__":
    main()
