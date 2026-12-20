"""Closed-form, name-disjoint cross-model residual-stream bridge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch
from torch import Tensor

from . import episodes
from . import vocab_bridge as vocab
from .graft import IDENTITY_ATOL, _hidden, check_grafts, check_layers
from .hf_backend import HFBackend
from .namepos import RELATIVE_ATOL, compare_rows, graft_positions, require_new_output
from .stage0 import batches, write_partial
from .twoobj import code_sha256

CANDIDATE_NAMES = tuple(
    """
Alice Bob Carol David Emma Frank Grace Henry Irene Jack Kate Liam Maria Noah Olivia Paul
Abigail Adam Adrian Alan Albert Alex Amanda Amy Andrew Angela Anna Anthony Arthur Ashley
Barbara Benjamin Betty Brenda Brian Bruce Caleb Carl Catherine Charles Charlotte Chloe
Christian Christopher Claire Clara Daniel Deborah Dennis Diana Donald Dorothy Douglas Dylan
Edward Eleanor Elizabeth Ella Emily Eric Ethan Eva Evelyn Fiona Gabriel Gary George Gloria
Hannah Harold Harry Helen Holly Isaac Isabel Jacob James Jane Janet Jason Jennifer Jessica
Joan John Jonathan Joseph Joyce Julia Julie Justin Karen Katherine Keith Kevin Laura Lauren
Lawrence Leah Leo Linda Lisa Louis Lucas Lucy Margaret Mark Martha Martin Mary Matthew Megan
Michael Michelle Nancy Natalie Nathan Nicholas Nicole Oscar Pamela Patricia Peter Philip Rachel
Rebecca Richard Robert Rose Ruth Ryan Samuel Sandra Sarah Scott Simon Sophia Stephen Susan
Thomas Timothy Victoria Violet Walter William Zoe
""".split()
)
TEMPLATES = episodes.TEMPLATES + (
    "The selected individual is {name}.",
    "Our target for this task is {name}.",
    "The correct choice will be {name}.",
    "Find the option for {name}.",
    "The person we want is {name}.",
    "For this question, choose {name}.",
    "I have selected {name}.",
    "The name to remember is {name}.",
    "The individual in question is {name}.",
    "Please identify {name}.",
    "The answer should refer to {name}.",
    "The designated person is {name}.",
    "Look for the name {name}.",
    "We have decided on {name}.",
    "The assigned target is {name}.",
    "Indicate {name} as the correct person.",
)
SENDER_LAYERS = (11, 17, 21, 23)
TARGET_LAYERS = (0, 2, 4, "embed")
RANKS = (8, 16, 32, 64, "full")
GAME_RANKS = (8, "full")
ALPHAS = tuple(10.0**power for power in range(-6, 4))
GAME_ALPHAS = (0.1, 1.0, 10.0, 100.0)
SELECTION_MODES = ("reconstruction", "game")
REGIMES = ("held_out_names", "seen_names")
K = 4
N_FOLDS = 4
INNER_FOLDS = 3
N_LABELS = len(episodes.LABELS)
MIN_NAMES = 64
SOLVER_TOL = 1e-7
Layer = int | str
Rank = int | str


def validate_game_alphas(alphas: Sequence[float]) -> None:
    if not alphas or any(not math.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Game alphas must be finite and strictly positive (at least one required)")
    if len(set(alphas)) != len(alphas):
        raise ValueError("Duplicate game alphas are not allowed")
    if any(a >= b for a, b in zip(alphas[:-1], alphas[1:], strict=True)):
        raise ValueError("Game alphas must be strictly increasing")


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
    rows_out: str | None = None
    sender_layer_filter: tuple[int, ...] | None = None
    target_layer_filter: tuple[Layer, ...] | None = None
    sites: tuple[str, ...] = vocab.SITES
    game_ranks: tuple[Rank, ...] = GAME_RANKS
    game_alphas: tuple[float, ...] = GAME_ALPHAS

    @property
    def sender_layers(self) -> tuple[int, ...]:
        return self.sender_layer_filter or ((23,) if self.smoke else SENDER_LAYERS)

    @property
    def target_layers(self) -> tuple[Layer, ...]:
        return self.target_layer_filter or ((0, "embed") if self.smoke else TARGET_LAYERS)

    @property
    def control_layers(self) -> tuple[Layer, ...]:
        return tuple(dict.fromkeys((0, *self.target_layers)))

    @property
    def templates(self) -> tuple[str, ...]:
        return TEMPLATES[:8] if self.smoke else TEMPLATES

    @property
    def ranks(self) -> tuple[Rank, ...]:
        return GAME_RANKS if self.smoke else RANKS

    @property
    def alphas(self) -> tuple[float, ...]:
        return ALPHAS

    def validate(self) -> None:
        validate_game_alphas(self.game_alphas)
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if self.batch_size < 4:
            raise ValueError("Expected batch size >= 4")
        for values, allowed in (
            (self.sender_layers, SENDER_LAYERS),
            (self.target_layers, TARGET_LAYERS),
            (self.sites, vocab.SITES),
            (self.game_ranks, GAME_RANKS),
        ):
            if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
                raise ValueError(f"Expected distinct choices from {allowed}: {values}")
        if self.sender_layer_filter == () or self.target_layer_filter == ():
            raise ValueError("Layer filters must be nonempty")
        for revision in (self.receiver_rev, self.sender_rev):
            if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise ValueError("Expected 40-hex model revisions")
        if self.rows_out is not None:
            paths = [Path(p).resolve() for p in (self.out, self.out + ".partial", self.rows_out)]
            if len(set(paths)) != 3:
                raise ValueError("Rows output must differ from result and partial paths")


def filter_names(
    tokenizer: Any, candidates: Sequence[str] = CANDIDATE_NAMES, minimum: int = MIN_NAMES
) -> dict[str, int]:
    """Keep the first eligible spelling in each case-insensitive prefix conflict."""
    kept: dict[str, int] = {}
    for name in candidates:
        folded = name.casefold()
        if any(folded.startswith(n.casefold()) or n.casefold().startswith(folded) for n in kept):
            continue
        ids = tokenizer.encode(" " + name, add_special_tokens=False)
        if len(ids) == 1 and tokenizer.decode(ids) == " " + name and ids[0] not in kept.values():
            kept[name] = ids[0]
    if len(kept) < minimum:
        raise RuntimeError(f"Only {len(kept)} eligible names; require {minimum}")
    return kept


@dataclass(frozen=True)
class Episode(episodes.Episode):
    @property
    def source(self) -> str:
        return TEMPLATES[self.template].format(name=self.target)


def locate(backend: HFBackend, episode: Episode, *, source_only=False, carrier=False):
    word = vocab.FILLER if carrier else episode.target
    source = TEMPLATES[episode.template].format(name=word)
    if len(re.findall(rf"\b{re.escape(word)}\b", source, flags=re.IGNORECASE)) != 1:
        raise RuntimeError(f"Expected exactly one occurrence of {word!r} in the source")
    content = source if source_only else f"{source}\n{episode.question}"
    start = TEMPLATES[episode.template].index("{name}")
    prompt = vocab.locate_prompt(backend, content, word, start)
    token = backend.tokenizer.encode(" " + word, add_special_tokens=False)
    if len(token) != 1 or prompt.first != prompt.last or prompt.ids[prompt.first] != token[0]:
        raise RuntimeError(f"Invalid leading-space slot for {word!r}")
    return prompt


@dataclass(frozen=True)
class Split:
    train_names: tuple[int, ...]
    test_names: tuple[int, ...]
    train_templates: tuple[int, ...]
    test_templates: tuple[int, ...]
    inner_validation_names: tuple[tuple[int, ...], ...]
    inner_validation_templates: tuple[tuple[int, ...], ...] = ()


def name_folds(names: Sequence[int], rng: np.random.Generator, n_folds: int):
    return tuple(
        tuple(int(i) for i in part) for part in np.array_split(rng.permutation(names), n_folds)
    )


def make_splits(n_names: int, n_templates: int, rng: np.random.Generator):
    all_names = tuple(range(n_names))
    if n_templates < N_LABELS + INNER_FOLDS:
        raise ValueError("Need four game templates and at least three training templates")
    template_order = rng.permutation(n_templates).tolist()
    test_templates = tuple(template_order[:N_LABELS])
    train_templates = tuple(template_order[N_LABELS:])
    folds = name_folds(all_names, rng, N_FOLDS)
    held_out = []
    for test in folds:
        train = tuple(i for i in all_names if i not in test)
        held_out.append(
            Split(train, test, train_templates, test_templates, name_folds(train, rng, INNER_FOLDS))
        )
    seen = Split(
        all_names,
        all_names,
        train_templates,
        test_templates,
        (),
        name_folds(train_templates, rng, INNER_FOLDS),
    )
    return {REGIMES[0]: held_out, REGIMES[1]: [seen]}


def pair_indices(names, templates, n_templates: int, device: torch.device) -> Tensor:
    return torch.tensor([n * n_templates + t for n in names for t in templates], device=device)


def derangements(names: Sequence[int], rng: np.random.Generator, count: int = K):
    """Distinct nonzero cyclic shifts of a randomly ordered name pool."""
    if len(set(names)) != len(names) or len(names) <= count:
        raise ValueError("Need more distinct names than derangements")
    order = rng.permutation(names)
    shifts = rng.choice(np.arange(1, len(order)), count, replace=False)
    return [
        dict(zip(order.tolist(), np.roll(order, int(shift)).tolist(), strict=True))
        for shift in shifts
    ]


@dataclass(frozen=True)
class Ridge:
    weight: Tensor
    x_mean: Tensor
    b: Tensor

    def predict(self, x: Tensor) -> Tensor:
        return (x.double() - self.x_mean) @ self.weight + self.b


def ridge_fit(x: Tensor, y: Tensor, penalty: float, *, dual: bool | None = None) -> Ridge:
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or penalty <= 0:
        raise ValueError("Expected paired matrices and positive ridge penalty")
    x, y = x.double(), y.double()
    x_mean, b = x.mean(0), y.mean(0)
    xc, yc = x - x_mean, y - b
    n, d = xc.shape
    if dual is None:
        dual = n < d
    if dual:
        gram = xc @ xc.T
        gram.diagonal().add_(penalty)
        weight = xc.T @ torch.linalg.solve(gram, yc)
    else:
        gram = xc.T @ xc
        gram.diagonal().add_(penalty)
        weight = torch.linalg.solve(gram, xc.T @ yc)
    return Ridge(weight, x_mean, b)


def rank_versions(model: Ridge, ranks: Sequence[Rank]) -> dict[Rank, Ridge]:
    """Plain SVD of W, used only for the reconstruction comparison."""
    versions = {}
    u, s, vh = torch.linalg.svd(model.weight, full_matrices=False)
    for rank in ranks:
        if rank == "full":
            versions[rank] = model
        else:
            weight = (u[:, :rank] * s[:rank]) @ vh[:rank]
            versions[rank] = replace(model, weight=weight)
    return versions


def reduced_rank_versions(
    model: Ridge, train_x: Tensor, ranks: Sequence[Rank]
) -> dict[Rank, Ridge]:
    """Project W on its output (right) side onto the fitted-value singular subspace."""
    fitted = (train_x.double() - model.x_mean) @ model.weight
    _, basis = torch.linalg.eigh(fitted.T @ fitted)
    # Match the number of right vectors returned by a thin fitted-value SVD.
    basis = basis[:, -min(fitted.shape):]
    return {
        rank: model
        if rank == "full"
        else replace(
            model, weight=(model.weight @ basis[:, -rank:]) @ basis[:, -rank:].T
        )
        for rank in ranks
    }


def solver_check(device: torch.device) -> dict[str, float]:
    generator = torch.Generator(device=device).manual_seed(751)
    x = torch.randn(32, 7, generator=generator, device=device, dtype=torch.float64)
    weight = torch.randn(7, 5, generator=generator, device=device, dtype=torch.float64)
    bias = torch.randn(5, generator=generator, device=device, dtype=torch.float64)
    y = x @ weight + bias
    primal = ridge_fit(x, y, 1e-8, dual=False)
    dual = ridge_fit(x, y, 1e-8, dual=True)
    # The underdetermined planted map is identifiable on the centred row space.
    wide = x.T
    wide_centered = wide - wide.mean(0)
    wide_weight = wide_centered.T @ weight
    wide_y = wide @ wide_weight + bias
    wide_model = ridge_fit(wide, wide_y, 1e-8)
    return {
        "planted_weight_error": float((primal.weight - weight).norm() / weight.norm()),
        "planted_prediction_error": float((primal.predict(x) - y).norm() / y.norm()),
        "primal_dual_error": float((dual.weight - primal.weight).norm() / primal.weight.norm()),
        "wide_weight_error": float((wide_model.weight - wide_weight).norm() / wide_weight.norm()),
        "wide_prediction_error": float((wide_model.predict(wide) - wide_y).norm() / wide_y.norm()),
    }


def reconstruction(predicted: Tensor, expected: Tensor, train_mean: Tensor) -> dict:
    expected = expected.double()
    predicted = predicted.double()
    norm = expected.norm()
    residual = (predicted - expected).norm()
    centred = expected - train_mean
    centred_norm = centred.norm()
    return {
        "relative_error_uncentred": float(residual / norm) if norm > 0 else None,
        "cosine_uncentred": float(
            torch.nn.functional.cosine_similarity(predicted, expected, dim=-1).mean()
        ),
        "r2_centred": float(1 - (residual / centred_norm).square()) if centred_norm > 0 else None,
        "cosine_centred": float(
            torch.nn.functional.cosine_similarity(predicted - train_mean, centred, dim=-1).mean()
        ),
    }


def lambda_scale(x: Tensor) -> float:
    x = x.double()
    xc = x - x.mean(0)
    scale = float(xc.square().sum() / xc.shape[1])
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid centred training design for relative lambda")
    return scale


def scale_diagnostics(x: Tensor, y: Tensor) -> dict:
    x, y = x.double(), y.double()
    x_std, y_std = x.std(0, unbiased=False), y.std(0, unbiased=False)
    mean = y.mean(0)
    deviation = (y - mean).norm(dim=1).mean()
    return {
        "x_dimension_std_mean": float(x_std.mean()),
        "x_dimension_std_std": float(x_std.std(unbiased=False)),
        "y_dimension_std_mean": float(y_std.mean()),
        "y_dimension_std_std": float(y_std.std(unbiased=False)),
        "y_mean_norm_over_mean_centred_norm": float(mean.norm() / deviation)
        if deviation > 0
        else None,
    }


def inner_partitions(split: Split):
    """Yield inner training and validation axes inside the outer training product."""
    by_template = bool(split.inner_validation_templates)
    folds = split.inner_validation_templates if by_template else split.inner_validation_names
    pool = split.train_templates if by_template else split.train_names
    if (
        set(split.train_templates) & set(split.test_templates)
        or (not by_template and set(split.train_names) & set(split.test_names))
        or sorted(i for fold in folds for i in fold) != sorted(pool)
    ):
        raise RuntimeError("Inner validation must partition the outer training axis")
    for fold in folds:
        rest = tuple(i for i in pool if i not in fold)
        if by_template:
            yield split.train_names, rest, split.train_names, fold
        else:
            yield rest, split.train_templates, fold, split.train_templates


def criterion_report(alphas: Sequence[float], values: Sequence[float], *, maximize: bool) -> dict:
    ordered = sorted(zip(alphas, values, strict=True), key=lambda p: (
        -p[1] if maximize else p[1], p[0]
    ))
    return {
        "inner_criterion_by_alpha": dict(zip(map(str, alphas), values, strict=True)),
        "inner_best_second_gap": abs(ordered[0][1] - ordered[1][1]) if len(ordered) > 1 else None,
    }


def select_lambda(
    x: Tensor,
    targets: dict[Layer, Tensor],
    split: Split,
    n_templates: int,
    alphas: Sequence[float],
):
    """Inner CV over names or templates, with alpha scaled on each inner training set."""
    widths = [v.shape[1] for v in targets.values()]
    y = torch.cat(list(targets.values()), dim=1)
    errors = torch.zeros((len(alphas), len(widths)), device=x.device, dtype=torch.float64)
    centred_errors = torch.zeros_like(errors)
    centred_defined = torch.ones(len(widths), device=x.device, dtype=torch.bool)
    partitions = list(inner_partitions(split))
    for train_names, train_templates, valid_names, valid_templates in partitions:
        train = pair_indices(train_names, train_templates, n_templates, x.device)
        valid = pair_indices(valid_names, valid_templates, n_templates, x.device)
        a, b = x[train].double(), y[train].double()
        scale = lambda_scale(a)
        xm, ym = a.mean(0), b.mean(0)
        a, b = a - xm, b - ym
        validation_x = x[valid].double() - xm
        validation_y = y[valid].double()
        if a.shape[0] < a.shape[1]:
            eigen, basis = torch.linalg.eigh(a @ a.T)
            left, right = (validation_x @ a.T) @ basis, basis.T @ b
        else:
            eigen, basis = torch.linalg.eigh(a.T @ a)
            left, right = validation_x @ basis, basis.T @ (a.T @ b)
        eigen = eigen.clamp_min(0)
        norms = torch.stack([truth.square().sum() for truth in validation_y.split(widths, dim=1)])
        centred_norms = torch.stack(
            [truth.square().sum() for truth in (validation_y - ym).split(widths, dim=1)]
        )
        centred_defined &= centred_norms > 0
        centred_norms = torch.where(centred_norms > 0, centred_norms, 1)
        for i, alpha in enumerate(alphas):
            penalty = alpha * scale
            residual = (left / (eigen + penalty)) @ right + ym - validation_y
            squared = torch.stack([delta.square().sum() for delta in residual.split(widths, dim=1)])
            errors[i] += squared / norms
            centred_errors[i] += squared / centred_norms
    errors = (errors / len(partitions)).sqrt()
    centred_errors = (centred_errors / len(partitions)).sqrt()
    uncentred_best = errors.argmin(dim=0).tolist()
    centred_best = centred_errors.argmin(dim=0).tolist()
    defined = centred_defined.tolist()
    best = [
        c if valid else u
        for c, u, valid in zip(centred_best, uncentred_best, defined, strict=True)
    ]
    train = pair_indices(split.train_names, split.train_templates, n_templates, x.device)
    scale = lambda_scale(x[train])
    return {
        layer: {
            "alpha": alphas[best[j]],
            "lambda": alphas[best[j]] * scale,
            "lambda_scale": scale,
            "lambda_at_grid_edge": best[j] in (0, len(alphas) - 1),
            "inner_relative_errors": errors[:, j].tolist(),
            "inner_relative_errors_centred": centred_errors[:, j].tolist() if defined[j] else None,
            "lambda_selection_criterion": (
                "centred" if best[j] != uncentred_best[j] else "uncentred"
            ),
            "uncentred_argmin_alpha": alphas[uncentred_best[j]],
            **criterion_report(
                alphas, (centred_errors if defined[j] and best[j] != uncentred_best[j]
                         else errors)[:, j].tolist(), maximize=False,
            ),
        }
        for j, layer in enumerate(targets)
    }


def planned_cell_forwards(config: Config, n_names: int, splits: Sequence[Split]) -> tuple[int, int]:
    """Inner and outer game forwards for one site and sender layer in one regime."""
    inner_batches = sum(
        math.ceil(len(valid_names) * len(valid_templates) / config.batch_size)
        for split in splits
        for _, _, valid_names, valid_templates in inner_partitions(split)
    )
    game_batches = math.ceil(n_names * N_LABELS / config.batch_size)
    inner = inner_batches * len(config.target_layers) * len(config.game_alphas)
    outer = (
        game_batches * len(config.target_layers) * len(config.game_ranks)
        * len(SELECTION_MODES) * (K + 3)
    )
    return inner, outer


def planned_forwards(config: Config, n_names: int, n_receiver_layers: int = 28) -> dict[str, int]:
    # Capture sender once and receiver twice (independent questions), shared by all seeds.
    capture = 3 * math.ceil(n_names * len(config.templates) / config.batch_size)
    checks = len(check_layers(n_receiver_layers)) + 4
    game_batches = math.ceil(n_names * N_LABELS / config.batch_size)
    source_cells = len(config.sites) * len(config.sender_layers)
    # Inner games have the same partition sizes for every seed, independent of order.
    partitions = make_splits(n_names, len(config.templates), np.random.default_rng(0))
    cell_counts = [planned_cell_forwards(config, n_names, splits) for splits in partitions.values()]
    inner_forwards = source_cells * sum(inner for inner, _ in cell_counts)
    per_seed = (
        len(REGIMES) * game_batches * (5 + 2 * len(config.control_layers))
        + source_cells * sum(inner + outer for inner, outer in cell_counts)
    )
    return {
        "shared_capture": capture,
        "shared_graft_checks": checks,
        "inner_game_per_seed": inner_forwards,
        "per_seed": per_seed,
        "total": capture + checks + len(config.seeds) * per_seed,
    }


@torch.no_grad()
def capture(backend: HFBackend, batch: vocab.TokenBatch, layers: Sequence[int], *, both: bool):
    states = {}
    handles = []

    def hook(layer: int, _module, _args, output):
        hidden = _hidden(output)
        sites = {"name_last_token": hidden[batch.rows, batch.slots]}
        if both:
            sites["final_token"] = hidden[:, -1]
        for site, value in sites.items():
            key = (site, layer)
            if key in states or not torch.isfinite(value).all():
                raise RuntimeError(f"Invalid state capture at {key}")
            states[key] = value.detach().clone()

    try:
        for layer in layers:
            handles.append(
                backend.blocks[layer].register_forward_hook(
                    lambda mod, args, output, k=layer: hook(k, mod, args, output)
                )
            )
        vocab.forward_logits(backend, batch)
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(layers) * (2 if both else 1):
        raise RuntimeError("Missing state captures")
    return states


def make_episode(
    names: Sequence[str], target: int, template: int, pool: Sequence[int], rng: np.random.Generator
) -> Episode:
    others = rng.choice([n for n in pool if n != target], 3, replace=False).tolist()
    order = rng.permutation([target, *others])
    return Episode(names[target], tuple(names[i] for i in order), template)


@torch.no_grad()
def capture_pairs(
    config: Config, receiver: HFBackend, sender: HFBackend, names: Sequence[str], checks: dict
):
    rng = np.random.default_rng(20261219)
    pool = list(range(len(names)))
    rows = [
        make_episode(names, n, t, pool, rng) for n in pool for t in range(len(config.templates))
    ]
    parts_x: dict = {}
    parts_y: dict = {}
    errors = {str(k): 0.0 for k in config.control_layers}
    checks["question_invariance"] = {
        "relative_tolerance": RELATIVE_ATOL,
        "max_errors": errors,
        "pairs": len(rows),
    }
    receiver_layers = [k for k in config.control_layers if isinstance(k, int)]
    checks["tokenization_audit"] = [
        {
            "target": e.target,
            "template": e.template,
            "sender_sites": {
                site: {
                    "token_index": index,
                    "token_id": prompt.ids[index],
                    "decoded_token": sender.tokenizer.decode([prompt.ids[index]]),
                }
                for site, index in (
                    ("name_last_token", prompt.last), ("final_token", len(prompt.ids) - 1)
                )
            },
        }
        for e in rows[:3]
        for prompt in [locate(sender, e, source_only=True)]
    ]
    embedding = receiver.model.get_input_embeddings()
    for group in batches(rows, config.batch_size):
        sender_tokens = vocab.token_batch(
            sender, [locate(sender, e, source_only=True) for e in group]
        )
        for key, value in capture(sender, sender_tokens, config.sender_layers, both=True).items():
            if key[0] in config.sites:
                parts_x.setdefault(key, []).append(value)
        first = vocab.token_batch(receiver, [locate(receiver, e) for e in group])
        # Independently change candidate identities and order, ensuring a different question.
        changed = []
        for e in group:
            other = make_episode(names, names.index(e.target), e.template, pool, rng)
            if other.question == e.question:
                other = replace(other, candidates=other.candidates[1:] + other.candidates[:1])
            changed.append(other)
        second = vocab.token_batch(receiver, [locate(receiver, e) for e in changed])
        references = []
        for batch in (first, second):
            states = capture(receiver, batch, receiver_layers, both=False)
            targets = {layer: value for (_, layer), value in states.items()}
            targets["embed"] = embedding(batch.ids[batch.rows, batch.slots]).detach()
            references.append(targets)
        for k in config.control_layers:
            expected, actual = references[0][k], references[1][k]
            error = compare_rows(expected, actual)
            errors[str(k)] = max(errors[str(k)], error)
            if error > RELATIVE_ATOL:
                raise RuntimeError(f"Question invariance failed at {k}: {error}")
            parts_y.setdefault(k, []).append(expected)
    return (
        {key: torch.cat(parts) for key, parts in parts_x.items()},
        {key: torch.cat(parts) for key, parts in parts_y.items()},
    )


@dataclass(frozen=True)
class Game:
    rows: list[Episode]
    folds: list[int]
    carriers: list[vocab.TokenBatch]
    controls: dict[str, Tensor]
    native: dict[Layer, Tensor]
    mean_only: dict[Layer, Tensor]
    donors: list[list[int]]
    candidate_donors: list[int]


def game_rows(
    names: Sequence[str], splits: Sequence[Split], rng: np.random.Generator
) -> tuple[list[Episode], list[list[int]], list[int]]:
    by_name = {}
    donors = [{} for _ in range(K)]
    for split in splits:
        pool = split.test_names
        for name in pool:
            by_name[name] = split
        for destination, permutation in zip(donors, derangements(pool, rng), strict=True):
            destination.update(permutation)
    rows = []
    candidate_donors = []
    for name in range(len(names)):
        split = by_name[name]
        for j, template in enumerate(split.test_templates):
            others = rng.choice(
                [n for n in split.test_names if n != name], 3, replace=False
            ).tolist()
            candidate_donors.append(int(rng.choice(others)) * N_LABELS + j)
            correct = (name + j) % N_LABELS
            others.insert(correct, name)
            rows.append(Episode(names[name], tuple(names[i] for i in others), template))
    donor_rows = [
        [mapping[n] * N_LABELS + j for n in range(len(names)) for j in range(N_LABELS)]
        for mapping in donors
    ]
    return rows, donor_rows, candidate_donors


def game_indices(names: Sequence[int], device: torch.device) -> Tensor:
    return pair_indices(names, range(N_LABELS), N_LABELS, device)


def score_vectors(
    receiver: HFBackend, carriers: Sequence[vocab.TokenBatch], vectors: Tensor, layer: Layer
) -> Tensor:
    # One vector per recipient row, ordered identically to the carriers.
    dtype = receiver.model.get_input_embeddings().weight.dtype
    outputs = []
    start = 0
    for batch in carriers:
        end = start + len(batch.ids)
        vector = vectors[start:end].to(dtype=dtype)
        if layer == "embed":
            result = vocab.receiver_forward(receiver, batch, vector)
        else:
            result = graft_positions(
                receiver.blocks,
                lambda batch=batch: vocab.receiver_forward(receiver, batch),
                batch.slots,
                layer,
                vector,
                "replace",
            )
        outputs.append(result.label_logits)
        start = end
    if start != len(vectors):
        raise RuntimeError("Vector and game row counts differ")
    return torch.cat(outputs)


def row_metrics(logits: Tensor, rows: Sequence[Episode]) -> tuple[Tensor, Tensor, Tensor]:
    labels = torch.tensor([e.correct_label for e in rows], device=logits.device)
    predicted = logits.argmax(dim=-1)
    logp = logits.double().log_softmax(dim=-1).gather(-1, labels[:, None]).squeeze(-1)
    return predicted, (predicted == labels).double(), logp


@dataclass(frozen=True)
class InnerGame:
    train: Tensor
    valid: Tensor
    rows: list[Episode]
    carriers: list[vocab.TokenBatch]


def prepare_inner_games(
    config: Config, receiver: HFBackend, names: Sequence[str], split: Split,
    rng: np.random.Generator,
) -> list[InnerGame]:
    """Build intact-only games from each inner validation product."""
    games = []
    for train_names, train_templates, valid_names, valid_templates in inner_partitions(split):
        rows = []
        allowed_names = {names[n] for n in valid_names}
        for n in valid_names:
            for j, t in enumerate(valid_templates):
                episode = make_episode(names, n, t, valid_names, rng)
                others = [name for name in episode.candidates if name != episode.target]
                others.insert((n + j) % N_LABELS, episode.target)
                episode = replace(episode, candidates=tuple(others))
                if (episode.target != names[n] or episode.template != t
                        or not set(episode.candidates) <= allowed_names):
                    raise RuntimeError("Inner game episode escaped validation product")
                rows.append(episode)
        carriers = [
            vocab.token_batch(receiver, [locate(receiver, e, carrier=True) for e in group])
            for group in batches(rows, config.batch_size)
        ]
        n_templates = len(config.templates)
        games.append(InnerGame(
            pair_indices(train_names, train_templates, n_templates, receiver.device),
            pair_indices(valid_names, valid_templates, n_templates, receiver.device),
            rows, carriers,
        ))
    return games


@torch.no_grad()
def select_game_lambda(
    receiver: HFBackend, x: Tensor, targets: dict[Layer, Tensor], split: Split,
    n_templates: int, games: Sequence[InnerGame], game_alphas: Sequence[float] = GAME_ALPHAS,
) -> dict:
    """Maximize pooled inner intact logp, sharing a spectral ridge path across targets."""
    widths = [v.shape[1] for v in targets.values()]
    y = torch.cat(list(targets.values()), dim=1)
    totals = {layer: dict.fromkeys(game_alphas, 0.0) for layer in targets}
    count = 0
    for game, axes in zip(games, inner_partitions(split), strict=True):
        train_names, train_templates, valid_names, valid_templates = axes
        train = pair_indices(train_names, train_templates, n_templates, x.device)
        valid = pair_indices(valid_names, valid_templates, n_templates, x.device)
        if not torch.equal(game.train, train) or not torch.equal(game.valid, valid):
            raise RuntimeError("Inner game indices escaped validation product")
        a, b = x[train].double(), y[train].double()
        scale = lambda_scale(a)
        xm, ym = a.mean(0), b.mean(0)
        a, b = a - xm, b - ym
        validation_x = x[valid].double() - xm
        if a.shape[0] < a.shape[1]:
            eigen, basis = torch.linalg.eigh(a @ a.T)
            left, right = (validation_x @ a.T) @ basis, basis.T @ b
        else:
            eigen, basis = torch.linalg.eigh(a.T @ a)
            left, right = validation_x @ basis, basis.T @ (a.T @ b)
        eigen = eigen.clamp_min(0)
        for alpha in game_alphas:
            predicted = (left / (eigen + alpha * scale)) @ right + ym
            for (layer, native), vectors in zip(
                targets.items(), predicted.split(widths, dim=1), strict=True
            ):
                logits = score_vectors(receiver, game.carriers, vectors.to(native.dtype), layer)
                totals[layer][alpha] += float(row_metrics(logits, game.rows)[2].sum())
        count += len(game.rows)
    train = pair_indices(split.train_names, split.train_templates, n_templates, x.device)
    scale = lambda_scale(x[train])
    selections = {}
    for layer, sums in totals.items():
        means = {alpha: total / count for alpha, total in sums.items()}
        best = min(means, key=lambda alpha: (-means[alpha], alpha))
        selections[layer] = {
            "alpha": best,
            "lambda": best * scale,
            "lambda_scale": scale,
            "lambda_at_grid_edge": best in (min(game_alphas), max(game_alphas)),
            "lambda_selection_criterion": "mean_logp_correct_intact",
            **criterion_report(game_alphas, list(means.values()), maximize=True),
        }
    return selections


def norm_diagnostics(predicted: Tensor, native: Tensor) -> dict:
    predicted, native = predicted.double(), native.double()
    predicted_norm = float(predicted.norm(dim=1).mean())
    native_norm = float(native.norm(dim=1).mean())
    return {
        "mean_predicted_l2_norm": predicted_norm,
        "mean_native_l2_norm": native_norm,
        "predicted_native_norm_ratio": predicted_norm / native_norm if native_norm else None,
        "mean_predicted_native_cosine": float(
            torch.nn.functional.cosine_similarity(predicted, native, dim=1).mean()
        ),
    }


def summarize(
    logits: Tensor,
    baseline: Tensor,
    rows: Sequence[Episode],
    *,
    donor_names: Sequence[Sequence[str]] | None = None,
) -> dict:
    """Aggregate one or multiple conditions over identical recipient rows."""
    if logits.ndim == 2:
        logits = logits[None]
    base_predicted, base_correct, base_logp = row_metrics(baseline, rows)
    predictions, correct, logp = zip(*(row_metrics(part, rows) for part in logits), strict=True)
    predicted, accuracy, logp_correct = map(torch.stack, (predictions, correct, logp))
    result = {
        "total": predicted.numel(),
        "correct": int(accuracy.sum()),
        "accuracy": float(accuracy.mean()),
        "predicted_labels": torch.bincount(predicted.flatten(), minlength=N_LABELS).tolist(),
        "logp_correct": float(logp_correct.mean()),
        "delta_logp_vs_no_message": float((logp_correct - base_logp).mean()),
        "delta_accuracy_vs_no_message": float((accuracy - base_correct).mean()),
    }
    if donor_names is not None:
        donor_labels = torch.tensor(
            [
                [
                    row.candidates.index(name) if name in row.candidates else -1
                    for row, name in zip(rows, names, strict=True)
                ]
                for names in donor_names
            ],
            device=logits.device,
        )
        present = donor_labels >= 0
        chosen = int(((predicted == donor_labels) & present).sum())
        baseline_chosen = int(((base_predicted == donor_labels) & present).sum())
        total = int(present.sum())
        result.update(
            rows=len(rows),
            draws=len(logits),
            donor_present=total,
            donor_chosen=chosen,
            donor_follow_rate=chosen / total if total else None,
            donor_follow_rate_no_message=baseline_chosen / total if total else None,
        )
    return result


def paired(intact: Tensor, deranged: Tensor, rows: Sequence[Episode]) -> dict:
    _, correct, logp = row_metrics(intact, rows)
    _, donor_correct, donor_logp = zip(*(row_metrics(part, rows) for part in deranged), strict=True)
    delta_correct = correct - torch.stack(donor_correct).mean(0)
    delta_logp = logp - torch.stack(donor_logp).mean(0)
    names = list(dict.fromkeys(row.target for row in rows))
    name_indices = {name: index for index, name in enumerate(names)}
    indices = torch.tensor([name_indices[row.target] for row in rows], device=intact.device)
    membership = torch.nn.functional.one_hot(indices, num_classes=len(names)).double()
    deltas = torch.stack((delta_correct, delta_logp), dim=1)
    means = (membership.T @ deltas) / membership.sum(0)[:, None]
    name_means = [
        {"name": name, "accuracy": acc, "logp_correct": lp}
        for name, (acc, lp) in zip(names, means.tolist(), strict=True)
    ]
    return {
        "accuracy": float(delta_correct.mean()),
        "logp_correct": float(delta_logp.mean()),
        "per_name_means": name_means,
    }


def write_rows(
    output: TextIO | None,
    context: dict,
    condition: str,
    logits: Tensor,
    baseline: Tensor,
    rows: Sequence[Episode],
    donors: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
):
    if output is None:
        return
    predicted, correct, logp = row_metrics(logits, rows)
    _, base_correct, base_logp = row_metrics(baseline, rows)
    values = torch.stack(
        (predicted, correct, logp, correct - base_correct, logp - base_logp), dim=1
    )
    for i, (row, value) in enumerate(zip(rows, values.tolist(), strict=True)):
        label, hit, lp, da, dl = value
        record = {
            **context,
            "condition": condition,
            "target": row.target,
            "template": row.template,
            "candidates": row.candidates,
            "correct_label": row.correct_label,
            "predicted_label": int(label),
            "correct": bool(hit),
            "logp_correct": lp,
            "delta_accuracy_vs_no_message": da,
            "delta_logp_vs_no_message": dl,
        }
        if donors is not None:
            record["donor"] = donors[i]
        if folds is not None:
            record["fold"] = folds[i]
        output.write(json.dumps(record, allow_nan=False) + "\n")


@torch.no_grad()
def prepare_game(
    config: Config,
    receiver: HFBackend,
    names: Sequence[str],
    name_ids: dict[str, int],
    splits: Sequence[Split],
    y: dict[Layer, Tensor],
    rng: np.random.Generator,
    checks: dict,
) -> Game:
    rows, donors, candidate_donors = game_rows(names, splits, rng)
    carriers = []
    controls = {key: [] for key in ("text", "no_message", "literal")}
    embedding = receiver.model.get_input_embeddings()
    filler_id = vocab.leading_space_token(receiver.tokenizer, vocab.FILLER)["token_ids"][0]
    checks.update(
        raw_name_max_abs_error=0.0,
        filler_max_abs_error=0.0,
        shifted_min_abs_error=None,
        shifted_max_abs_error=0.0,
        native_accuracy={},
    )
    for group in batches(rows, config.batch_size):
        carrier = vocab.token_batch(receiver, [locate(receiver, e, carrier=True) for e in group])
        text = vocab.token_batch(receiver, [locate(receiver, e) for e in group])
        ids = torch.tensor([name_ids[e.target] for e in group], device=receiver.device)
        vocab.check_text_tokens(carrier, text, filler_id, ids)
        carriers.append(carrier)
        baseline = vocab.receiver_forward(receiver, carrier).label_logits
        text_logits = vocab.receiver_forward(receiver, text).label_logits
        literal = embedding(ids)
        raw = vocab.receiver_forward(receiver, carrier, literal).label_logits
        filler = embedding(carrier.ids[carrier.rows, carrier.slots])
        identity = vocab.receiver_forward(receiver, carrier, filler).label_logits
        shifted = vocab.receiver_forward(
            receiver, replace(carrier, slots=carrier.slots - 1), literal
        ).label_logits
        checks["raw_name_max_abs_error"] = max(
            checks["raw_name_max_abs_error"], float((raw - text_logits).abs().max())
        )
        checks["filler_max_abs_error"] = max(
            checks["filler_max_abs_error"], float((identity - baseline).abs().max())
        )
        shift_errors = (shifted - text_logits).abs().amax(dim=-1)
        minimum = float(shift_errors.min())
        previous = checks["shifted_min_abs_error"]
        checks["shifted_min_abs_error"] = minimum if previous is None else min(previous, minimum)
        checks["shifted_max_abs_error"] = max(
            checks["shifted_max_abs_error"], float(shift_errors.max())
        )
        vocab.check_identity(raw, text_logits, "Raw name identity")
        vocab.check_identity(identity, baseline, "Filler identity")
        vocab.check_shifted(shifted, text_logits)
        for key, value in (("text", text_logits), ("no_message", baseline), ("literal", raw)):
            controls[key].append(value)
    controls = {key: torch.cat(parts) for key, parts in controls.items()}
    text_accuracy = float(row_metrics(controls["text"], rows)[1].mean())
    checks["text_accuracy"] = text_accuracy
    if text_accuracy < 0.95:
        raise RuntimeError(f"Text accuracy failed: {text_accuracy}")
    native, means = {}, {}
    n_templates = len(config.templates)
    test_idx = torch.tensor(
        [i // N_LABELS * n_templates + row.template for i, row in enumerate(rows)],
        device=receiver.device,
    )
    for layer, target in y.items():
        native[layer] = score_vectors(receiver, carriers, target[test_idx], layer)
        mean_vectors = torch.empty_like(target[test_idx])
        for split in splits:
            train = pair_indices(
                split.train_names, split.train_templates, n_templates, receiver.device
            )
            means_for_fold = target[train].double().mean(0).to(target.dtype)
            mean_vectors[game_indices(split.test_names, receiver.device)] = means_for_fold
        means[layer] = score_vectors(receiver, carriers, mean_vectors, layer)
        accuracy = float(row_metrics(native[layer], rows)[1].mean())
        checks["native_accuracy"][str(layer)] = accuracy
        if layer == 0 and accuracy < 0.95:
            raise RuntimeError(f"Native accuracy failed at {layer}: {accuracy}")
    folds_by_name = {
        name: fold for fold, split in enumerate(splits) for name in split.test_names
    }
    folds = [folds_by_name[i // N_LABELS] for i in range(len(rows))]
    return Game(rows, folds, carriers, controls, native, means, donors, candidate_donors)


def training_derangements(splits: Sequence[Split], rng: np.random.Generator):
    return [derangements(split.train_names, rng, 1)[0] for split in splits]


def fit_source_models(train_x, targets, train, shuffled_train, selection):
    """Share the regularized solve across targets with the same penalty."""
    groups = {}
    for layer in targets:
        groups.setdefault(selection[layer]["lambda"], []).append(layer)
    for penalty, layers in groups.items():
        parts = [
            targets[layer][indices]
            for layer in layers
            for indices in (train, shuffled_train)
        ]
        joint = ridge_fit(train_x, torch.cat(parts, dim=1), penalty)
        widths = [part.shape[1] for part in parts]
        models = [
            Ridge(weight, joint.x_mean, bias)
            for weight, bias in zip(
                joint.weight.split(widths, dim=1), joint.b.split(widths), strict=True
            )
        ]
        yield from zip(layers, models[::2], models[1::2], strict=True)


def fit_source(
    config: Config,
    x: Tensor,
    y: dict[Layer, Tensor],
    splits: Sequence[Split],
    n_names: int,
    permutations: Sequence[dict[int, int]],
    *,
    receiver: HFBackend | None = None,
    inner_games: Sequence[Sequence[InnerGame]] | None = None,
):
    """Fit each outer split independently and assemble out-of-fold game vectors."""
    n_templates = len(config.templates)
    records = {k: [] for k in y}
    predictions = {
        (k, r): torch.empty((n_names * N_LABELS, v.shape[1]), device=v.device, dtype=v.dtype)
        for k, v in y.items()
        for r in config.game_ranks
    }
    shuffled = {key: torch.empty_like(value) for key, value in predictions.items()}
    for fold, (split, permutation) in enumerate(zip(splits, permutations, strict=True)):
        train = pair_indices(split.train_names, split.train_templates, n_templates, x.device)
        test = pair_indices(split.test_names, split.test_templates, n_templates, x.device)
        game = game_indices(split.test_names, x.device)
        train_x, test_x = x[train], x[test]
        if inner_games is None:
            selection = select_lambda(x, y, split, n_templates, config.alphas)
        else:
            selection = select_game_lambda(
                receiver, x, y, split, n_templates, inner_games[fold], config.game_alphas
            )
        shuffled_train = pair_indices(
            [permutation[n] for n in split.train_names],
            split.train_templates,
            n_templates,
            x.device,
        )
        for layer, model, bad in fit_source_models(train_x, y, train, shuffled_train, selection):
            target = y[layer]
            train_y, test_y = target[train], target[test]
            versions = reduced_rank_versions(model, train_x, config.ranks)
            svd_versions = rank_versions(model, config.ranks)
            bad_versions = reduced_rank_versions(bad, train_x, config.game_ranks)
            data = {"train": (train_x, train_y), "held_out": (test_x, test_y)}
            mean_metrics = {
                part: reconstruction(model.b.expand_as(truth), truth, model.b)
                for part, (_, truth) in data.items()
            }
            metrics = {}
            norms = {}
            for rank, version in versions.items():
                metrics[str(rank)] = {}
                for method, fitted in (
                    ("reduced_rank", version),
                    ("svd_of_weight", svd_versions[rank]),
                ):
                    if rank == "full" and method == "svd_of_weight":
                        metrics[str(rank)][method] = metrics[str(rank)]["reduced_rank"]
                        continue
                    metrics[str(rank)][method] = {
                        part: {
                            **reconstruction(fitted.predict(inputs), truth, model.b),
                            "mean_only": mean_metrics[part],
                        }
                        for part, (inputs, truth) in data.items()
                    }
                if rank in config.game_ranks:
                    predicted = version.predict(test_x).to(target.dtype)
                    predictions[(layer, rank)][game] = predicted
                    dtype = (
                        receiver.model.get_input_embeddings().weight.dtype
                        if receiver is not None else target.dtype
                    )
                    norms[str(rank)] = norm_diagnostics(predicted.to(dtype), test_y.to(dtype))
                    shuffled[(layer, rank)][game] = (
                        bad_versions[rank].predict(test_x).to(target.dtype)
                    )
            records[layer].append(
                {
                    "fold": fold,
                    **selection[layer],
                    "ranks": metrics,
                    "norm_diagnostics": norms,
                    "scale_diagnostics": scale_diagnostics(train_x, train_y),
                }
            )
    return records, predictions, shuffled


def score_cell(
    receiver: HFBackend,
    game: Game,
    layer: Layer,
    vectors: Tensor,
    shuffled: Tensor,
    context: dict,
    output: TextIO | None,
):
    intact = score_vectors(receiver, game.carriers, vectors, layer)
    deranged = torch.stack(
        [score_vectors(receiver, game.carriers, vectors[indices], layer) for indices in game.donors]
    )
    candidate = score_vectors(receiver, game.carriers, vectors[game.candidate_donors], layer)
    bad = score_vectors(receiver, game.carriers, shuffled, layer)
    donor_names = [[game.rows[i].target for i in indices] for indices in game.donors]
    candidate_names = [game.rows[i].target for i in game.candidate_donors]
    baseline = game.controls["no_message"]
    conditions = {
        "intact": intact,
        "shuffled_fit": bad,
    }
    summary = {k: summarize(v, baseline, game.rows) for k, v in conditions.items()}
    summary["deranged"] = summarize(deranged, baseline, game.rows, donor_names=donor_names)
    summary["deranged_in_candidates"] = summarize(
        candidate, baseline, game.rows, donor_names=[candidate_names]
    )
    write_rows(output, context, "intact", intact, baseline, game.rows, folds=game.folds)
    write_rows(output, context, "shuffled_fit", bad, baseline, game.rows, folds=game.folds)
    write_rows(
        output, context, "deranged_in_candidates", candidate, baseline, game.rows,
        candidate_names, game.folds,
    )
    for i, value in enumerate(deranged):
        write_rows(
            output,
            {**context, "derangement": i},
            "deranged",
            value,
            baseline,
            game.rows,
            donor_names[i],
            game.folds,
        )
    return {
        "conditions": summary,
        "paired_intact_minus_deranged": paired(intact, deranged, game.rows),
    }


def write_shared_rows(output: TextIO | None, context: dict, game: Game, splits: Sequence[Split]):
    if output is None:
        return
    baseline = game.controls["no_message"]
    for fold, split in enumerate(splits):
        indices = game_indices(split.test_names, baseline.device)
        rows = [game.rows[i] for i in indices.tolist()]
        fold_context = {**context, "fold": fold}
        for condition, logits in game.controls.items():
            write_rows(output, fold_context, condition, logits[indices], baseline[indices], rows)
        for condition, by_layer in (("native", game.native), ("mean_only", game.mean_only)):
            for layer, logits in by_layer.items():
                write_rows(
                    output,
                    {**fold_context, "target_layer": layer},
                    condition,
                    logits[indices],
                    baseline[indices],
                    rows,
                )


def fingerprint(path: str) -> str:
    return hashlib.sha256((Path(path) / "tokenizer.json").read_bytes()).hexdigest()


def check_graft_suite(receiver: HFBackend, names: Sequence[str], checks: dict) -> None:
    e = Episode(names[0], tuple(names[:N_LABELS]), 0)
    contents = [
        replace(e, candidates=e.candidates[i:] + e.candidates[:i]).text for i in range(N_LABELS)
    ]
    measured = check_grafts(receiver.blocks, receiver.prepare(contents))
    checks["graft_suite"] = {
        key: value for key, value in vars(measured).items() if key != "baseline"
    }
    if measured.zero_change <= IDENTITY_ATOL:
        raise RuntimeError("Zero-vector graft did not change receiver label logits above tolerance")


def split_report(split: Split, names: Sequence[str]) -> dict:
    return {
        "train_names": [names[i] for i in split.train_names],
        "test_names": [names[i] for i in split.test_names],
        "train_templates": split.train_templates,
        "test_templates": split.test_templates,
        "inner_validation_names": [
            [names[i] for i in fold] for fold in split.inner_validation_names
        ],
        "inner_validation_templates": split.inner_validation_templates,
    }


def require_new_outputs(config: Config) -> None:
    require_new_output(config.out)
    if config.rows_out and (Path(config.rows_out).exists() or Path(config.rows_out).is_symlink()):
        raise FileExistsError(config.rows_out)


@torch.no_grad()
def run_ridge_bridge(config: Config, receiver: HFBackend, sender: HFBackend) -> dict:
    config.validate()
    require_new_outputs(config)
    if max(config.sender_layers) >= len(sender.blocks) or max(
        k for k in config.control_layers if isinstance(k, int)
    ) >= len(receiver.blocks):
        raise ValueError("Requested layer outside model block range")
    if receiver.device != sender.device:
        raise ValueError("Sender and receiver must share a run device")
    result = {
        "schema_version": 4,
        "complete": False,
        "config": asdict(config),
        "code_sha256": code_sha256(),
        "checks": {},
        "tokenization_audit": [],
        "native_accuracy_by_seed": [],
        "completed_seeds": [],
        "per_seed": [],
        "rows_partial": False,
        "x_positive_control": None,
        "x_positive_control_by_sender_block": {str(layer): [] for layer in config.sender_layers},
        "x_positive_control_threshold": 0.9,
        "reading_notes": (
            "Source states are shared across seeds; seeds are not independent replications. "
            "At k=0/embed a successful map on seen names may be a name-to-embedding lookup "
            "(clear text by another route); only the held-out-name regime bears on a latent "
            "channel. "
            "This is one model pair and one task. The held-out-name game candidates come from "
            "the same outer test fold; donor names are distinct from the target and drawn within "
            "that fold. Four common templates per seed are held out of training in both regimes; "
            "held-out-name fits use only outer training names x the remaining templates, and "
            "seen-name fits use all names x the remaining templates. The game and reconstruction "
            "test products use all four held-out templates, with a Latin-square correct label "
            "(global name index + held-out template order index) modulo four. "
            "The centred map is (x - x_mean) @ W + b with b = training target mean. "
            "Mean-only is b; shuffled fit uses the intact penalty and permutes training names "
            "within template, then projects to the same reduced rank using its own fitted values. "
            "Both are expected near chance (0.25), non-blocking. Native is an empirical "
            "receiver-state oracle; other interventions could exceed its accuracy. A successful "
            "held-out map could still generalize by recovering lexical embeddings or "
            "orthographic features (initial, length), to be stratified offline. A null on "
            "held-out names is only interpretable if the "
            "sender-side positive control holds (seen_names, name_last_token, embed, full rank, "
            "intact accuracy >= 0.9 for each sender block and seed, reconstruction selection). "
            "Filters that omit this cell leave the positive control unmeasured. "
            "Game ranks are configurable within 8 and full to bound forwards; "
            "all configured ranks are measured for reconstruction using both methods. In the game "
            "W_r = W V_r V_r^T, projecting on the right (receiver/output side) with the top right "
            "singular vectors of the centred outer training fitted values Xc W, not reduced-rank "
            "ridge regression in the sense of the augmented-matrix estimator. Plain SVD of W "
            "is a reconstruction-only comparison. At embed, native is identical to literal-name "
            "embedding replacement within the identity tolerance because the target is the "
            "receiver's embedding row. Its accuracy is recorded and non-blocking; text and "
            "block-0 native accuracy are checked for every seed and regime before fitting. Raw "
            "embedding replacement is the literal/text check; no norm rescaling is applied. "
            "Relative reconstruction "
            "error is Frobenius residual / target norm; cosine is mean rowwise cosine. Centred "
            "R2 and cosine use the outer training target mean, including for mean-only. "
            "Mean-only R2 = 0 by construction, not an empirical result. "
            "Zero centred target norm gives undefined R2 (null); zero-vector cosine is zero. "
            "Scale diagnostics use population standard deviations on outer training rows. "
            "Inner validation (names for held_out_names, templates for seen_names) minimizes RMS "
            "fold uncentred relative error unless RMS fold centred relative error changes "
            "the argmin, in which case the centred argmin is selected and the criterion recorded. "
            "Centred error uses the inner training target mean; it is undefined (null) if any "
            "validation fold has zero centred target norm. Lambda = alpha * trace(Xc^T Xc) / d "
            "is computed from each corresponding training partition. "
            "Both reconstruction and game selection are reported per cell. Legacy cell fit and "
            "game fields are relative paths to the reconstruction selection data. "
            "Game selection maximizes mean intact "
            "logp_correct pooled over inner validation rows, with ties resolved by smaller alpha. "
            "The inner game uses full rank and alpha in "
            f"{{{', '.join(str(a).removesuffix('.0') for a in config.game_alphas)}}}; "
            "rank 8 reuses that alpha. "
            "Each inner game uses the validation names and templates of that partition, with "
            "candidates drawn only from its validation names. The correct label is (n + j) mod 4 "
            "for name index n and within-fold template index j. Labels are not exactly balanced "
            "in seen_names inner folds. The same rows and labels are used for every alpha, "
            "so this imbalance does not affect the comparability of their ranking. "
            "No donor interventions are scored "
            "in the intact-only inner criterion. Outer test names in held_out_names and the four "
            "outer game templates in both regimes are excluded from inner selection. "
            "The test alpha sweep is omitted to bound forwards. Norm diagnostics compare the "
            "intact graft vectors with native target vectors in graft dtype on the same outer "
            "test rows. The norm ratio is the ratio of mean rowwise L2 norms. "
            "final_token indexes the final token of the rendered sender chat prompt including "
            "the assistant generation prompt. The paired contrast averages "
            "four derangements per recipient before clustering by name. They are distinct shifts "
            "of one random order within each fold, not independent. Donor-follow for these has few "
            "eligible rows; deranged_in_candidates draws one donor from the three distractors "
            "on every row. Donor-follow rates for no_message use the same recipient rows and "
            "eligible donor positions as the corresponding deranged condition. Shared controls "
            "are stored in each seed's regime report, keyed by target_layer; cells refer to them "
            "via shared_controls_ref. Forward time measures synchronized model forwards; "
            "fit time includes inner selection tokenization, fit, rank projections and "
            "reconstruction diagnostics, excluding measured model forward time. "
            "Logp is conditional on the four label logits (natural logarithm)."
        ),
        "labels": episodes.LABELS,
        "templates": config.templates,
        "sites": config.sites,
        "site_definitions": {
            "final_token": (
                "Sender hidden[:, -1] at the last token of the source-only rendered chat "
                "prompt with add_generation_prompt=True (assistant generation prompt)."
            ),
            "name_last_token": (
                "Sender hidden[batch.rows, batch.slots] at the last token of the source "
                "name span, verified to be one leading-space token by locate()."
            ),
        },
        "sender_layers": config.sender_layers,
        "target_layers": config.target_layers,
        "reconstruction_ranks": config.ranks,
        "game_ranks": config.game_ranks,
        "selection_modes": SELECTION_MODES,
        "game_alpha_grid": config.game_alphas,
        "alpha_grid": config.alphas,
        "game_templates_per_name": N_LABELS,
        "derangements": K,
        "deranged_in_candidates_k": 1,
        "expected_control_floor": 0.25,
        "native_accuracy_threshold": 0.95,
        "native_accuracy_threshold_layers": [0],
        "text_accuracy_threshold": 0.95,
        "layer_convention": "zero-based raw block output",
    }
    start = time.perf_counter()
    count = 0
    forward_seconds = 0.0
    forward_start = 0.0

    def synchronize():
        if receiver.device.type == "cuda":
            torch.cuda.synchronize(receiver.device)
        elif receiver.device.type == "mps":
            torch.mps.synchronize()

    def begin_forward(_module, _args):
        nonlocal count, forward_start
        count += 1
        synchronize()
        forward_start = time.perf_counter()

    def end_forward(_module, _args, _output):
        nonlocal forward_seconds
        synchronize()
        forward_seconds += time.perf_counter() - forward_start

    handles = []
    step = "tokenizer"
    try:
        fingerprints = {
            "sender": fingerprint(config.sender),
            "receiver": fingerprint(config.receiver),
        }
        result["tokenizer_sha256"] = fingerprints
        if fingerprints["sender"] != fingerprints["receiver"]:
            raise RuntimeError("Tokenizer fingerprints differ")
        if sender.tokenizer.get_vocab() != receiver.tokenizer.get_vocab():
            raise RuntimeError("Tokenizer vocabularies differ")
        eligible = filter_names(sender.tokenizer)
        if filter_names(receiver.tokenizer) != eligible:
            raise RuntimeError("Eligible name tokens differ between models")
        result["eligible_name_tokens"] = eligible
        names = list(eligible)[:MIN_NAMES] if config.smoke else list(eligible)
        result["names"] = names
        result["models"] = {
            "receiver": vocab.model_metadata(receiver),
            "sender": vocab.model_metadata(sender),
        }
        sender_width = result["models"]["sender"]["width"]
        receiver_width = result["models"]["receiver"]["width"]
        result["map_weight_parameters"] = {
            "includes_bias": False,
            "includes_x_mean": False,
            "by_rank": {
                str(rank): sender_width * receiver_width
                if rank == "full"
                else min(rank, sender_width, receiver_width) * (sender_width + receiver_width)
                for rank in config.ranks
            },
        }
        plan = planned_forwards(config, len(names), len(receiver.blocks))
        result["planned_batched_forwards"] = plan
        print(
            f"Planned batched forwards: {plan['total']} "
            f"({len(names)} names; {plan['per_seed']} per seed)",
            flush=True,
        )
        step = "ridge_solver"
        solver = solver_check(receiver.device)
        result["checks"][step] = {"relative_tolerance": SOLVER_TOL, **solver}
        if any(not math.isfinite(error) or error > SOLVER_TOL for error in solver.values()):
            raise RuntimeError(f"Ridge planted-map recovery failed: {solver}")
        for model in (receiver.model, sender.model):
            handles.append(model.register_forward_pre_hook(begin_forward))
            handles.append(model.register_forward_hook(end_forward))
        step = "graft_suite"
        check_graft_suite(receiver, names, result["checks"])
        step = "capture_pairs"
        x_cache, y_cache = capture_pairs(config, receiver, sender, names, result["checks"])
        result["tokenization_audit"] = result["checks"].pop("tokenization_audit")
        result["shared_batched_forwards"] = count
        result["shared_forward_wall_time_seconds"] = forward_seconds
        result["shared_wall_time_seconds"] = time.perf_counter() - start
        if count != plan["shared_capture"] + plan["shared_graft_checks"]:
            raise RuntimeError(f"Shared forward count differs from plan: {count}")
        rows_context = (
            gzip.open(config.rows_out, "xt", encoding="utf-8")
            if config.rows_out
            else nullcontext(None)
        )
        with rows_context as output:
            result["rows_partial"] = output is not None
            prepared = {}
            for seed in config.seeds:
                seed_start, seed_count = time.perf_counter(), count
                seed_forward_start = forward_seconds
                rng = np.random.default_rng(seed)
                splits = make_splits(len(names), len(config.templates), rng)
                report = {
                    "seed": seed,
                    "game_templates": splits[REGIMES[1]][0].test_templates,
                    "regimes": {},
                }
                result["in_progress"] = report
                games, permutations = {}, {}
                for regime_index, regime in enumerate(REGIMES):
                    step = f"seed {seed} {regime} shared controls"
                    regime_report = {
                        "splits": [split_report(s, names) for s in splits[regime]],
                        "checks": {},
                        "cells": [],
                    }
                    report["regimes"][regime] = regime_report
                    game = prepare_game(
                        config,
                        receiver,
                        names,
                        eligible,
                        splits[regime],
                        y_cache,
                        rng,
                        regime_report["checks"],
                    )
                    games[regime] = game
                    result["native_accuracy_by_seed"].append({
                        "seed": seed,
                        "regime": regime,
                        **regime_report["checks"]["native_accuracy"],
                    })
                    # Match the unfiltered capture order: ascending layers, name
                    # site before final site. Smoke normally captures only layer
                    # 23; its extra layers use a separate stream so filters do
                    # not change the original smoke draws.
                    extra_rng = np.random.default_rng([seed, 2, regime_index])
                    all_permutations = {
                        (site, layer): training_derangements(
                            splits[regime], extra_rng if config.smoke and layer != 23 else rng
                        )
                        for layer in SENDER_LAYERS
                        for site in ("name_last_token", "final_token")
                    }
                    permutations[regime] = {key: all_permutations[key] for key in x_cache}
                    baseline = game.controls["no_message"]
                    common = {
                        key: summarize(logits, baseline, game.rows)
                        for key, logits in game.controls.items()
                    }
                    regime_report["shared_controls"] = {
                        str(target): {
                            **common,
                            "native": summarize(game.native[target], baseline, game.rows),
                            "mean_only": summarize(game.mean_only[target], baseline, game.rows),
                        }
                        for target in config.control_layers
                    }
                report.update(
                    wall_time_seconds=time.perf_counter() - seed_start,
                    forward_wall_time_seconds=forward_seconds - seed_forward_start,
                    batched_forwards=count - seed_count,
                    fit_wall_time_seconds=0.0,
                )
                prepared[seed] = (splits, report, games, permutations)
            for seed in config.seeds:
                seed_start, seed_count = time.perf_counter(), count
                seed_forward_start = forward_seconds
                splits, report, games, permutations = prepared.pop(seed)
                result["in_progress"] = report
                positive_controls = {}
                for regime_index, regime in enumerate(REGIMES):
                    step = f"seed {seed} {regime} cells"
                    regime_report = report["regimes"][regime]
                    game = games[regime]
                    write_shared_rows(
                        output, {"seed": seed, "regime": regime}, game, splits[regime]
                    )
                    fit_start = time.perf_counter()
                    inner_rng = np.random.default_rng([seed, 1, regime_index])
                    inner_games = [
                        prepare_inner_games(config, receiver, names, split, inner_rng)
                        for split in splits[regime]
                    ]
                    report["fit_wall_time_seconds"] += time.perf_counter() - fit_start
                    targets = {target: y_cache[target] for target in config.target_layers}
                    test_idx = torch.tensor(
                        [i // N_LABELS * len(config.templates) + row.template
                         for i, row in enumerate(game.rows)],
                        device=receiver.device,
                    )
                    for cell_index, ((site, layer), x) in enumerate(x_cache.items()):
                        cell_count = count
                        cells = {}
                        for target in config.target_layers:
                            context = {
                                "seed": seed,
                                "regime": regime,
                                "site": site,
                                "sender_layer": layer,
                                "target_layer": target,
                            }
                            cell = {
                                **context, "shared_controls_ref": str(target),
                                "selection_modes": {},
                            }
                            regime_report["cells"].append(cell)
                            cells[target] = cell
                        for mode in SELECTION_MODES:
                            synchronize()
                            fit_start = time.perf_counter()
                            fit_forward_start = forward_seconds
                            records, predictions, shuffled = fit_source(
                                config, x, targets, splits[regime], len(names),
                                permutations[regime][site, layer],
                                receiver=receiver,
                                inner_games=inner_games if mode == "game" else None,
                            )
                            synchronize()
                            report["fit_wall_time_seconds"] += (
                                time.perf_counter() - fit_start
                                - (forward_seconds - fit_forward_start)
                            )
                            for target, cell in cells.items():
                                mode_report = {"game": {}}
                                if regime == "held_out_names":
                                    mode_report["held_out_name_folds"] = records[target]
                                else:
                                    mode_report["seen_names_fit"] = {
                                        key: value for key, value in records[target][0].items()
                                        if key != "fold"
                                    }
                                cell["selection_modes"][mode] = mode_report
                                if mode == "reconstruction":
                                    for key in mode_report:
                                        cell[key] = f"selection_modes.reconstruction.{key}"
                                context = {
                                    "seed": seed,
                                    "regime": regime,
                                    "site": site,
                                    "sender_layer": layer,
                                    "target_layer": target,
                                    "selection_mode": mode,
                                }
                                for rank in config.game_ranks:
                                    vectors = predictions[(target, rank)]
                                    scored = score_cell(
                                        receiver, game, target, vectors, shuffled[(target, rank)],
                                        {**context, "rank": str(rank)}, output,
                                    )
                                    dtype = receiver.model.get_input_embeddings().weight.dtype
                                    scored["norm_diagnostics"] = norm_diagnostics(
                                        vectors.to(dtype), targets[target][test_idx].to(dtype)
                                    )
                                    mode_report["game"][str(rank)] = scored
                                    if (
                                        mode == "reconstruction"
                                        and regime == "seen_names"
                                        and site == "name_last_token"
                                        and target == "embed"
                                        and rank == "full"
                                    ):
                                        accuracy = scored["conditions"]["intact"]["accuracy"]
                                        positive_controls[str(layer)] = {
                                            "seed": seed,
                                            "accuracy": accuracy,
                                            "holds": accuracy >= 0.9,
                                        }
                        if seed == config.seeds[0] and cell_index == 0:
                            expected = sum(
                                planned_cell_forwards(config, len(names), splits[regime])
                            )
                            actual = count - cell_count
                            if actual != expected:
                                raise RuntimeError(
                                    f"First cell forward count differs from plan in {regime}: "
                                    f"{actual} != {expected}"
                                )
                elapsed = report["wall_time_seconds"] + time.perf_counter() - seed_start
                forwards = report["batched_forwards"] + count - seed_count
                forward_elapsed = (
                    report["forward_wall_time_seconds"] + forward_seconds - seed_forward_start
                )
                report.update(
                    wall_time_seconds=elapsed,
                    forward_wall_time_seconds=forward_elapsed,
                    batched_forwards=forwards,
                    batched_forwards_per_second=forwards / forward_elapsed,
                )
                if forwards != plan["per_seed"]:
                    raise RuntimeError(f"Seed forward count differs from plan: {forwards}")
                print(
                    f"Seed {seed}: {forwards} batched forwards, {forwards / forward_elapsed:.3f}/s",
                    flush=True,
                )
                if output:
                    output.write(json.dumps({"seed_complete": seed}) + "\n")
                    output.flush()
                result["per_seed"].append(report)
                result["completed_seeds"].append(seed)
                for layer, positive_control in positive_controls.items():
                    result["x_positive_control_by_sender_block"][layer].append(positive_control)
                del result["in_progress"]
                write_partial(config.out, result)
        result["rows_partial"] = False
        if (
            "name_last_token" in config.sites
            and "embed" in config.target_layers
            and "full" in config.game_ranks
        ):
            result["x_positive_control"] = all(
                len(values) == len(config.seeds) and all(value["holds"] for value in values)
                for values in result["x_positive_control_by_sender_block"].values()
            )
        if count != plan["total"]:
            raise RuntimeError(f"Total forward count differs from plan: {count}")
        result["batched_forwards"] = count
        result["wall_time_seconds"] = time.perf_counter() - start
        result["complete"] = True
    except (Exception, KeyboardInterrupt) as exc:
        result["failure"] = {"step": step, "error": str(exc), "batched_forwards": count}
        write_partial(config.out, result)
        raise
    finally:
        for handle in handles:
            handle.remove()
    return result


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows-out")
    parser.add_argument("--game-alphas", type=float, nargs="+", default=GAME_ALPHAS)
    for option, dest, choices in (
        ("sender-layers", "sender_layer_filter", SENDER_LAYERS),
        ("target-layers", "target_layer_filter", TARGET_LAYERS),
        ("sites", "sites", vocab.SITES),
        ("game-ranks", "game_ranks", GAME_RANKS),
    ):
        parser.add_argument(f"--{option}", dest=dest, nargs="+", help=f"Choices: {choices}")
    args = vars(parser.parse_args(argv))
    for key in ("sender_layer_filter", "target_layer_filter", "sites", "game_ranks"):
        values = args[key]
        if values is None:
            del args[key]
        else:
            args[key] = tuple(
                int(value) if value.isdecimal() else value
                for group in values for value in group.split(",")
            )
    args["seeds"] = tuple(args["seeds"] or ((0,) if args["smoke"] else (0, 1, 2, 3, 4)))
    args["game_alphas"] = tuple(sorted(args["game_alphas"]))
    config = Config(**args)
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    require_new_outputs(config)
    receiver = HFBackend(config.receiver, config.receiver_rev, config.device)
    sender = HFBackend(config.sender, config.sender_rev, config.device)
    vocab.write_final(config.out, run_ridge_bridge(config, receiver, sender))


if __name__ == "__main__":
    main()
