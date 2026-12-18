"""Receiver-only, name-position self-grafts with rotation-balanced controls."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .episodes import (
    LABELS,
    NAMES,
    TEMPLATES,
    Episode,
    derange_targets,
    generate_episodes,
    stage_rng,
)
from .graft import (
    IDENTITY_ATOL,
    MODES,
    Forward,
    ForwardResult,
    PreparedBatch,
    _hidden,
    check_forward,
    check_layers,
)
from .hf_backend import HFBackend
from .stage0 import Config as Stage0Config
from .stage0 import PredictionCounts, batches, layer_grid, receiver_checks, write_partial

FILLER = "someone"
ALPHAS = tuple(i / 10 for i in range(11))
DOSE_VARIANTS = ("direct", "renormalized", "absent_decoy")
RELATIVE_ATOL = 1e-4
Cell = tuple[int, int, str]


@dataclass(frozen=True)
class Prompt:
    content: str
    word: str
    start: int


def named_prompt(episode: Episode, word: str) -> Prompt:
    template = TEMPLATES[episode.template]
    return Prompt(
        f"{template.format(name=word)}\n{episode.question}", word, template.index("{name}")
    )


def rotated_episodes(episodes: Sequence[Episode]) -> list[Episode]:
    """Rotation-major order: each contiguous group contains every episode."""
    return [
        replace(e, candidates=e.candidates[r:] + e.candidates[:r])
        for r in range(len(LABELS))
        for e in episodes
    ]


@dataclass(frozen=True)
class PositionBatch(PreparedBatch):
    positions: Tensor
    examples: list[dict[str, Any]]
    input_ids: Tensor
    attention_mask: Tensor

    @property
    def span_lengths(self) -> list[int]:
        return [len(example["token_span"]) for example in self.examples]


class NameposBackend(HFBackend):
    def prepare_positioned(self, rows: Sequence[Prompt]) -> PositionBatch:
        prompts = [self.render(row.content) for row in rows]
        batch = self.tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids, mask, offsets = (
            batch[key] for key in ("input_ids", "attention_mask", "offset_mapping")
        )
        if (
            ids.ndim != 2
            or ids.shape != mask.shape
            or ids.shape[0] != len(rows)
            or ids.shape[1] == 0
            or offsets.shape != (*ids.shape, 2)
        ):
            raise ValueError("Invalid padded tokenization or offset mapping")
        if (
            not torch.all((mask == 0) | (mask == 1))
            or not torch.all(mask[:, -1] == 1)
            or not torch.all(mask[:, 1:] >= mask[:, :-1])
        ):
            raise ValueError("Expected binary left-padding mask with real final tokens")
        examples = []
        for i, (prompt, row) in enumerate(zip(prompts, rows, strict=True)):
            content_start = prompt.find(row.content)
            if content_start < 0 or prompt.find(row.content, content_start + 1) >= 0:
                raise ValueError("Cannot uniquely locate content in rendered prompt")
            start = content_start + row.start
            end = start + len(row.word)
            if prompt[start:end] != row.word:
                raise ValueError("Rendered word span does not match expected text")
            span = [
                j
                for j, (a, b) in enumerate(offsets[i].tolist())
                if mask[i, j] and a < end and b > start and a < b
            ]
            if not span or span != list(range(span[0], span[-1] + 1)):
                raise ValueError(f"Cannot locate contiguous token span for {row.word}")
            covered = {c for j in span for c in range(*offsets[i, j].tolist())}
            if not set(range(start, end)) <= covered or span[-1] >= ids.shape[1] - 1:
                raise ValueError(f"Incomplete or final-position span for {row.word}")
            candidate_start = content_start + row.content.index("\nA. ") + 1
            candidate_tokens = [
                j
                for j, (a, b) in enumerate(offsets[i].tolist())
                if mask[i, j] and a <= candidate_start < b
            ]
            if not candidate_tokens or span[-1] >= candidate_tokens[0]:
                raise ValueError("Name/filler position must precede the first candidate line")
            decoded = self.tokenizer.decode(
                ids[i, span].tolist(), clean_up_tokenization_spaces=False
            )
            if decoded.strip() != row.word:
                raise ValueError(f"Decoded span {decoded!r} does not match {row.word!r}")
            examples.append(
                {
                    "rendered": prompt,
                    "word": row.word,
                    "decoded_span": decoded,
                    "token_span": span,
                    "position": span[-1],
                    "first_candidate_position": candidate_tokens[0],
                    "sequence_length": ids.shape[1],
                    "character_span": [start, end],
                }
            )

        inputs, mask = ids.to(self.device), mask.to(self.device)
        position_ids = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
        positions = torch.tensor([e["position"] for e in examples], device=self.device)

        def forward(output_hidden_states: bool) -> Any:
            return self.model(
                input_ids=inputs,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
                output_hidden_states=output_hidden_states,
                **self.last_logits_kwargs,
            )

        @torch.no_grad()
        def run() -> ForwardResult:
            final = forward(False).logits[:, -1, :]
            labels = final[:, list(self.label_ids)]
            result = ForwardResult(labels, (labels.logsumexp(-1) - final.logsumexp(-1)).exp())
            check_forward(result)
            return result

        @torch.no_grad()
        def hidden_states() -> Sequence[Tensor]:
            states = forward(True).hidden_states
            if states is None:
                raise RuntimeError("Model did not return requested hidden states")
            return states

        return PositionBatch(run, hidden_states, positions, examples, ids, batch["attention_mask"])


def row_indices(hidden: Tensor, positions: Tensor) -> Tensor:
    if (
        positions.shape != (hidden.shape[0],)
        or positions.dtype != torch.long
        or positions.device != hidden.device
        or torch.any(positions < 0)
        or torch.any(positions >= hidden.shape[1])
    ):
        raise ValueError("Invalid per-row positions for block output")
    return torch.arange(hidden.shape[0], device=hidden.device)


@torch.no_grad()
def capture_positions(
    blocks: Sequence[nn.Module],
    run: Forward,
    positions: Tensor,
    layers: Sequence[int],
) -> tuple[ForwardResult, dict[int, Tensor]]:
    states: dict[int, Tensor] = {}
    handles = []

    def capture(layer: int) -> Callable:
        def hook(_module: nn.Module, _args: tuple, output: object) -> None:
            if layer in states:
                raise RuntimeError(f"Block {layer} executed more than once")
            hidden = _hidden(output)
            state = hidden[row_indices(hidden, positions), positions].detach().clone()
            if not torch.isfinite(state).all():
                raise ValueError("Non-finite captured state")
            states[layer] = state

        return hook

    if (
        not layers
        or len(set(layers)) != len(layers)
        or not all(0 <= k < len(blocks) for k in layers)
    ):
        raise ValueError("Expected distinct valid capture layers")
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
    if result.label_logits.shape[0] != len(positions):
        raise ValueError("Captured state and logits row counts differ")
    return result, states


@torch.no_grad()
def graft_positions(
    blocks: Sequence[nn.Module],
    run: Forward,
    positions: Tensor,
    layer: int,
    vector: Tensor,
    mode: str,
) -> ForwardResult:
    if mode not in MODES or not 0 <= layer < len(blocks):
        raise ValueError("Invalid graft mode or layer")
    calls = 0

    def hook(_module: nn.Module, _args: tuple, output: object) -> Tensor | tuple:
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError(f"Block {layer} executed more than once")
        hidden = _hidden(output)
        rows = row_indices(hidden, positions)
        current = hidden[rows, positions]
        if (
            vector.shape != current.shape
            or vector.device != current.device
            or vector.dtype != current.dtype
        ):
            raise ValueError("Graft vector must match position shape, device and dtype")
        if not torch.isfinite(vector).all() or not torch.isfinite(current).all():
            raise ValueError("Non-finite graft state")
        replacement = vector
        if mode == "add_norm":
            norm = vector.norm(dim=-1, keepdim=True)
            if not torch.isfinite(norm).all() or torch.any(norm == 0):
                raise ValueError("Norm-matched addition requires a finite nonzero source norm")
            replacement = current + current.norm(dim=-1, keepdim=True) * (vector / norm)
        if not torch.isfinite(replacement).all():
            raise ValueError("Non-finite graft result")
        modified = hidden.clone()
        modified[rows, positions] = replacement
        return (modified, *output[1:]) if isinstance(output, tuple) else modified

    handle = blocks[layer].register_forward_hook(hook)
    try:
        result = run()
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError(f"Block {layer} did not execute")
    check_forward(result)
    if result.label_logits.shape[0] != len(positions):
        raise ValueError("Graft and logits row counts differ")
    return result


def logits_change(before: Tensor, after: Tensor) -> float:
    if before.shape != after.shape or not torch.isfinite(after).all():
        raise RuntimeError("Invalid graft comparison logits")
    return float((before - after).abs().max())


def compare_rows(reference: Tensor, actual: Tensor) -> float:
    """Maximum rowwise relative L2 error, including exact equality at zero norm."""
    if (
        reference.shape != actual.shape
        or reference.device != actual.device
        or reference.dtype != actual.dtype
        or not torch.isfinite(reference).all()
        or not torch.isfinite(actual).all()
    ):
        raise ValueError("Invalid state comparison")
    norm = reference.double().norm(dim=-1)
    delta = (actual.double() - reference.double()).norm(dim=-1)
    if torch.any((norm == 0) & (delta != 0)):
        raise RuntimeError("Nonzero error against a zero-norm reference")
    error = delta / torch.where(norm == 0, torch.ones_like(norm), norm)
    return float(error.max())


def matching_rows(source: PositionBatch, carrier: PositionBatch, *, single: bool) -> Tensor:
    """Verify token-level premises before comparing cross-prompt interventions."""
    eligible = []
    for i, (n, m) in enumerate(zip(source.span_lengths, carrier.span_lengths, strict=True)):
        if n != m or (single and n != 1):
            continue
        s = source.input_ids[i, source.attention_mask[i].bool()].tolist()
        c = carrier.input_ids[i, carrier.attention_mask[i].bool()].tolist()
        sp = int(source.positions[i]) - int((source.attention_mask[i] == 0).sum())
        cp = int(carrier.positions[i]) - int((carrier.attention_mask[i] == 0).sum())
        # Earlier subtokens need to match for output-state propagation. Single-token
        # swaps additionally require the entire remainder of the prompt to match.
        if sp != cp or sp < 1 or s[:sp] != c[:cp]:
            if n == 1:
                raise RuntimeError("Single-token swap has a mismatched prefix")
            continue
        if single and s[sp + 1 :] != c[cp + 1 :]:
            raise RuntimeError("Single-token swap would not reproduce source tokenization")
        eligible.append(i)
    if not eligible:
        kind = "single-token" if single else "equal-span, matching-prefix"
        raise RuntimeError(f"No {kind} rows in the position check batch")
    return torch.tensor(eligible, device=carrier.positions.device, dtype=torch.long)


def block_input(args: tuple, kwargs: dict) -> Tensor:
    return _hidden(args[0] if args else kwargs.get("hidden_states"))


@torch.no_grad()
def capture_embedding(block: nn.Module, source: PositionBatch) -> Tensor:
    state = None

    def hook(_module: nn.Module, args: tuple, kwargs: dict) -> None:
        nonlocal state
        if state is not None:
            raise RuntimeError("Block 0 input captured more than once")
        hidden = block_input(args, kwargs)
        state = hidden[row_indices(hidden, source.positions), source.positions].detach().clone()
        if not torch.isfinite(state).all():
            raise ValueError("Non-finite embedding state")

    handle = block.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        check_forward(source.run())
    finally:
        handle.remove()
    if state is None:
        raise RuntimeError("Block 0 input was not captured")
    return state


@torch.no_grad()
def graft_embedding(
    block: nn.Module, carrier: PositionBatch, positions: Tensor, vector: Tensor, eligible: Tensor
) -> ForwardResult:
    calls = 0

    def hook(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError("Block 0 input graft executed more than once")
        hidden = block_input(args, kwargs)
        rows = row_indices(hidden, positions)[eligible]
        current = hidden[rows, positions[eligible]]
        if (
            vector.shape != current.shape
            or vector.device != current.device
            or vector.dtype != current.dtype
            or not torch.isfinite(vector).all()
            or not torch.isfinite(current).all()
        ):
            raise ValueError("Invalid embedding graft vector")
        modified = hidden.clone()
        modified[rows, positions[eligible]] = vector
        if args:
            return (modified, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": modified}

    handle = block.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        result = carrier.run()
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError("Block 0 input graft did not execute")
    check_forward(result)
    return result


def embedding_check(
    block: nn.Module, source: PositionBatch, carrier: PositionBatch, baseline: Tensor
) -> dict[str, Any]:
    eligible = matching_rows(source, carrier, single=True)
    vectors = capture_embedding(block, source)[eligible]
    errors = []
    for offset in (0, -1):
        result = graft_embedding(block, carrier, carrier.positions + offset, vectors, eligible)
        errors.append(logits_change(baseline[eligible], result.label_logits[eligible]))
    if errors[0] > IDENTITY_ATOL or errors[1] <= IDENTITY_ATOL:
        raise RuntimeError(f"Embedding swap check failed: correct/earlier errors {errors}")
    return {"rows": len(eligible), "max_abs_error": errors[0], "earlier_max_abs_error": errors[1]}


def propagation_pairs(n_layers: int) -> list[tuple[int, int]]:
    return [(0, 1), (n_layers // 2, n_layers - 1)]


def propagation_check(
    blocks: Sequence[nn.Module],
    source: PositionBatch,
    carrier: PositionBatch,
    states: dict[int, Tensor],
) -> list[dict[str, Any]]:
    eligible = matching_rows(source, carrier, single=False)
    checks = []
    for j, later in propagation_pairs(len(blocks)):
        errors = []
        for offset in (0, -1):

            def run(offset: int = offset, j: int = j) -> ForwardResult:
                return graft_positions(
                    blocks, carrier.run, carrier.positions + offset, j, states[j], "replace"
                )

            _, captured = capture_positions(blocks, run, carrier.positions, [later])
            errors.append(compare_rows(states[later][eligible], captured[later][eligible]))
        if errors[0] > RELATIVE_ATOL or errors[1] <= RELATIVE_ATOL:
            raise RuntimeError(f"Propagation check failed at {j}->{later}: {errors}")
        checks.append(
            {
                "target_layer": j,
                "later_layer": later,
                "rows": len(eligible),
                "max_relative_error": errors[0],
                "earlier_max_relative_error": errors[1],
            }
        )
    return checks


def structural_null_check(
    blocks: Sequence[nn.Module], carrier: PositionBatch, baseline: Tensor, last_state: Tensor
) -> dict[str, Any]:
    layer = len(blocks) - 1
    zero = torch.zeros_like(last_state)
    last_positions = torch.full_like(carrier.positions, carrier.input_ids.shape[1] - 1)
    errors = [
        logits_change(
            baseline,
            graft_positions(blocks, carrier.run, positions, layer, zero, "replace").label_logits,
        )
        for positions in (carrier.positions, last_positions)
    ]
    if errors[0] > IDENTITY_ATOL or errors[1] <= IDENTITY_ATOL:
        raise RuntimeError(f"Structural null check failed: filler/final errors {errors}")
    return {
        "source_layer": layer,
        "target_layer": layer,
        "max_abs_change": errors[0],
        "final_position_max_abs_change": errors[1],
    }


@torch.no_grad()
def position_checks(
    blocks: Sequence[nn.Module],
    source: PositionBatch,
    carrier: PositionBatch,
    source_layers: Sequence[int],
) -> tuple[dict[str, Any], ForwardResult, dict[int, Tensor]]:
    if len(blocks) < 3:
        raise ValueError("Position checks require at least three decoder blocks")
    layers = check_layers(len(blocks))
    reference_layers = (0, len(blocks) - 2)
    propagation_layers = {k for pair in propagation_pairs(len(blocks)) for k in pair}
    baseline = source.run()
    _, states = capture_positions(
        blocks,
        source.run,
        source.positions,
        sorted(set(layers) | set(reference_layers) | propagation_layers | set(source_layers)),
    )
    identity = {}
    for layer in layers:
        result = graft_positions(
            blocks, source.run, source.positions, layer, states[layer], "replace"
        )
        identity[layer] = logits_change(baseline.label_logits, result.label_logits)
        if identity[layer] > IDENTITY_ATOL:
            raise RuntimeError(
                f"Name-position identity graft failed at block {layer}: {identity[layer]}"
            )
    hidden = source.hidden_states()
    if len(hidden) != len(blocks) + 1:
        raise RuntimeError("Unexpected number of model hidden states")
    consistency = {}
    for layer in reference_layers:
        state = _hidden(hidden[layer + 1])
        reference = state[row_indices(state, source.positions), source.positions]
        captured = states[layer]
        if (
            reference.shape != captured.shape
            or reference.device != captured.device
            or reference.dtype != captured.dtype
            or not torch.isfinite(reference).all()
        ):
            raise RuntimeError("Invalid name-position hidden-state reference")
        error = float((reference - captured).abs().max())
        if error > IDENTITY_ATOL:
            raise RuntimeError(
                f"Name-position capture consistency failed at block {layer}: {error}"
            )
        consistency[layer] = error
    del hidden
    carrier_baseline, carrier_states = capture_positions(
        blocks, carrier.run, carrier.positions, [0, len(blocks) - 1]
    )
    zero = graft_positions(
        blocks, carrier.run, carrier.positions, 0, torch.zeros_like(carrier_states[0]), "replace"
    )
    change = logits_change(carrier_baseline.label_logits, zero.label_logits)
    if change <= IDENTITY_ATOL:
        raise RuntimeError("Zero-vector filler graft did not change label logits above tolerance")
    checks = {
        "identity_errors": identity,
        "capture_errors": consistency,
        "zero_graft_layer": 0,
        "zero_graft_change": change,
        "embedding_swap": embedding_check(blocks[0], source, carrier, baseline.label_logits),
        "propagation": propagation_check(blocks, source, carrier, states),
        "structural_null": structural_null_check(
            blocks, carrier, carrier_baseline.label_logits, carrier_states[len(blocks) - 1]
        ),
    }
    return checks, baseline, {k: states[k] for k in source_layers}


def check_rotation_states(
    reference: dict[int, Tensor], actual: dict[int, Tensor]
) -> dict[int, float]:
    if set(reference) != set(actual):
        raise RuntimeError("Rotation capture layers differ")
    errors = {k: compare_rows(reference[k], actual[k]) for k in reference}
    if max(errors.values()) > RELATIVE_ATOL:
        raise RuntimeError(f"Source rotation invariance failed: {errors}")
    return errors


def derange_within_template(episodes: list[Episode], rng: np.random.Generator) -> list[int]:
    permutation = [-1] * len(episodes)
    for template in sorted({e.template for e in episodes}):
        indices = [i for i, e in enumerate(episodes) if e.template == template]
        try:
            donors = derange_targets([episodes[i] for i in indices], rng)
        except ValueError as exc:
            raise ValueError(f"Template {template}: target derangement impossible") from exc
        for i, donor in zip(indices, donors, strict=True):
            permutation[i] = indices[donor]
    return permutation


def random_matched(vectors: Tensor, generator: torch.Generator) -> Tensor:
    random = torch.randn(
        vectors.shape, dtype=vectors.dtype, generator=generator, device=vectors.device
    )
    norms = random.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or torch.any(norms == 0):
        raise ValueError("Invalid Gaussian vector norm")
    result = random / norms * vectors.norm(dim=-1, keepdim=True)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid norm-matched Gaussian vector")
    return result


def grid(n_layers: int, stride: int) -> list[Cell]:
    coarse = layer_grid(n_layers, 8)
    pairs = {(k, k) for k in layer_grid(n_layers, stride)} | {
        (k, j) for k in coarse for j in coarse
    }
    return [(k, j, mode) for k, j in sorted(pairs) if j < n_layers - 1 for mode in MODES]


def default_dose_cells(n_layers: int, stride: int) -> list[Cell]:
    first = layer_grid(n_layers, stride)[1]
    return [(k, k, "replace") for k in sorted({first, n_layers // 2}) if k < n_layers - 1]


@dataclass
class RotationCounts:
    pooled: PredictionCounts = field(default_factory=PredictionCounts)
    rotations: list[PredictionCounts] = field(
        default_factory=lambda: [PredictionCounts() for _ in LABELS]
    )

    def add(
        self,
        result: ForwardResult,
        rows: Sequence[Episode],
        rotations: Sequence[int],
        source_targets: Sequence[str] | None = None,
    ) -> None:
        if len(rows) != len(rotations) or any(not 0 <= r < len(LABELS) for r in rotations):
            raise ValueError("Invalid rotation indices")
        self.pooled.add(result, rows, source_targets)
        for r, counts in enumerate(self.rotations):
            indices = [i for i, rotation in enumerate(rotations) if rotation == r]
            if indices:
                subset = ForwardResult(result.label_logits[indices], result.label_mass[indices])
                targets = None if source_targets is None else [source_targets[i] for i in indices]
                counts.add(subset, [rows[i] for i in indices], targets)

    def summary(self, n: int, deranged: bool = False) -> dict[str, Any]:
        def summarize(counts: PredictionCounts, total: int) -> dict[str, Any]:
            result = {
                "correct": counts.correct,
                "total": counts.total,
                **counts.diagnostics("a", total),
            }
            if deranged:
                result.update(counts.diagnostics("b", total))
            return result

        return {
            **summarize(self.pooled, n * len(LABELS)),
            "per_rotation": [
                {"rotation": r, **summarize(counts, n)} for r, counts in enumerate(self.rotations)
            ],
        }


@dataclass
class DoseCounts:
    total: int = 0
    margin_sum: float = 0.0
    target_chosen: int = 0
    decoy_chosen: int = 0

    def add(
        self, result: ForwardResult, rows: Sequence[Episode], decoys: Sequence[str], absent: bool
    ) -> None:
        check_forward(result)
        logits = result.label_logits
        if len(rows) != len(decoys) or len(rows) != len(logits):
            raise ValueError("Dose rows do not match logits")
        target = torch.tensor([row.correct_label for row in rows], device=logits.device)
        indices = torch.arange(len(rows), device=logits.device)
        predicted = logits.argmax(-1)
        target_logits = logits[indices, target]
        if absent:
            if any(name in row.candidates for row, name in zip(rows, decoys, strict=True)):
                raise ValueError("Absent decoy is a candidate")
            margin = target_logits - (logits.sum(-1) - target_logits) / 3
        else:
            decoy = torch.tensor(
                [row.candidates.index(name) for row, name in zip(rows, decoys, strict=True)],
                device=logits.device,
            )
            if torch.any(target == decoy):
                raise ValueError("Dose decoy must differ from target")
            margin = target_logits - logits[indices, decoy]
            self.decoy_chosen += int((predicted == decoy).sum())
        if not torch.isfinite(margin).all():
            raise ValueError("Non-finite dose margin")
        self.total += len(rows)
        self.margin_sum += float(margin.sum(dtype=torch.float64))
        self.target_chosen += int((predicted == target).sum())

    def summary(self, expected: int, absent: bool) -> dict[str, Any]:
        if (
            self.total != expected
            or not 0 < self.total
            or self.target_chosen + self.decoy_chosen > self.total
        ):
            raise RuntimeError("Invalid dose measurement counts")
        result = {
            "total": self.total,
            "mean_logit_margin": self.margin_sum / self.total,
            "target_chosen": self.target_chosen,
            "target_fraction": self.target_chosen / self.total,
        }
        if not absent:
            result.update(
                decoy_chosen=self.decoy_chosen, decoy_fraction=self.decoy_chosen / self.total
            )
        return result


def dose_vector(target: Tensor, decoy: Tensor, alpha: float, renormalized: bool) -> Tensor:
    mixture = alpha * target + (1 - alpha) * decoy
    if renormalized:
        norm = mixture.norm(dim=-1, keepdim=True)
        mean_norm = (target.norm(dim=-1, keepdim=True) + decoy.norm(dim=-1, keepdim=True)) / 2
        if torch.any(norm == 0) or not torch.isfinite(norm).all():
            raise ValueError("Cannot renormalize zero or non-finite dose mixture")
        mixture = mixture / norm * mean_norm
    if not torch.isfinite(mixture).all():
        raise ValueError("Non-finite dose mixture")
    return mixture


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_episodes: int = 300
    layer_stride: int = 2
    batch_size: int = 64
    device: str = "cuda"
    dose_cells: tuple[Cell, ...] | None = None
    smoke: bool = False

    def validate(self) -> None:
        if self.n_episodes < 2 or self.layer_stride < 1 or self.batch_size < 2:
            raise ValueError("Need at least two episodes, positive stride and batch size >= 2")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if not self.receiver_rev:
            raise ValueError("Receiver revision must be specified")


def cell_fields(cell: Cell) -> dict[str, Any]:
    k, j, mode = cell
    return {"source_layer": k, "target_layer": j, "mode": mode}


@torch.no_grad()
def measure_seed(
    receiver: NameposBackend,
    config: Config,
    seed: int,
    episodes: list[Episode],
    cells: Sequence[Cell],
    dose_cells: Sequence[Cell],
) -> dict[str, Any]:
    n = len(episodes)
    if n != config.n_episodes:
        raise ValueError("Seed episode count does not match configuration")
    rng = stage_rng(seed, "b")
    permutation = derange_within_template(episodes, rng)
    decoys = {
        "present": [
            str(rng.choice([name for name in e.candidates if name != e.target])) for e in episodes
        ],
        "absent": [
            str(rng.choice([name for name in NAMES if name not in e.candidates])) for e in episodes
        ],
    }
    rows = rotated_episodes(episodes)
    indices = list(range(len(rows)))
    blocks = receiver.blocks
    layers = sorted({k for k, _, _ in [*cells, *dose_cells]})
    dose_layers = sorted({k for k, _, _ in dose_cells})
    first = episodes[: config.batch_size]
    source = receiver.prepare_positioned([named_prompt(e, e.target) for e in first])
    carrier = receiver.prepare_positioned([named_prompt(e, FILLER) for e in first])
    checks, first_result, first_states = position_checks(blocks, source, carrier, layers)
    stage0_config = Stage0Config(
        config.receiver, "", config.receiver_rev, "", config.out, batch_size=config.batch_size
    )
    checks["stage0"] = receiver_checks(receiver, first, stage0_config, seed)
    examples = {"source": source.examples[0], "carrier": carrier.examples[0]}
    first_source = source

    text, carrier_alone = RotationCounts(), RotationCounts()
    counts = {
        (cell, condition): RotationCounts()
        for cell in cells
        for condition in ("intact", "deranged", "random")
    }
    dose = {
        (cell, variant, alpha): DoseCounts()
        for cell in dose_cells
        for variant in DOSE_VARIANTS
        for alpha in ALPHAS
    }
    parts: dict[int, list[Tensor]] = {k: [] for k in layers}
    decoy_parts: dict[str, dict[int, list[Tensor]]] = {
        kind: {k: [] for k in dose_layers} for kind in decoys
    }
    name_lengths = [0] * len(rows)
    filler_lengths = []
    checks["rotation_invariance"] = {"rows": len(first), "max_relative_errors": []}
    # Capture the causal source state once per episode. The four source prompts
    # still receive separate ceiling measurements, with extra captures only on
    # the check batch to verify the causal premise at every measured source layer.
    for batch in batches(list(range(n)), config.batch_size):
        base_rows = [episodes[i] for i in batch]
        is_first = batch[0] == 0
        if is_first:
            source, result, states = first_source, first_result, first_states
        else:
            source = receiver.prepare_positioned([named_prompt(e, e.target) for e in base_rows])
            result, states = capture_positions(blocks, source.run, source.positions, layers)
        text.add(result, base_rows, [0] * len(batch))
        for i, length in zip(batch, source.span_lengths, strict=True):
            name_lengths[i] = length
        for k, state in states.items():
            parts[k].append(state.cpu())
        for r in range(1, len(LABELS)):
            rotated_indices = [r * n + i for i in batch]
            rotated = [rows[i] for i in rotated_indices]
            source = receiver.prepare_positioned([named_prompt(e, e.target) for e in rotated])
            if is_first:
                result, rotated_states = capture_positions(
                    blocks, source.run, source.positions, layers
                )
                errors = check_rotation_states(states, rotated_states)
                checks["rotation_invariance"]["max_relative_errors"].append(
                    {"rotation": r, "layers": errors}
                )
            else:
                result = source.run()
            text.add(result, rotated, [r] * len(batch))
            for i, length in zip(rotated_indices, source.span_lengths, strict=True):
                name_lengths[i] = length
        if dose_layers:
            for kind, names in decoys.items():
                decoy = receiver.prepare_positioned(
                    [named_prompt(episodes[i], names[i]) for i in batch]
                )
                _, captured = capture_positions(blocks, decoy.run, decoy.positions, dose_layers)
                for k, state in captured.items():
                    decoy_parts[kind][k].append(state.cpu())
    sources = {k: torch.cat(chunks) for k, chunks in parts.items()}
    decoy_sources = {
        kind: {k: torch.cat(chunks) for k, chunks in by_layer.items()}
        for kind, by_layer in decoy_parts.items()
    }
    del parts, decoy_parts

    torch_rng = torch.Generator(device="cpu").manual_seed(seed)
    for batch in batches(indices, config.batch_size):
        batch_rows = [rows[i] for i in batch]
        episode_indices = [i % n for i in batch]
        batch_rotations = [i // n for i in batch]
        donor_indices = [permutation[i] for i in episode_indices]
        donor_targets = [episodes[i].target for i in donor_indices]
        carrier = receiver.prepare_positioned([named_prompt(e, FILLER) for e in batch_rows])
        filler_lengths.extend(carrier.span_lengths)
        carrier_alone.add(carrier.run(), batch_rows, batch_rotations)
        device = carrier.positions.device
        for k in layers:
            intact = sources[k][episode_indices]
            vectors = {
                "intact": intact.to(device),
                "deranged": sources[k][donor_indices].to(device),
                "random": random_matched(intact, torch_rng).to(device),
            }
            for cell in cells:
                source_layer, j, mode = cell
                if k != source_layer:
                    continue
                for condition, vector in vectors.items():
                    result = graft_positions(
                        blocks, carrier.run, carrier.positions, j, vector, mode
                    )
                    counts[cell, condition].add(
                        result,
                        batch_rows,
                        batch_rotations,
                        donor_targets if condition == "deranged" else None,
                    )
            for cell in dose_cells:
                source_layer, j, mode = cell
                if k != source_layer:
                    continue
                for variant in DOSE_VARIANTS:
                    absent = variant == "absent_decoy"
                    kind = "absent" if absent else "present"
                    decoy_vector = decoy_sources[kind][k][episode_indices].to(device)
                    batch_decoys = [decoys[kind][i] for i in episode_indices]
                    for alpha in ALPHAS:
                        vector = dose_vector(
                            vectors["intact"], decoy_vector, alpha, variant == "renormalized"
                        )
                        result = graft_positions(
                            blocks, carrier.run, carrier.positions, j, vector, mode
                        )
                        dose[cell, variant, alpha].add(result, batch_rows, batch_decoys, absent)

    if len(filler_lengths) != len(name_lengths) or min([*name_lengths, *filler_lengths]) < 1:
        raise RuntimeError("Missing span length measurements")
    return {
        "seed": seed,
        "checks": checks,
        "rendered_prompts": examples,
        "span_lengths": {
            "name_histogram": dict(Counter(name_lengths)),
            "filler_histogram": dict(Counter(filler_lengths)),
            "rows_different": sum(
                a != b for a, b in zip(name_lengths, filler_lengths, strict=True)
            ),
            "total_rows": len(rows),
        },
        "baselines": {"text": text.summary(n), "carrier": carrier_alone.summary(n)},
        "cells": [
            {
                **cell_fields(cell),
                "condition": condition,
                **count.summary(n, condition == "deranged"),
            }
            for (cell, condition), count in counts.items()
        ],
        "dose_response": [
            {
                **cell_fields(cell),
                "curves": [
                    {
                        "variant": variant,
                        "points": [
                            {
                                "alpha": alpha,
                                **dose[cell, variant, alpha].summary(
                                    len(rows), variant == "absent_decoy"
                                ),
                            }
                            for alpha in ALPHAS
                        ],
                    }
                    for variant in DOSE_VARIANTS
                ],
            }
            for cell in dose_cells
        ],
    }


def require_new_output(out: str) -> None:
    for path in (Path(out), Path(out + ".partial")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Result already exists: {path}")


def run_namepos(config: Config, receiver: NameposBackend) -> dict[str, Any]:
    config.validate()
    require_new_output(config.out)
    n_layers = len(receiver.blocks)
    if n_layers < 3:
        raise ValueError("Expected at least three receiver blocks")
    cells = grid(n_layers, config.layer_stride)
    dose_cells = (
        default_dose_cells(n_layers, config.layer_stride)
        if config.dose_cells is None
        else list(config.dose_cells)
    )
    if len(set(dose_cells)) != len(dose_cells) or any(
        not (0 <= k < n_layers and 0 <= j < n_layers - 1 and mode in MODES)
        for k, j, mode in dose_cells
    ):
        raise ValueError("Invalid or duplicate dose cells")
    result = {
        "schema_version": 2,
        "complete": False,
        "config": asdict(config),
        "receiver_revision": config.receiver_rev,
        "receiver": {"n_layers": n_layers, **receiver.metadata()},
        "labels": LABELS,
        "filler": FILLER,
        "layer_grid": [cell_fields(c) for c in cells],
        "dose_cells": [cell_fields(c) for c in dose_cells],
        "dose_margin": {
            "direct": "target minus decoy",
            "renormalized": "target minus decoy",
            "absent_decoy": "target minus mean of the three other labels",
        },
        "derangement_scope": "within template",
        "layer_convention": "zero-based raw block output",
        "per_seed": [],
    }
    for seed in config.seeds:
        episodes = generate_episodes(config.n_episodes, stage_rng(seed, "a"))
        measurement = measure_seed(receiver, config, seed, episodes, cells, dose_cells)
        result["per_seed"].append(measurement)
        write_partial(config.out, result)
    result["complete"] = True
    return result


def parse_cell(value: str) -> Cell:
    try:
        k, j, mode = value.split(",")
        cell = int(k), int(j), mode
        if min(cell[:2]) < 0 or mode not in MODES:
            raise ValueError
        return cell
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected K,J,MODE with nonnegative block indices"
        ) from exc


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "receiver-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--n-episodes", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--layer-stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dose-cells",
        type=parse_cell,
        nargs="*",
        metavar="K,J,MODE",
        help="Dose cells (omit values to disable dose response)",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        # Both fixed smoke seeds need enough rows for within-template derangements.
        args.seeds, args.n_episodes, args.layer_stride = [0, 1], 128, 8
    args.seeds = tuple(args.seeds)
    if args.dose_cells is not None:
        args.dose_cells = tuple(args.dose_cells)
    config = Config(**vars(args))
    config.validate()
    return config


def write_final(out: str, result: dict[str, Any]) -> None:
    if result["complete"] is not True:
        raise ValueError("Cannot write incomplete final result")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with Path(out).open("x", encoding="utf-8") as output:
        output.write(payload)


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    require_new_output(config.out)
    receiver = NameposBackend(config.receiver, config.receiver_rev, config.device)
    write_final(config.out, run_namepos(config, receiver))


if __name__ == "__main__":
    main()
