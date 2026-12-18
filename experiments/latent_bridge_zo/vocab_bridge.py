"""Frozen sender-to-receiver bridge through their shared token vocabulary."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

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
from .graft import IDENTITY_ATOL, ForwardResult, _hidden, check_forward
from .hf_backend import HFBackend
from .stage0 import PredictionCounts, batches, write_partial

TEMPERATURES = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
SITES = ("final_token", "name_last_token")
TABOO_VARIANTS = ("taboo", "taboo_strict")
VARIANTS = ("open", *TABOO_VARIANTS)
DIAGNOSTIC_TAU = 1.0
FILLER = "someone"


@dataclass(frozen=True)
class Config:
    receiver: str
    sender: str
    receiver_rev: str
    sender_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_episodes: int = 300
    batch_size: int = 64
    device: str = "cuda"
    sender_layers: tuple[int, ...] = (11, 17, 21, 23)
    smoke: bool = False

    def validate(self) -> None:
        if self.n_episodes < 2 or self.batch_size < 1:
            raise ValueError("Need at least two episodes and positive batch size")
        for name, values in (("seeds", self.seeds), ("sender layers", self.sender_layers)):
            if not values or min(values) < 0 or len(set(values)) != len(values):
                raise ValueError(f"Expected distinct nonnegative {name}")


@dataclass(frozen=True)
class LocatedPrompt:
    rendered: str
    ids: tuple[int, ...]
    first: int
    last: int

    def example(self) -> dict[str, Any]:
        return {
            "rendered": self.rendered,
            "input_ids": self.ids,
            "span_first_token": self.first,
            "span_last_token": self.last,
            "final_token": len(self.ids) - 1,
            "span_token_ids": self.ids[self.first : self.last + 1],
        }


def locate_prompt(backend: HFBackend, content: str, word: str, start: int) -> LocatedPrompt:
    """Locate a specified occurrence inside the rendered prompt using character offsets."""
    rendered = backend.render(content)
    if rendered.count(content) != 1 or content[start : start + len(word)] != word:
        raise ValueError(f"Cannot uniquely locate {word!r} in the rendered content")
    start += rendered.index(content)
    end = start + len(word)
    tokens = backend.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = tuple(tokens["input_ids"])
    offsets = tokens["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Token offsets and IDs have different lengths")
    hits = [i for i, (left, right) in enumerate(offsets) if left < end and right > start]
    if not hits or hits != list(range(hits[0], hits[-1] + 1)):
        raise ValueError(f"Cannot locate contiguous token span for {word!r}")
    first, last = hits[0], hits[-1]
    decoded = backend.tokenizer.decode(list(ids[first : last + 1]))
    if offsets[first][0] > start or offsets[last][1] < end or decoded.strip() != word:
        raise ValueError(f"Token span for {word!r} decodes to {decoded!r}")
    return LocatedPrompt(rendered, ids, first, last)


def name_position(episode: Episode) -> int:
    return len(TEMPLATES[episode.template].split("{name}")[0])


def carrier_prompt(backend: HFBackend, episode: Episode) -> LocatedPrompt:
    content = TEMPLATES[episode.template].format(name=FILLER) + "\n" + episode.question
    return locate_prompt(backend, content, FILLER, name_position(episode))


def leading_space_token(tokenizer: Any, word: str) -> dict[str, Any]:
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected a single leading-space token for {word!r}: {ids}")
    return {"token_ids": ids, "single_token": True}


def name_tokens(tokenizer: Any) -> dict[str, dict[str, Any]]:
    return {name: leading_space_token(tokenizer, name) for name in NAMES}


def rotations(episode: Episode) -> list[Episode]:
    return [
        Episode(episode.target, episode.candidates[i:] + episode.candidates[:i], episode.template)
        for i in range(len(LABELS))
    ]


@dataclass(frozen=True)
class TokenBatch:
    ids: Tensor
    mask: Tensor
    slots: Tensor

    @property
    def rows(self) -> Tensor:
        return torch.arange(len(self.ids), device=self.ids.device)


def token_batch(backend: HFBackend, prompts: Sequence[LocatedPrompt]) -> TokenBatch:
    """Left-pad exactly the IDs whose offsets were verified."""
    width = max(len(prompt.ids) for prompt in prompts)
    ids, mask, slots = [], [], []
    for prompt in prompts:
        padding = width - len(prompt.ids)
        ids.append([backend.tokenizer.pad_token_id] * padding + list(prompt.ids))
        mask.append([0] * padding + [1] * len(prompt.ids))
        slots.append(padding + prompt.last)
    return TokenBatch(*(torch.tensor(rows, device=backend.device) for rows in (ids, mask, slots)))


def forward_logits(backend: HFBackend, batch: TokenBatch) -> Tensor:
    positions = (batch.mask.long().cumsum(dim=1) - 1).clamp_min(0)
    logits = backend.model(
        input_ids=batch.ids,
        attention_mask=batch.mask,
        position_ids=positions,
        use_cache=False,
        return_dict=True,
        output_hidden_states=False,
        **backend.last_logits_kwargs,
    ).logits[:, -1, :]
    if logits.ndim != 2 or len(logits) != len(batch.ids) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite next-token logits for every row")
    return logits


def score_logits(backend: HFBackend, logits: Tensor) -> ForwardResult:
    labels = logits[:, list(backend.label_ids)]
    mass = (labels.logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp()
    result = ForwardResult(labels, mass)
    check_forward(result)
    return result


def check_identity(actual: Tensor, expected: Tensor, name: str) -> float:
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise RuntimeError(f"{name} check has invalid logits")
    error = float((actual - expected).abs().max())
    if not torch.isfinite(expected).all() or error > IDENTITY_ATOL:
        raise RuntimeError(f"{name} check failed: max absolute error {error}")
    return error


@torch.no_grad()
def receiver_forward(
    backend: HFBackend,
    batch: TokenBatch,
    vector: Tensor | None = None,
) -> ForwardResult:
    if vector is None:
        return score_logits(backend, forward_logits(backend, batch))
    embedding = backend.model.get_input_embeddings()
    calls = 0

    def replace(_module: nn.Module, _args: tuple, output: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        current = output[batch.rows, batch.slots]
        if calls != 1 or vector.shape != current.shape or vector.dtype != current.dtype:
            raise RuntimeError("Invalid embedding intervention shape, dtype or invocation count")
        if vector.device != current.device or not torch.isfinite(vector).all():
            raise ValueError("Invalid embedding intervention vector")
        modified = output.clone()
        modified[batch.rows, batch.slots] = vector
        return modified

    handle = embedding.register_forward_hook(replace)
    try:
        result = score_logits(backend, forward_logits(backend, batch))
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError("Receiver input embedding hook did not execute exactly once")
    return result


def logit_lens(norm: nn.Module, head: nn.Module, state: Tensor) -> Tensor:
    return head(norm(state))


@torch.no_grad()
def capture_sender(
    backend: HFBackend,
    batch: TokenBatch,
    layers: Sequence[int],
    norm: nn.Module,
    head: nn.Module,
    *,
    verify: bool,
) -> tuple[dict[tuple[str, int], Tensor], dict[str, float] | None]:
    """Capture pre-normalization block outputs at both sites in a single forward."""
    states: dict[tuple[str, int], Tensor] = {}
    last_layer = len(backend.blocks) - 1
    captured_layers = sorted(set(layers) | ({last_layer} if verify else set()))

    def capture(layer: int):
        def hook(_module: nn.Module, _args: tuple, output: object) -> None:
            hidden = _hidden(output)
            for site, value in (
                (SITES[0], hidden[:, -1]),
                (SITES[1], hidden[batch.rows, batch.slots]),
            ):
                key = (site, layer)
                if key in states or not torch.isfinite(value).all():
                    raise RuntimeError(f"Invalid sender capture at {key}")
                states[key] = value.detach().clone()

        return hook

    handles = []
    try:
        for layer in captured_layers:
            handles.append(backend.blocks[layer].register_forward_hook(capture(layer)))
        logits = forward_logits(backend, batch)
    finally:
        for handle in handles:
            handle.remove()
    if set(states) != {(site, layer) for site in SITES for layer in captured_layers}:
        raise RuntimeError("Missing sender block captures")
    error = None
    if verify:
        absolute = check_identity(
            logit_lens(norm, head, states[(SITES[0], last_layer)]), logits, "Logit lens"
        )
        reference_norm = float(logits.abs().max())
        if reference_norm == 0:
            raise RuntimeError("Cannot measure relative logit-lens error against zero logits")
        error = {"max_abs_error": absolute, "relative_error": absolute / reference_norm}
    return {(site, layer): states[(site, layer)].cpu() for site in SITES for layer in layers}, error


def taboo_ids(tokenizer: Any, name: str) -> list[int]:
    ids = set()
    for spelling in (name, name.lower(), name.upper()):
        for prefix in ("", " "):
            encoded = tokenizer.encode(prefix + spelling, add_special_tokens=False)
            if not encoded:
                raise ValueError(f"Name encoding is empty for {prefix + spelling!r}")
            ids.update(encoded)
    return sorted(ids)


def strict_taboo_ids(decoded: dict[int, str], name: str, basic: Sequence[int]) -> list[int]:
    prefix = name.lower()[:3]
    return sorted(
        set(basic) | {i for i, token in decoded.items() if token.strip().lower().startswith(prefix)}
    )


def mask_logits(logits: Tensor, names: Sequence[str], masked_ids: dict[str, list[int]]) -> Tensor:
    if len(logits) != len(names):
        raise ValueError("Name count does not match logit rows")
    masked = logits.clone()
    for row, name in enumerate(names):
        ids = masked_ids[name]
        if not ids or min(ids) < 0 or max(ids) >= logits.shape[1]:
            raise ValueError(f"Invalid taboo IDs for {name}")
        masked[row, ids] = -torch.inf
    if not torch.isfinite(masked).any(dim=-1).all():
        raise ValueError("Taboo removed the entire vocabulary")
    return masked


def weighted_embeddings(probs: Tensor, weight: Tensor, chunk_size: int | None = None) -> Tensor:
    """Matrix product over vocabulary; optional chunking never broadcasts over width."""
    if probs.ndim != 2 or weight.ndim != 2 or probs.shape[1] != len(weight):
        raise ValueError("Probability and embedding vocabulary sizes must match")
    if chunk_size is None:
        return probs @ weight
    if chunk_size < 1:
        raise ValueError("Expected positive vocabulary chunk size")
    result = probs.new_zeros((len(probs), weight.shape[1]))
    for start in range(0, len(weight), chunk_size):
        end = start + chunk_size
        result.add_(probs[:, start:end] @ weight[start:end])
    return result


def norm_ratio(vector: Tensor, filler: Tensor) -> Tensor:
    vector_norm = vector.norm(dim=-1, keepdim=True)
    filler_norm = filler.norm(dim=-1, keepdim=True)
    if (
        vector.shape != filler.shape
        or not torch.isfinite(vector_norm).all()
        or not torch.isfinite(filler_norm).all()
        or (vector_norm <= 0).any()
        or (filler_norm <= 0).any()
    ):
        raise ValueError("Norm matching requires finite nonzero vectors of the same shape")
    ratio = vector_norm / filler_norm
    if not torch.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("Invalid pre-rescaling norm ratio")
    return ratio


def match_norm(vector: Tensor, filler: Tensor) -> Tensor:
    return vector / norm_ratio(vector, filler)


@dataclass(frozen=True)
class Projection:
    vectors: Tensor
    hard: Tensor
    entropy: Tensor
    open_rank: Tensor
    open_probability: Tensor
    open_mass_removed: Tensor


@dataclass
class TabooDiagnostics:
    """Accumulate vocabulary probability sums by identity at unit temperature."""

    sums: dict[tuple[str, str], Tensor] = field(default_factory=dict)
    counts: dict[tuple[str, str], int] = field(default_factory=dict)
    removed_mass: dict[str, float] = field(default_factory=dict)

    def add(self, variant: str, names: Sequence[str], probs: Tensor, removed: Tensor) -> None:
        self.removed_mass[variant] = self.removed_mass.get(variant, 0.0) + float(
            removed.double().sum()
        )
        for name in sorted(set(names)):
            indices = [i for i, target in enumerate(names) if target == name]
            key = (variant, name)
            total = probs[indices].sum(dim=0, dtype=torch.float64).cpu()
            if key in self.sums:
                self.sums[key].add_(total)
                self.counts[key] += len(indices)
            else:
                self.sums[key] = total
                self.counts[key] = len(indices)

    def report(self, decoded: dict[int, str], masks: dict[str, dict[str, list[int]]]) -> dict:
        token_ids = torch.tensor(sorted(decoded), dtype=torch.long)
        result = {}
        for variant in TABOO_VARIANTS:
            identities = {}
            for name in NAMES:
                key = (variant, name)
                if key not in self.counts:
                    continue
                count = self.counts[key]
                mean = self.sums[key] / count
                mean[masks[variant][name]] = -torch.inf
                values, positions = mean[token_ids].topk(10)
                if not torch.isfinite(values).all():
                    raise ValueError(f"Fewer than ten decoded tokens remain for {variant}/{name}")
                identities[name] = {
                    "source_count": count,
                    "top_tokens": [
                        {"id": i, "decoded": decoded[i], "mean_probability": p}
                        for i, p in zip(token_ids[positions].tolist(), values.tolist(), strict=True)
                    ],
                }
            count = sum(row["source_count"] for row in identities.values())
            if count == 0:
                raise RuntimeError(f"Missing taboo diagnostics for {variant}")
            result[variant] = {
                "source_count": count,
                "mean_open_mass_removed": self.removed_mass[variant] / count,
                "by_identity": identities,
                "unobserved_identities": [name for name in NAMES if name not in identities],
            }
        return result


def project(
    logits: Tensor,
    weight: Tensor,
    first_ids: Tensor,
    names: Sequence[str],
    masked_ids: dict[str, list[int]],
    variant: str,
    tau: float,
    diagnostics: TabooDiagnostics | None = None,
) -> Projection:
    """Compute mixture and diagnostics for one sender minibatch."""
    if variant not in VARIANTS or tau <= 0 or not torch.isfinite(logits).all():
        raise ValueError("Invalid vocabulary distribution")
    target_logits = logits.gather(1, first_ids[:, None])
    rank = (logits > target_logits).sum(dim=-1) + 1  # Minimum (competition) rank for ties.
    open_probs = (logits / tau).softmax(dim=-1)
    open_probability = open_probs.gather(1, first_ids[:, None]).squeeze(1)
    allowed = mask_logits(logits, names, masked_ids) if variant in TABOO_VARIANTS else logits
    probs = (allowed / tau).softmax(dim=-1) if variant in TABOO_VARIANTS else open_probs
    removed = open_probs.masked_fill(~allowed.isneginf(), 0).sum(dim=-1)
    entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
    vectors = weighted_embeddings(probs, weight)
    hard = weight[allowed.argmax(dim=-1)]
    if any(
        not torch.isfinite(value).all()
        for value in (vectors, hard, entropy, open_probability, removed)
    ):
        raise ValueError("Non-finite vocabulary projection")
    if diagnostics is not None and variant in TABOO_VARIANTS and tau == DIAGNOSTIC_TAU:
        diagnostics.add(variant, names, probs, removed)
    return Projection(vectors, hard, entropy, rank, open_probability, removed)


@dataclass(frozen=True)
class ReceiverBatch:
    episodes: list[Episode]
    indices: list[int]
    tokens: TokenBatch
    filler: Tensor


def counted(count: PredictionCounts, expected: int, *, deranged: bool = False) -> dict[str, Any]:
    result = {
        "correct": count.correct,
        "total": count.total,
        **count.diagnostics("a", expected),
    }
    if deranged:
        result.update(count.diagnostics("b", expected))
    return result


def check_text_tokens(carrier: TokenBatch, text: TokenBatch, filler_id: int, names: Tensor) -> None:
    if carrier.ids.shape != text.ids.shape or not torch.equal(carrier.mask, text.mask):
        raise RuntimeError("Carrier and text tokenization have different shapes or padding")
    if not torch.equal(carrier.slots, text.slots):
        raise RuntimeError("Carrier and text located slots differ")
    if not (carrier.ids[carrier.rows, carrier.slots] == filler_id).all():
        raise RuntimeError("Located carrier slot is not the leading-space filler token")
    if not torch.equal(text.ids[text.rows, text.slots], names):
        raise RuntimeError("Located text slot is not the leading-space name token")
    differences = carrier.ids != text.ids
    if (
        not (differences.sum(dim=-1) == 1).all()
        or not differences[carrier.rows, carrier.slots].all()
    ):
        raise RuntimeError("Carrier and text must differ only at the located slot")
    if (carrier.slots < 1).any() or not carrier.mask[carrier.rows, carrier.slots - 1].all():
        raise RuntimeError("Shifted intervention requires a preceding real token")


def check_shifted(actual: Tensor, expected: Tensor) -> tuple[float, float]:
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise RuntimeError("Shifted name check has invalid logits")
    errors = (actual - expected).abs().amax(dim=-1)
    if not torch.isfinite(errors).all() or (errors <= IDENTITY_ATOL).any():
        raise RuntimeError("Shifted name check reproduced text logits for at least one row")
    return float(errors.min()), float(errors.max())


@torch.no_grad()
def prepare_receiver(
    backend: HFBackend,
    episodes: list[Episode],
    first_ids: Tensor,
    filler_id: int,
    batch_size: int,
) -> tuple[list[ReceiverBatch], dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows = [(i, rotation) for i, episode in enumerate(episodes) for rotation in rotations(episode)]
    prepared = []
    counts = {
        name: PredictionCounts()
        for name in (
            "no_message",
            "filler_own",
            "text",
            "literal_name",
            "literal_name_raw",
        )
    }
    identity_errors, text_errors, shifted_min, shifted_max, literal_ratios = [], [], [], [], []
    embedding = backend.model.get_input_embeddings()
    for group in batches(rows, batch_size):
        indices = [i for i, _ in group]
        rotated = [episode for _, episode in group]
        prompts = [carrier_prompt(backend, episode) for episode in rotated]
        text_prompts = [locate_prompt(backend, e.text, e.target, name_position(e)) for e in rotated]
        if any(prompt.first != prompt.last for prompt in [*prompts, *text_prompts]):
            raise RuntimeError("Carrier and text slots must each contain one token")
        tokens = token_batch(backend, prompts)
        text_tokens = token_batch(backend, text_prompts)
        names = first_ids[indices].to(tokens.ids.device)
        check_text_tokens(tokens, text_tokens, filler_id, names)
        filler = embedding(tokens.ids[tokens.rows, tokens.slots])
        prepared.append(ReceiverBatch(rotated, indices, tokens, filler))
        baseline = receiver_forward(backend, tokens)
        identity = receiver_forward(backend, tokens, filler)
        identity_errors.append(
            check_identity(identity.label_logits, baseline.label_logits, "Filler identity")
        )
        text = receiver_forward(backend, text_tokens)
        literal = embedding(names)
        raw = receiver_forward(backend, tokens, literal)
        text_errors.append(check_identity(raw.label_logits, text.label_logits, "Raw name identity"))
        shifted = receiver_forward(backend, replace(tokens, slots=tokens.slots - 1), literal)
        minimum, maximum = check_shifted(shifted.label_logits, text.label_logits)
        shifted_min.append(minimum)
        shifted_max.append(maximum)
        ratio = norm_ratio(literal, filler)
        literal_ratios.append(ratio.double().cpu())
        counts["no_message"].add(baseline, rotated)
        counts["filler_own"].add(identity, rotated)
        counts["text"].add(text, rotated)
        counts["literal_name_raw"].add(raw, rotated)
        counts["literal_name"].add(receiver_forward(backend, tokens, literal / ratio), rotated)
    example_episode = rows[0][1]
    example = {
        "receiver": carrier_prompt(backend, example_episode).example(),
        "text": locate_prompt(
            backend, example_episode.text, example_episode.target, name_position(example_episode)
        ).example(),
    }
    controls = {name: counted(count, len(rows)) for name, count in counts.items()}
    for name in ("literal_name", "literal_name_raw"):
        controls[name]["mean_norm_ratio"] = float(torch.cat(literal_ratios).mean())
    return (
        prepared,
        controls,
        {
            "rows": len(rows),
            "filler_max_abs_error": max(identity_errors),
            "raw_name_max_abs_error": max(text_errors),
            "shifted_min_abs_error": min(shifted_min),
            "shifted_max_abs_error": max(shifted_max),
        },
        example,
    )


def score_vectors(
    backend: HFBackend,
    prepared: list[ReceiverBatch],
    vectors: Tensor,
    episodes: list[Episode],
    permutation: Sequence[int] | None = None,
    *,
    rescale: bool = True,
) -> dict[str, Any]:
    counts = PredictionCounts()
    ratios = []
    for batch in prepared:
        indices = batch.indices if permutation is None else [permutation[i] for i in batch.indices]
        vector = vectors[indices].to(batch.filler)
        ratio = norm_ratio(vector, batch.filler)
        ratios.append(ratio.double().cpu())
        if rescale:
            vector = vector / ratio
        source_targets = None if permutation is None else [episodes[i].target for i in indices]
        counts.add(receiver_forward(backend, batch.tokens, vector), batch.episodes, source_targets)
    return {
        **counted(counts, len(episodes) * len(LABELS), deranged=permutation is not None),
        "mean_norm_ratio": float(torch.cat(ratios).mean()),
    }


@torch.no_grad()
def source_projections(
    sender: HFBackend,
    norm: nn.Module,
    head: nn.Module,
    states: Tensor,
    weight: Tensor,
    first_ids: Tensor,
    names: list[str],
    masks: dict[str, dict[str, list[int]]],
    batch_size: int,
    diagnostics: TabooDiagnostics,
) -> dict[tuple[str, float], Projection]:
    """Store only width-sized vectors and scalar diagnostics between minibatches."""
    parts: dict[tuple[str, float], list[Projection]] = {
        (variant, tau): [] for variant in VARIANTS for tau in TEMPERATURES
    }
    for indices in batches(list(range(len(states))), batch_size):
        logits = logit_lens(norm, head, states[indices].to(sender.device)).to(weight.device)
        if logits.shape != (len(indices), len(weight)):
            raise ValueError("Sender output and receiver input vocabulary sizes differ")
        ids = first_ids[indices].to(logits.device)
        targets = [names[i] for i in indices]
        for (variant, tau), chunks in parts.items():
            projected = project(
                logits, weight, ids, targets, masks.get(variant, {}), variant, tau, diagnostics
            )
            chunks.append(
                Projection(
                    projected.vectors.cpu(),
                    projected.hard.cpu(),
                    projected.entropy.cpu(),
                    projected.open_rank.cpu(),
                    projected.open_probability.cpu(),
                    projected.open_mass_removed.cpu(),
                )
            )
    return {
        key: Projection(
            torch.cat([part.vectors for part in chunks]),
            torch.cat([part.hard for part in chunks]),
            torch.cat([part.entropy for part in chunks]),
            torch.cat([part.open_rank for part in chunks]),
            torch.cat([part.open_probability for part in chunks]),
            torch.cat([part.open_mass_removed for part in chunks]),
        )
        for key, chunks in parts.items()
    }


def model_metadata(backend: HFBackend) -> dict[str, Any]:
    embedding = backend.model.get_input_embeddings().weight
    head = backend.model.get_output_embeddings().weight
    return {
        **backend.metadata(),
        "n_layers": len(backend.blocks),
        "width": embedding.shape[1],
        "embedding_rows": embedding.shape[0],
        "head_rows": head.shape[0],
        "tie_word_embeddings": backend.model.config.tie_word_embeddings,
    }


@torch.no_grad()
def run_vocab_bridge(config: Config, receiver: HFBackend, sender: HFBackend) -> dict[str, Any]:
    config.validate()
    if max(config.sender_layers) >= len(sender.blocks):
        raise ValueError("Requested sender block does not exist")
    if receiver.tokenizer.get_vocab() != sender.tokenizer.get_vocab():
        raise ValueError("Sender and receiver must share the same token-to-ID vocabulary")
    weight = receiver.model.get_input_embeddings().weight
    norm = sender.model.model.norm
    head = sender.model.get_output_embeddings()
    if not isinstance(norm, nn.Module) or not isinstance(head, nn.Module):
        raise ValueError("Sender must expose its final normalization and output head")
    vocab = receiver.tokenizer.get_vocab()
    if not vocab or min(vocab.values()) < 0 or max(vocab.values()) >= len(weight):
        raise ValueError("Tokenizer IDs exceed the receiver embedding vocabulary")
    names_info = name_tokens(sender.tokenizer)
    if name_tokens(receiver.tokenizer) != names_info:
        raise ValueError("Sender and receiver leading-space name encodings differ")
    filler_id = leading_space_token(receiver.tokenizer, FILLER)["token_ids"][0]
    decoded = {i: sender.tokenizer.decode([i]) for i in sorted(set(vocab.values()))}
    masked_ids = {name: taboo_ids(sender.tokenizer, name) for name in NAMES}
    strict_ids = {name: strict_taboo_ids(decoded, name, masked_ids[name]) for name in NAMES}
    masks = {"taboo": masked_ids, "taboo_strict": strict_ids}
    receiver_meta, sender_meta = model_metadata(receiver), model_metadata(sender)
    if sender_meta["head_rows"] != len(weight):
        raise ValueError("Sender output and receiver input vocabulary sizes differ")
    cells = {
        (site, layer, variant, tau): {
            "site": site,
            "sender_layer": layer,
            "variant": variant,
            "tau": tau,
            "per_seed": [],
        }
        for site in SITES
        for layer in config.sender_layers
        for variant in VARIANTS
        for tau in TEMPERATURES
    }
    diagnostic_totals = {
        (site, layer): TabooDiagnostics() for site in SITES for layer in config.sender_layers
    }
    result: dict[str, Any] = {
        "schema_version": 2,
        "complete": False,
        "config": asdict(config),
        "models": {"receiver": receiver_meta, "sender": sender_meta},
        "labels": LABELS,
        "identities": NAMES,
        "templates": TEMPLATES,
        "sites": SITES,
        "temperatures": TEMPERATURES,
        "variants": VARIANTS,
        "layer_convention": "zero-based raw block output",
        "filler": FILLER,
        "rotations": len(LABELS),
        "taboo_ids": masked_ids,
        "taboo_decoded": {name: [decoded[i] for i in ids] for name, ids in masked_ids.items()},
        "taboo_strict_ids": strict_ids,
        "taboo_strict_decoded": {
            name: [decoded[i] for i in ids] for name, ids in strict_ids.items()
        },
        "taboo_strict_counts": {name: len(ids) for name, ids in strict_ids.items()},
        "name_tokens": names_info,
        "filler_token_id": filler_id,
        "name_token_convention": "verified single token of the name with leading space",
        "literal_name": "oracle reference using the true name's leading-space token embedding",
        "normalization": "match mixture, top_1 and literal_name to filler norm; *_raw unscaled",
        "norm_ratio_convention": "mean raw vector norm divided by filler norm over scored rows",
        "taboo_diagnostic_tau": DIAGNOSTIC_TAU,
        "taboo_top_tokens_scope": "decoded allowed token IDs; probabilities pooled over sources",
        "rank_convention": "one plus the number of strictly greater open logits",
        "entropy_units": "nats",
        "identity_atol": IDENTITY_ATOL,
        "vocab_rows": len(weight),
        "tokenizer_entries": len(vocab),
        "vocabulary_convention": "all aligned model vocabulary rows",
        "completed_seeds": [],
        "checks": {"filler_identity": [], "text_equivalence": [], "logit_lens": []},
        "logit_lens_relative_error": "max absolute difference / max absolute reference logit",
        "rendered_examples": [],
        "cells": list(cells.values()),
        "control_reuse": "carrier/text controls across all cells; hard-token controls across tau",
    }
    for seed in config.seeds:
        rng = stage_rng(seed, "b")
        episodes = generate_episodes(config.n_episodes, rng)
        permutation = derange_targets(episodes, rng).tolist()
        names = [episode.target for episode in episodes]
        prompts = [locate_prompt(sender, e.source, e.target, name_position(e)) for e in episodes]
        first_ids = torch.tensor([names_info[name]["token_ids"][0] for name in names])
        for prompt, name_id in zip(prompts, first_ids.tolist(), strict=True):
            if prompt.first != prompt.last or prompt.ids[prompt.first] != name_id:
                raise RuntimeError("Sender name slot is not the verified leading-space token")
        parts: dict[tuple[str, int], list[Tensor]] = {
            (site, layer): [] for site in SITES for layer in config.sender_layers
        }
        for index, group in enumerate(batches(prompts, config.batch_size)):
            verify = index == 0
            captured, error = capture_sender(
                sender,
                token_batch(sender, group),
                config.sender_layers,
                norm,
                head,
                verify=verify,
            )
            if verify:
                if error is None:
                    raise RuntimeError("Missing logit-lens identity measurement")
                result["checks"]["logit_lens"].append({"seed": seed, **error})
            for key, states in captured.items():
                parts[key].append(states)
        prepared, controls, error, example = prepare_receiver(
            receiver,
            episodes,
            first_ids,
            filler_id,
            config.batch_size,
        )
        result["checks"]["filler_identity"].append(
            {
                "seed": seed,
                "max_abs_error": error["filler_max_abs_error"],
            }
        )
        result["checks"]["text_equivalence"].append({"seed": seed, **error})
        result["rendered_examples"].append(
            {
                "seed": seed,
                "target": names[0],
                **example,
                "sender": prompts[0].example(),
            }
        )
        for (site, layer), chunks in parts.items():
            projections = source_projections(
                sender,
                norm,
                head,
                torch.cat(chunks),
                weight,
                first_ids,
                names,
                masks,
                config.batch_size,
                diagnostic_totals[(site, layer)],
            )
            for variant in VARIANTS:
                hard = score_vectors(
                    receiver, prepared, projections[(variant, TEMPERATURES[0])].hard, episodes
                )
                hard_raw = score_vectors(
                    receiver,
                    prepared,
                    projections[(variant, TEMPERATURES[0])].hard,
                    episodes,
                    rescale=False,
                )
                for tau in TEMPERATURES:
                    projection = projections[(variant, tau)]
                    intact = score_vectors(receiver, prepared, projection.vectors, episodes)
                    # Projection rows are taboo-masked by their own source name before permutation.
                    deranged = score_vectors(
                        receiver, prepared, projection.vectors, episodes, permutation
                    )
                    cells[(site, layer, variant, tau)]["per_seed"].append(
                        {
                            "seed": seed,
                            "conditions": {
                                **controls,
                                "top_1": hard,
                                "top_1_raw": hard_raw,
                                "intact": intact,
                                "deranged": deranged,
                            },
                            "mean_entropy": float(projection.entropy.double().mean()),
                            "mean_norm_ratio": intact["mean_norm_ratio"],
                            "mean_open_mass_removed": float(
                                projection.open_mass_removed.double().mean()
                            ),
                            "mean_open_name_rank": float(projection.open_rank.double().mean()),
                            "mean_open_name_probability": float(
                                projection.open_probability.double().mean()
                            ),
                        }
                    )
        result["taboo_diagnostics"] = [
            {
                "site": site,
                "sender_layer": layer,
                "tau": DIAGNOSTIC_TAU,
                "variants": totals.report(decoded, masks),
            }
            for (site, layer), totals in diagnostic_totals.items()
        ]
        result["completed_seeds"].append(seed)
        write_partial(config.out, result)
    if any(
        [row["seed"] for row in cell["per_seed"]] != list(config.seeds) for cell in cells.values()
    ):
        raise RuntimeError("Missing cell measurements")
    result["complete"] = True
    return result


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--sender-layers", type=int, nargs="+", default=[11, 17, 21, 23])
    parser.add_argument("--n-episodes", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds = [0]
        args.n_episodes = 16
        args.sender_layers = [args.sender_layers[-1]]
    args.seeds = tuple(args.seeds)
    args.sender_layers = tuple(args.sender_layers)
    config = Config(**vars(args))
    config.validate()
    return config


def write_final(out: str, result: dict[str, Any]) -> None:
    if result["complete"] is not True:
        raise ValueError("Cannot publish an incomplete result")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with Path(out).open("x", encoding="utf-8") as output:
        output.write(payload)


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    if Path(config.out).exists():
        raise FileExistsError(f"Result already exists: {config.out}")
    receiver = HFBackend(config.receiver, config.receiver_rev, config.device)
    sender = HFBackend(config.sender, config.sender_rev, config.device)
    write_final(config.out, run_vocab_bridge(config, receiver, sender))


if __name__ == "__main__":
    main()
