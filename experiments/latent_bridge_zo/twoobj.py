"""Receiver-only self-graft of two colour bindings at one pre-query position."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import product
from math import ceil, sqrt
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch
from torch import Tensor

from .episodes import LABELS, stage_rng
from .graft import IDENTITY_ATOL, MODES, ForwardResult, check_grafts, check_layers
from .namepos import (
    RELATIVE_ATOL,
    NameposBackend,
    PositionBatch,
    Prompt,
    capture_embedding,
    capture_positions,
    compare_rows,
    graft_embedding,
    graft_positions,
    logits_change,
    random_matched,
    require_new_output,
    write_final,
)
from .posctl import SOURCE_COUNTS, AnswerCounts, PosctlBackend, concatenate, pool
from .stage0 import batches, write_partial

COLOURS = ("red", "blue", "green", "yellow")
OBJECT_PAIRS = (("cube", "ball"), ("box", "cup"), ("book", "chair"), ("bottle", "plate"))
TEMPLATES = (
    "The {a} is {x}. The {b} is {y}.",
    "A {a} is {x}. A {b} is {y}.",
    "The color of the {a} is {x}. The color of the {b} is {y}.",
    "The {a} looks {x}. The {b} looks {y}.",
)
QUESTIONS = ("What color is the {noun}?", "Which color describes the {noun}?")
FILLER = "unknown"
DELIMITER = "End"
BASELINES = ("full_text", "carrier", "text_first_only", "text_second_only")
TEXT_SLOTS = ((True, True), (False, False), (True, False), (False, True))
SLOTS = ("first", "second")
CONDITIONS = ("intact", "deranged", "single_change_first", "single_change_second", "swapped")
SRC_LAYERS = (0, 4, 8, 12, 16, 20, 24)
TGT_LAYERS = SRC_LAYERS
CARRIERS = ("filler", "bare")
CONTROL_THRESHOLD = 0.95
RIDGE_LAMBDAS = (1e-4, 1e-2, 1.0, 100.0)
PROBE_PERMUTATIONS = 200
MAX_DERANGEMENTS = (len(COLOURS) - 1) ** 2
TWO_SLOT_LAYERS = (0, 2, 4)
MAX_PROFILES = len(OBJECT_PAIRS) * len(TEMPLATES) * len(COLOURS) ** 2


class TwoObjBackend(NameposBackend, PosctlBackend):
    """Use namepos's offset-aware preparation and posctl's tokenizer fingerprint."""


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_profiles: int = MAX_PROFILES
    src_layers: tuple[int, ...] = SRC_LAYERS
    tgt_layers: tuple[int, ...] = TGT_LAYERS
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False
    n_derangements: int = 4
    carriers: tuple[str, ...] = CARRIERS
    rows_out: str | None = None

    @property
    def two_slot_layers(self) -> tuple[int, ...]:
        return (0,) if self.smoke else TWO_SLOT_LAYERS

    def validate(self) -> None:
        minimum = 64 if self.smoke else 208
        if not minimum <= self.n_profiles <= MAX_PROFILES or self.n_profiles % 16:
            raise ValueError(f"n-profiles must be a multiple of 16 in [{minimum}, {MAX_PROFILES}]")
        if not 1 <= self.n_derangements <= MAX_DERANGEMENTS:
            raise ValueError(f"Expected 1 to {MAX_DERANGEMENTS} distinct derangements")
        if (
            not self.carriers
            or len(set(self.carriers)) != len(self.carriers)
            or any(carrier not in CARRIERS for carrier in self.carriers)
        ):
            raise ValueError("Expected distinct supported carriers")
        if self.rows_out and Path(self.rows_out).resolve() in {
            Path(self.out).resolve(),
            Path(self.out + ".partial").resolve(),
        }:
            raise ValueError("Row output must be separate from result and partial output")
        if self.batch_size < 16 or self.batch_size % 16:
            raise ValueError("Batch size must be a positive multiple of 16")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        for layers in (self.src_layers, self.tgt_layers):
            if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
                raise ValueError("Expected distinct nonnegative layer indices")
        if re.fullmatch(r"[0-9a-fA-F]{40}", self.receiver_rev) is None:
            raise ValueError("Expected a 40-hex receiver revision")


@dataclass(frozen=True)
class Profile:
    id: int
    group: int
    nouns: tuple[str, str]
    template: int
    colours: tuple[str, str]


@dataclass(frozen=True)
class Query:
    profile: Profile
    object_index: int
    candidates: tuple[str, ...]
    question_template: int

    @property
    def correct_label(self) -> int:
        return self.candidates.index(self.profile.colours[self.object_index])

    def prompt(self, visible: tuple[bool, bool] | None) -> Prompt:
        a, b = self.profile.nouns
        if visible is None:
            profile = f"There is a {a}. There is a {b}."
        else:
            x, y = (
                c if show else FILLER for c, show in zip(self.profile.colours, visible, strict=True)
            )
            profile = TEMPLATES[self.profile.template].format(a=a, b=b, x=x, y=y)
        question = QUESTIONS[self.question_template].format(
            noun=self.profile.nouns[self.object_index]
        )
        options = "\n".join(
            f"{label}. {c}" for label, c in zip(LABELS, self.candidates, strict=True)
        )
        content = f"{profile}\n{DELIMITER}\n{question}\n{options}\nAnswer with one letter."
        return Prompt(content, DELIMITER, content.index(f"\n{DELIMITER}\n") + 1)


def generate_profiles(n: int) -> list[Profile]:
    if n < 16 or n > MAX_PROFILES or n % 16:
        raise ValueError("Expected complete groups of 16 colour pairs")
    profiles = []
    # Cycle the first colour fastest so even a two-row check batch varies it.
    for group in range(n // 16):
        pair = group % len(OBJECT_PAIRS)
        template = (group // len(OBJECT_PAIRS) + pair) % len(TEMPLATES)
        for offset, first in product(range(4), repeat=2):
            colours = COLOURS[first], COLOURS[(first + offset) % 4]
            profiles.append(Profile(len(profiles), group, OBJECT_PAIRS[pair], template, colours))
    return profiles


def seed_queries(profiles: Sequence[Profile], seed: int) -> tuple[list[Query], list[Query]]:
    rng = stage_rng(seed, "b")
    queries: tuple[list[Query], list[Query]] = ([], [])
    for group in batches(profiles, 16):
        for obj in range(2):
            # Share the shuffled order and phrasing across the factorial group.
            # Even conditional on the visible colour, the missing one is uniform.
            candidates = tuple(str(c) for c in rng.permutation(COLOURS))
            template = int(rng.integers(len(QUESTIONS)))
            queries[obj].extend(Query(p, obj, candidates, template) for p in group)
    return queries


def donor_profiles(profiles: Sequence[Profile], seed: int) -> dict[str, dict[int, int]]:
    rng = stage_rng(seed, "c")
    donors: dict[str, dict[int, int]] = {c: {} for c in CONDITIONS if c != "deranged"}
    for group in batches(profiles, 16):
        by_colour = {p.colours: p.id for p in group}
        offsets = rng.integers(1, len(COLOURS), size=2)
        for p in group:
            a, b = p.colours
            donors["intact"][p.id] = p.id
            first = COLOURS[(COLOURS.index(a) + int(offsets[0])) % 4]
            second = COLOURS[(COLOURS.index(b) + int(offsets[1])) % 4]
            donors["single_change_first"][p.id] = by_colour[first, b]
            donors["single_change_second"][p.id] = by_colour[a, second]
            if a != b:
                donors["swapped"][p.id] = by_colour[b, a]
    return donors


def derangements(profiles: Sequence[Profile], seed: int, n: int) -> list[dict[int, int]]:
    """Randomly order disjoint coordinate shifts, conjugated by colour permutations.

    All nine nonzero shift pairs give a within-group bijection changing both
    colours. Random colour orders and shift order vary the family by group/seed.
    """
    if not 1 <= n <= MAX_DERANGEMENTS:
        raise ValueError(f"Expected 1 to {MAX_DERANGEMENTS} distinct derangements")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    mappings: list[dict[int, int]] = [{} for _ in range(n)]
    shifts = list(product(range(1, len(COLOURS)), repeat=2))
    for group in batches(profiles, 16):
        by_colour = {p.colours: p.id for p in group}
        first, second = [rng.permutation(COLOURS).tolist() for _ in SLOTS]
        for mapping, index in zip(mappings, rng.permutation(len(shifts))[:n], strict=True):
            a_shift, b_shift = shifts[index]
            for p in group:
                a, b = p.colours
                mapping[p.id] = by_colour[
                    first[(first.index(a) + a_shift) % len(COLOURS)],
                    second[(second.index(b) + b_shift) % len(COLOURS)],
                ]
    return mappings


def verify_tokens(receiver: NameposBackend) -> dict[str, int]:
    words = [f" {word}" for word in (*COLOURS, FILLER, *sum(OBJECT_PAIRS, ()))] + [DELIMITER]
    tokens = {}
    for word in words:
        ids = receiver.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in tokens.values():
            raise ValueError(f"Expected distinct single token for {word!r}, got {ids}")
        tokens[word] = ids[0]
    return tokens


@dataclass(frozen=True)
class PreparedProfile:
    batch: PositionBatch
    sites: dict[str, Tensor]


def prepare_rows(
    receiver: NameposBackend,
    rows: Sequence[Query],
    visible: tuple[bool, bool] | None,
    tokens: dict[str, int],
) -> PreparedProfile:
    batch = receiver.prepare_positioned([row.prompt(visible) for row in rows])
    colour_ids = {tokens[f" {c}"] for c in (*COLOURS, FILLER)}
    colour_sites = []
    for i, row in enumerate(rows):
        delimiter = int(batch.positions[i])
        ids = batch.input_ids[i].tolist()
        if batch.span_lengths[i] != 1 or ids[delimiter] != tokens[DELIMITER]:
            raise RuntimeError("Delimiter must be the same single token in context")
        prefix = ids[:delimiter]
        for noun in row.profile.nouns:
            if prefix.count(tokens[f" {noun}"]) != 1:
                raise RuntimeError(f"Object noun {noun!r} is not a unique profile token")
        positions = [j for j, token in enumerate(prefix) if token in colour_ids]
        if visible is None:
            if positions:
                raise RuntimeError("Bare carrier contains a colour or filler token")
            continue
        expected = [
            tokens[f" {c if show else FILLER}"]
            for c, show in zip(row.profile.colours, visible, strict=True)
        ]
        if [ids[j] for j in positions] != expected:
            raise RuntimeError("Expected exactly two single-token colour/filler positions")
        colour_sites.append(positions)
    if visible is None:
        return PreparedProfile(batch, {"delimiter": batch.positions})
    positions = torch.tensor(colour_sites, device=batch.positions.device)
    return PreparedProfile(
        batch,
        {
            "first": positions[:, 0],
            "second": positions[:, 1],
            "delimiter": batch.positions,
        },
    )


def verify_variant(source: PreparedProfile, variant: PreparedProfile, visible: tuple[bool, bool]):
    """All token IDs, positions and padding must agree outside the hidden colours."""
    s, v = source.batch, variant.batch
    if not torch.equal(s.attention_mask, v.attention_mask) or any(
        not torch.equal(source.sites[site], variant.sites[site]) for site in source.sites
    ):
        raise RuntimeError("Text variant changed position indices or padding")
    expected = torch.zeros_like(s.input_ids, dtype=torch.bool)
    for site, show in zip(SLOTS, visible, strict=True):
        if not show:
            expected[torch.arange(len(expected)), source.sites[site].cpu()] = True
    if not torch.equal(s.input_ids != v.input_ids, expected):
        raise RuntimeError("Text variant differs outside the intended colour positions")


def capture_profile(receiver, source: PreparedProfile, layers: dict[str, Sequence[int]]):
    """Compose the single-position capture helpers in one model forward."""
    states = {}
    items = list(layers.items())

    def capture(index: int) -> ForwardResult:
        if index == len(items):
            return source.batch.run()
        site, indices = items[index]
        result, values = capture_positions(
            receiver.blocks,
            partial(capture, index + 1),
            source.sites[site],
            indices,
        )
        states.update({(site, k): value for k, value in values.items()})
        return result

    return capture(0), states


def graft_profile(receiver, target: PreparedProfile, layer: int, vectors, mode: str):
    run = target.batch.run
    for site, vector in vectors.items():
        run = partial(
            graft_positions, receiver.blocks, run, target.sites[site], layer, vector, mode
        )
    return run()


def audit_row(receiver, prepared: PreparedProfile) -> dict[str, Any]:
    ids = prepared.batch.input_ids[0].tolist()
    sites = {}
    for site, positions in prepared.sites.items():
        position = int(positions[0])
        token_id = ids[position]
        sites[site] = {
            "position": position,
            "token_id": token_id,
            "decoded_token": receiver.tokenizer.decode(
                [token_id], clean_up_tokenization_spaces=False
            ),
        }
    return {
        "rendered": prepared.batch.examples[0]["rendered"],
        "input_ids": ids,
        "attention_mask": prepared.batch.attention_mask[0].tolist(),
        "sites": sites,
    }


def blocking_checks(receiver, source, checks):
    checks["graft_checks"] = {"passed": False, "rows": len(source.batch.positions)}
    suite = check_grafts(receiver.blocks, source.batch)
    checks["graft_checks"].update(
        identity_errors=suite.identity_errors,
        capture_errors=suite.capture_errors,
        zero_change=suite.zero_change,
        transplant_error=suite.transplant_error,
        transplant_baseline_change=suite.transplant_baseline_change,
        passed=suite.zero_change > IDENTITY_ATOL,
    )
    if not checks["graft_checks"]["passed"]:
        raise RuntimeError("Zero-vector graft did not change receiver label logits")


def delimiter_check(receiver, carrier, carrier_baseline, carrier_state, checks, key):
    zero = graft_positions(
        receiver.blocks,
        carrier.batch.run,
        carrier.sites["delimiter"],
        0,
        torch.zeros_like(carrier_state),
        "replace",
    )
    change = logits_change(carrier_baseline.label_logits, zero.label_logits)
    checks[key] = {
        "layer": 0,
        "max_abs_logit_change": change,
        "atol": IDENTITY_ATOL,
        "passed": change > IDENTITY_ATOL,
    }
    if not checks[key]["passed"]:
        raise RuntimeError(f"Zero delimiter graft did not change label logits: {change}")


def colour_checks(receiver, source, carrier, baseline, carrier_baseline, checks):
    _, states = capture_positions(receiver.blocks, source.batch.run, source.sites["first"], (0, 1))
    errors = []
    for offset in (0, -1):
        run = partial(
            graft_positions,
            receiver.blocks,
            carrier.batch.run,
            carrier.sites["first"] + offset,
            0,
            states[0],
            "replace",
        )
        _, captured = capture_positions(receiver.blocks, run, carrier.sites["first"], (1,))
        errors.append(compare_rows(states[1], captured[1]))
    checks["propagation"] = {
        "site": "first",
        "target_layer": 0,
        "later_layer": 1,
        "rows": len(source.batch.positions),
        "relative_atol": RELATIVE_ATOL,
        "max_relative_error": errors[0],
        "earlier_max_relative_error": errors[1],
        "passed": errors[0] <= RELATIVE_ATOL < errors[1],
    }
    if not checks["propagation"]["passed"]:
        raise RuntimeError(
            f"First-colour propagation check failed: correct/earlier errors {errors}"
        )

    checks["known_good"] = {"passed": False, "rows": len(source.batch.positions)}
    block = receiver.blocks[0]
    eligible = torch.arange(len(source.batch.positions), device=carrier.batch.positions.device)
    vectors = {
        site: capture_embedding(block, replace(source.batch, positions=source.sites[site]))
        for site in SLOTS
    }
    errors = []
    for offset in (0, -1):
        target = carrier.batch
        for site, vector in vectors.items():
            run = partial(
                graft_embedding, block, target, carrier.sites[site] + offset, vector, eligible
            )
            target = replace(target, run=run)
        errors.append(logits_change(baseline.label_logits, target.run().label_logits))
    gap = logits_change(baseline.label_logits, carrier_baseline.label_logits)
    checks["known_good"].update(
        max_abs_logit_error=errors[0],
        earlier_max_abs_logit_error=errors[1],
        carrier_full_text_logit_gap=gap,
        atol=IDENTITY_ATOL,
        passed=errors[0] <= IDENTITY_ATOL < min(errors[1], gap),
    )
    if not checks["known_good"]["passed"]:
        raise RuntimeError(
            f"Double embedding swap failed: correct/earlier errors {errors}, carrier gap {gap}"
        )


@dataclass(frozen=True)
class Cell:
    slot: str
    source_layer: int
    target_layer: int
    mode: str
    condition: str
    carrier: str

    @property
    def depth_relation(self) -> str:
        if self.source_layer == self.target_layer:
            return "same"
        if self.source_layer > self.target_layer:
            return "deeper_into_shallower"
        return "shallower_into_deeper"

    @property
    def sites(self) -> tuple[str, ...]:
        if self.slot == "one_slot":
            return ("delimiter",)
        if self.slot == "two_slot":
            return SLOTS
        return (self.slot.removeprefix("colour_slot_"),)

    def fields(self) -> dict[str, Any]:
        return {**asdict(self), "depth_relation": self.depth_relation}


def cells(config: Config) -> list[Cell]:
    grid = [
        Cell("one_slot", k, j, mode, condition, carrier)
        for carrier, k, j, mode, condition in product(
            config.carriers, config.src_layers, config.tgt_layers, MODES, (*CONDITIONS, "random")
        )
        if mode == "replace" or k == j
    ]
    if "filler" in config.carriers:
        grid.extend(
            Cell("two_slot", k, k, mode, condition, "filler")
            for k, mode, condition in product(config.two_slot_layers, MODES, CONDITIONS)
        )
        grid.extend(
            Cell(f"colour_slot_{site}", k, k, mode, "intact", "filler")
            for site, k, mode in product(SLOTS, config.two_slot_layers, MODES)
        )
    return sorted(
        grid,
        key=lambda cell: {
            "colour_slot_first": 0,
            "colour_slot_second": 0,
            "two_slot": 1,
            "one_slot": 2,
        }[cell.slot],
    )


def planned_forwards(config: Config, n_layers: int) -> tuple[int, int]:
    """Exact batched model calls and individual rows, including all checks."""
    n = config.n_profiles
    unequal = n * 3 // 4
    grid = cells(config)
    swapped = sum(cell.condition == "swapped" for cell in grid)
    extra_derangements = sum(cell.condition == "deranged" for cell in grid) * (
        config.n_derangements - 1
    )
    filler = "filler" in config.carriers
    baseline_count = 1 + len(config.carriers) + 2 * filler
    regular = (
        baseline_count + len(grid) - swapped + extra_derangements
        + len(config.carriers) * len(config.tgt_layers)
    )
    # check_grafts, a blocking zero delimiter per carrier, and (filler only) the
    # propagation capture/two grafts and two embedding captures/two swaps.
    checks = len(check_layers(n_layers)) + 4 + len(config.carriers) + 7 * filler
    calls = (
        2 * (ceil(n / config.batch_size) * regular + ceil(unequal / config.batch_size) * swapped)
        + checks
    )
    rows = 2 * (n * regular + unequal * swapped) + min(n, config.batch_size) * checks
    return len(config.seeds) * calls, len(config.seeds) * rows


def donor_rates(summary: dict[str, Any]) -> dict[str, Any]:
    if "source_answer_chosen" in summary:
        differs = summary["source_answer_differs"]
        summary.update(
            donor_follow_rate=summary["source_answer_chosen"] / summary["total"],
            donor_follow_when_differs=(
                summary["source_answer_chosen_when_differs"] / differs if differs else None
            ),
        )
    return summary


def logp_correct(result: ForwardResult, rows: Sequence[Query]) -> Tensor:
    labels = torch.tensor([row.correct_label for row in rows], device=result.label_logits.device)
    return result.label_logits.to(torch.float64).log_softmax(-1).gather(1, labels[:, None])[:, 0]


def pool_scores(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    combined = donor_rates(pool(summaries))
    for key in (
        "mean_logp_correct", "mean_delta_vs_carrier",
        "mean_kl_carrier_to_grafted", "mean_max_abs_label_logit_change",
    ):
        if key in summaries[0]:
            combined[key] = sum(s[key] * s["total"] for s in summaries) / combined["total"]
    return combined


def label_changes(carrier: Tensor, grafted: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row conditional four-label KL and maximum absolute raw logit change."""
    carrier, grafted = carrier.double(), grafted.double()
    p, q = carrier.log_softmax(-1), grafted.log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1).clamp_min(0)
    return kl, (carrier - grafted).abs().amax(-1)


def summarize(
    results: Sequence[ForwardResult],
    queries: Sequence[Sequence[Query]],
    profiles: Sequence[Profile],
    donors: dict[int, int] | None = None,
    carrier_logps: Tensor | None = None,
    carrier_logits: Tensor | None = None,
) -> tuple[dict[str, Any], Tensor]:
    per_query, logps = [], []
    for obj, (result, rows) in enumerate(zip(results, queries, strict=True)):
        donor_labels = [
            row.correct_label
            if donors is None
            else row.candidates.index(profiles[donors[row.profile.id]].colours[obj])
            for row in rows
        ]
        count = AnswerCounts()
        count.add_graft(result, rows, donor_labels, "deranged")
        summary = count.summary(len(rows))
        if donors is None:
            for key in (*SOURCE_COUNTS, "pred_vs_source"):
                del summary[key]
        scores = logp_correct(result, rows)
        logps.append(scores)
        summary["mean_logp_correct"] = float(scores.mean())
        if carrier_logps is not None:
            summary["mean_delta_vs_carrier"] = float((scores - carrier_logps[obj]).mean())
        if carrier_logits is not None:
            kl, change = label_changes(carrier_logits[obj], result.label_logits)
            summary["mean_kl_carrier_to_grafted"] = float(kl.mean())
            summary["mean_max_abs_label_logit_change"] = float(change.mean())
        per_query.append({"object_index": obj, **donor_rates(summary)})
    return {**pool_scores(per_query), "per_query": per_query}, torch.stack(logps)


def paired_differences(intact: Tensor, deranged: Sequence[Tensor], ids: Sequence[int]):
    """Average paired log-probability differences over draws and query roles per profile."""
    differences = intact[None, :, :] - torch.stack(list(deranged))
    means = differences.mean(dim=(0, 1))
    return {
        "mean": float(means.mean()),
        "per_derangement_means": differences.mean(dim=(1, 2)).tolist(),
        "per_profile_means": [
            {"recipient_profile_id": i, "mean": m} for i, m in zip(ids, means.tolist(), strict=True)
        ],
    }


def stream_rows(
    stream: TextIO | None,
    fields,
    results,
    queries,
    scores,
    profiles,
    mapping=None,
    carrier_logps=None,
) -> None:
    if stream is None:
        return
    for obj, (result, rows) in enumerate(zip(results, queries, strict=True)):
        for i, (row, predicted, mass, logp) in enumerate(
            zip(
                rows,
                result.label_logits.argmax(-1).tolist(),
                result.label_mass.tolist(),
                scores[obj].tolist(),
                strict=True,
            )
        ):
            record = {
                **fields,
                "recipient_profile_id": row.profile.id,
                "object_index": obj,
                "candidates": row.candidates,
                "question_template": row.question_template,
                "predicted_label": LABELS[predicted],
                "correct_label": LABELS[row.correct_label],
                "correct": predicted == row.correct_label,
                "label_mass": mass,
                "logp_correct": logp,
            }
            if mapping is not None:
                donor = mapping[row.profile.id]
                record.update(
                    donor_profile_id=donor,
                    donor_label=LABELS[row.candidates.index(profiles[donor].colours[obj])],
                )
            if carrier_logps is not None:
                record["delta_vs_carrier"] = logp - float(carrier_logps[obj, i])
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def probe_split(profiles: Sequence[Profile]) -> list[list[int]]:
    """Four disjoint balanced test folds of complete profile groups."""
    groups = sorted({p.group for p in profiles})
    if len(groups) < 4:
        raise ValueError("Probe requires at least four complete profile groups")
    order = np.random.default_rng(0).permutation(groups)
    return [fold.tolist() for fold in np.array_split(order, 4)]


def ridge_probe(states: Tensor, labels: Tensor, groups: Tensor, split, n_classes: int):
    """Nested group CV with train-only scaling and a within-group permutation null.

    All label permutations share feature-only ridge projection matrices, but
    each independently selects its penalty from the three inner folds.
    """
    x = states.to(torch.float64)
    labels, groups = labels.to(x.device), groups.to(x.device)
    group_rows = torch.stack([
        (groups == group).nonzero().flatten() for group in groups.unique()
    ])
    generator = torch.Generator(device=x.device).manual_seed(0)
    order = torch.rand(
        (PROBE_PERMUTATIONS, *group_rows.shape), generator=generator,
        device=x.device, dtype=x.dtype,
    ).argsort(dim=-1)
    permuted = labels[group_rows.expand(PROBE_PERMUTATIONS, -1, -1).gather(2, order)]
    null_labels = labels.expand(PROBE_PERMUTATIONS, -1).clone()
    null_labels[:, group_rows.flatten()] = permuted.flatten(1)
    all_labels = torch.cat((labels[None], null_labels)).T.contiguous()
    y = torch.nn.functional.one_hot(all_labels, n_classes).to(x.dtype).flatten(1)
    folds = [
        torch.isin(groups, torch.tensor(ids, device=x.device)).nonzero().flatten()
        for ids in split
    ]
    penalties = torch.tensor(RIDGE_LAMBDAS, device=x.device, dtype=x.dtype)

    def correct_counts(train: Tensor, test: Tensor) -> Tensor:
        x_train = x[train]
        mean = x_train.mean(0)
        std = x_train.std(0, unbiased=False)
        std = torch.where(std > 0, std, 1.0)
        centred = (x_train - mean) / std
        gram = centred @ centred.T
        scale = gram.diag().mean().clamp_min(1e-12)
        eye = torch.eye(len(train), device=x.device, dtype=x.dtype)
        cross = centred @ ((x[test] - mean) / std).T
        projection = torch.linalg.solve(
            gram + penalties[:, None, None] * scale * eye,
            cross.expand(len(penalties), -1, -1),
        ).transpose(1, 2)
        # Centre the response and add its unpenalized training mean.
        projection = projection - projection.mean(-1, keepdim=True) + 1 / len(train)
        predictions = (projection @ y[train]).reshape(
            len(penalties), len(test), -1, n_classes
        ).argmax(-1)
        return (predictions == all_labels[test]).sum(1)

    correct = torch.zeros(PROBE_PERMUTATIONS + 1, device=x.device, dtype=torch.long)
    fold_results = []
    for i, test in enumerate(folds):
        inner = [fold for j, fold in enumerate(folds) if j != i]
        validation = sum(
            correct_counts(torch.cat([f for k, f in enumerate(inner) if k != j]), val)
            for j, val in enumerate(inner)
        )
        best = validation.argmax(0)
        refit = torch.cat(inner)
        test_correct = correct_counts(refit, test).gather(0, best[None])[0]
        correct += test_correct
        fold_results.append({
            "test_groups": split[i],
            "n_test": len(test),
            "lambda": RIDGE_LAMBDAS[int(best[0])],
            "validation_accuracy": float(validation[best[0], 0].double() / len(refit)),
            "test_accuracy": float(test_correct[0].double() / len(test)),
        })
    n = len(labels)
    accuracies = correct.double() / n
    accuracy = float(accuracies[0])
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    centre = (accuracy + z**2 / (2 * n)) / denominator
    half_width = z * sqrt(accuracy * (1 - accuracy) / n + z**2 / (4 * n**2)) / denominator
    null = accuracies[1:]
    return {
        "test_accuracy": accuracy,
        "wilson_95": [max(0.0, centre - half_width), min(1.0, centre + half_width)],
        "chance": 1 / n_classes,
        "n_test": n,
        "folds": fold_results,
        "permutation_null": {
            "n_permutations": PROBE_PERMUTATIONS,
            "mean": float(null.mean()),
            "p95": float(null.quantile(0.95)),
            "p_value": (1 + int((correct[1:] >= correct[0]).sum())) / (PROBE_PERMUTATIONS + 1),
        },
    }


def measure_probes(bank, carrier_banks, profiles, device, config, output):
    split = probe_split(profiles)
    groups = torch.tensor([p.group for p in profiles], device=device)
    first, second = [
        torch.tensor([COLOURS.index(p.colours[obj]) for p in profiles], device=device)
        for obj in range(2)
    ]
    targets = {"first": (first, 4), "second": (second, 4), "pair": (4 * first + second, 16)}

    def classify(states):
        states = states.to(device)
        return {
            name: ridge_probe(states, labels, groups, split, n_classes)
            for name, (labels, n_classes) in targets.items()
        }

    output.update(
        split=split,
        lambda_candidates=RIDGE_LAMBDAS,
        source_delimiter={},
        source_first_colour={},
        carrier_delimiter={},
    )
    for k in sorted(set(config.src_layers) | {0}):
        output["source_first_colour"][k] = classify(bank["first", k])
    good = output["source_first_colour"][0]["first"]["test_accuracy"]
    output["known_good"] = {
        "accuracy": good,
        "threshold": CONTROL_THRESHOLD,
        "passed": good >= CONTROL_THRESHOLD,
        "token_identity": True,
        "by_construction": True,
    }
    if not output["known_good"]["passed"]:
        raise RuntimeError(f"First-colour block-0 probe accuracy {good} below {CONTROL_THRESHOLD}")
    for k in config.src_layers:
        output["source_delimiter"][k] = classify(bank["delimiter", k])
    for carrier, states in carrier_banks.items():
        by_layer = output["carrier_delimiter"][carrier] = {}
        for k in config.src_layers:
            features = torch.cat(states[k])
            # Complete groups share identical pre-query text and batch padding.
            constant = all(
                torch.equal(chunk, chunk[0].expand_as(chunk)) for chunk in features.split(16)
            )
            by_layer[k] = {"by_construction": constant, "blocking": False, **classify(features)}

    layers = sorted(config.src_layers)
    middle = layers[len(layers) // 2]
    features = bank["delimiter", middle].to(device=device, dtype=torch.float64)
    amplitude_unit = features.std(0, unbiased=False).mean()
    generator = torch.Generator(device=features.device).manual_seed(1)
    directions = torch.randn(
        features.shape[1], 4, device=features.device, dtype=features.dtype, generator=generator
    )
    code = torch.linalg.qr(directions, mode="reduced").Q.T * sqrt(features.shape[1])
    baseline = output["source_delimiter"][middle]["first"]
    sensitivity = []
    for amplitude in (0.25, 0.5, 1.0, 2.0):
        planted = features + amplitude * amplitude_unit * code[first]
        sensitivity.append({
            "amplitude": amplitude,
            **ridge_probe(planted, first, groups, split, 4),
        })
    output["sensitivity"] = {
        "layer": middle,
        "mean_dimension_std": float(amplitude_unit),
        "baseline": baseline,
        "baseline_detectable": baseline["permutation_null"]["p_value"] <= 0.05,
        "amplitudes": sensitivity,
        "smallest_detected_amplitude": next((
            item["amplitude"] for item in sensitivity
            if item["permutation_null"]["p_value"] <= 0.05 and amplitude_unit > 0
        ), None),
    }


@torch.no_grad()
def measure_seed(
    receiver, config, seed, profiles, tokens, checks, tokenization_audit, probes, stream
):
    queries = seed_queries(profiles, seed)
    donors = donor_profiles(profiles, seed)
    deranged = derangements(profiles, seed, config.n_derangements)
    filler = "filler" in config.carriers
    capture_layers = {
        "delimiter": config.src_layers,
        "first": tuple(sorted(set(config.src_layers) | {0})),
    }
    if filler:
        capture_layers["first"] = tuple(
            sorted(set(capture_layers["first"]) | set(config.two_slot_layers))
        )
        capture_layers["second"] = config.two_slot_layers
    bank_parts: dict[tuple[str, int], list[Tensor]] = {
        (site, k): [] for site, layers in capture_layers.items() for k in layers
    }
    carrier_banks = {carrier: {k: [] for k in config.src_layers} for carrier in config.carriers}
    bank_profile_ids = []
    carrier_names = {
        carrier: "carrier" if carrier == "filler" else "carrier_bare" for carrier in config.carriers
    }
    baseline_names = ["full_text", *carrier_names.values()]
    if filler:
        baseline_names.extend(BASELINES[2:])
    baseline_parts = {name: [[], []] for name in baseline_names}
    targets = {carrier: [[], []] for carrier in config.carriers}
    zero_changes = {
        carrier: {k: [] for k in config.tgt_layers} for carrier in config.carriers
    }
    absolute_errors = {site: dict.fromkeys(layers, 0.0) for site, layers in capture_layers.items()}
    relative_errors = {site: dict.fromkeys(layers, 0.0) for site, layers in capture_layers.items()}
    checks["query_invariance"] = {
        "passed": False,
        "relative_atol": RELATIVE_ATOL,
        "max_abs_errors": absolute_errors,
        "max_relative_errors": relative_errors,
        "profiles_checked": 0,
    }
    if "bare" in config.carriers:
        checks["bare_skipped"] = {
            "checks": ["verify_variant", "propagation", "known_good", "two_slot", "colour_slot"],
            "reason": "Bare carrier has no colour-token sites or position-matched text variant",
        }
    # Evaluate baselines and verify every profile's causal state before recording cells.
    for group_index, paired in enumerate(
        zip(*(batches(q, config.batch_size) for q in queries), strict=True)
    ):
        for obj, rows in enumerate(paired):
            source = prepare_rows(receiver, rows, (True, True), tokens)
            full, actual = capture_profile(receiver, source, capture_layers)
            first_batch = obj == 0 and group_index == 0
            audit = first_batch and not tokenization_audit
            if audit:
                tokenization_audit.update(seed=seed, source=audit_row(receiver, source))
            if obj == 0:
                reference = actual
                for key, state in reference.items():
                    bank_parts[key].append(state.cpu())
                bank_profile_ids.extend(row.profile.id for row in rows)
                if first_batch:
                    blocking_checks(receiver, source, checks)
            else:
                for (site, k), state in reference.items():
                    absolute = logits_change(state, actual[site, k])
                    absolute_errors[site][k] = max(absolute_errors[site][k], absolute)
                    relative = compare_rows(state, actual[site, k])
                    relative_errors[site][k] = max(relative_errors[site][k], relative)
                    if relative > RELATIVE_ATOL:
                        raise RuntimeError(
                            f"{site} query-invariance failed at block {k}: {relative}"
                        )
                checks["query_invariance"]["profiles_checked"] += len(rows)
            baseline_parts["full_text"][obj].append(full)
            for carrier in config.carriers:
                visible = (False, False) if carrier == "filler" else None
                target = prepare_rows(receiver, rows, visible, tokens)
                if visible is not None:
                    verify_variant(source, target, visible)
                if audit:
                    tokenization_audit[carrier] = audit_row(receiver, target)
                capture = obj == 0 and not probes
                layers = set(config.tgt_layers)
                if capture:
                    layers.update(config.src_layers)
                if first_batch:
                    layers.add(0)
                baseline, states = capture_positions(
                    receiver.blocks, target.batch.run, target.sites["delimiter"], sorted(layers)
                )
                if capture:
                    for k in config.src_layers:
                        carrier_banks[carrier][k].append(states[k].cpu())
                if first_batch:
                    key = "delimiter_zero" if carrier == "filler" else "delimiter_zero_bare"
                    delimiter_check(receiver, target, baseline, states[0], checks, key)
                    if carrier == "filler":
                        colour_checks(receiver, source, target, full, baseline, checks)
                for k in config.tgt_layers:
                    zero = graft_profile(
                        receiver, target, k, {"delimiter": torch.zeros_like(states[k])}, "replace"
                    )
                    _, change = label_changes(baseline.label_logits, zero.label_logits)
                    zero_changes[carrier][k].append(change.cpu())
                name = carrier_names[carrier]
                baseline_parts[name][obj].append(baseline)
                targets[carrier][obj].append((rows, target))
            if filler:
                for name, visible in zip(BASELINES[2:], TEXT_SLOTS[2:], strict=True):
                    variant = prepare_rows(receiver, rows, visible, tokens)
                    verify_variant(source, variant, visible)
                    baseline_parts[name][obj].append(variant.batch.run())
    checks["query_invariance"]["passed"] = True
    checks["delimiter_zero_by_layer"] = {
        carrier: {
            k: {
                "blocking": False,
                "n": len(changes),
                "mean_max_abs_label_logit_change": float(changes.mean()),
                "max_abs_logit_change": float(changes.max()),
            }
            for k, parts in by_layer.items()
            for changes in (torch.cat(parts),)
        }
        for carrier, by_layer in zero_changes.items()
    }
    baselines, baseline_logps, baseline_logits = {}, {}, {}
    for name, per_query in baseline_parts.items():
        results = [concatenate(parts) for parts in per_query]
        baselines[name], baseline_logps[name] = summarize(results, queries, profiles)
        baseline_logits[name] = torch.stack([r.label_logits for r in results])
        stream_rows(
            stream,
            {"seed": seed, "baseline": name},
            results,
            queries,
            baseline_logps[name],
            profiles,
        )
    for carrier, name in carrier_names.items():
        chance = baselines[name]
        checks["known_bad" if carrier == "filler" else "known_bad_bare"] = {
            "blocking": False,
            "by_construction": True,
            "accuracy": chance["accuracy"],
            "n": chance["total"],
            "per_query": [
                {"n": q["total"], "accuracy": q["accuracy"]} for q in chance["per_query"]
            ],
        }
    bank = {key: torch.cat(parts) for key, parts in bank_parts.items()}
    if not bank_profile_ids == [row.profile.id for row in queries[0]] == list(range(len(profiles))):
        raise RuntimeError("Source state bank profile order does not match recipient queries")
    if not probes:
        measure_probes(bank, carrier_banks, profiles, receiver.device, config, probes)
    generator = torch.Generator().manual_seed(seed)
    random_bank = {k: random_matched(bank["delimiter", k], generator) for k in config.src_layers}
    swapped_queries = [[row for row in q if row.profile.id in donors["swapped"]] for q in queries]
    swapped_targets = {
        carrier: [
            [
                (rows, prepare_rows(receiver, rows, visible, tokens))
                for rows in batches(q, config.batch_size)
            ]
            for q in swapped_queries
        ]
        for carrier, visible in (("filler", (False, False)), ("bare", None))
        if carrier in config.carriers
    }
    measurements, intact_logps = [], {}
    if filler:
        checks["colour_slot_known_good"] = {}
    for cell in cells(config):
        condition = cell.condition
        mappings = deranged if condition == "deranged" else [donors.get(condition)]
        is_swapped = condition == "swapped"
        selected_queries = swapped_queries if is_swapped else queries
        selected_targets = (swapped_targets if is_swapped else targets)[cell.carrier]
        ids = [row.profile.id for row in selected_queries[0]]
        carrier_scores = baseline_logps[carrier_names[cell.carrier]][:, ids]
        carrier_logits = baseline_logits[carrier_names[cell.carrier]][:, ids]
        summaries, score_draws = [], []
        for draw, mapping in enumerate(mappings):
            parts = [[], []]
            for obj, target_batches in enumerate(selected_targets):
                for rows, target in target_batches:
                    row_ids = [row.profile.id for row in rows]
                    if mapping is None:
                        vectors = {"delimiter": random_bank[cell.source_layer][row_ids]}
                    else:
                        selected = [mapping[i] for i in row_ids]
                        vectors = {
                            site: bank[site, cell.source_layer][selected] for site in cell.sites
                        }
                    vectors = {
                        site: vector.to(target.batch.positions.device)
                        for site, vector in vectors.items()
                    }
                    parts[obj].append(
                        graft_profile(receiver, target, cell.target_layer, vectors, cell.mode)
                    )
            results = [concatenate(p) for p in parts]
            summary, scores = summarize(
                results, selected_queries, profiles, mapping, carrier_scores, carrier_logits
            )
            summaries.append(summary)
            score_draws.append(scores)
            fields = {"seed": seed, **cell.fields()}
            if condition == "deranged":
                fields["derangement_index"] = draw
            stream_rows(
                stream, fields, results, selected_queries, scores, profiles, mapping, carrier_scores
            )
        per_query = [
            {"object_index": obj, **pool_scores([s["per_query"][obj] for s in summaries])}
            for obj in range(2)
        ]
        summary = {**pool_scores(per_query), "per_query": per_query}
        if condition == "intact":
            intact_logps[cell] = score_draws[0]
        elif condition == "deranged":
            summary["paired_intact_minus_deranged"] = paired_differences(
                intact_logps[replace(cell, condition="intact")], score_draws, ids
            )
        if condition.startswith("single_change_"):
            changed = 0 if condition == "single_change_first" else 1
            for obj, q in enumerate(summary["per_query"]):
                q["query_relation"] = "changed" if obj == changed else "unchanged"
        if (
            cell.slot.startswith("colour_slot_")
            and cell.source_layer == 0
            and cell.mode == "replace"
        ):
            obj = SLOTS.index(cell.sites[0])
            accuracy = summary["per_query"][obj]["accuracy"]
            checks["colour_slot_known_good"][cell.slot] = {
                "accuracy": accuracy,
                "threshold": CONTROL_THRESHOLD,
                "passed": accuracy >= CONTROL_THRESHOLD,
            }
            if accuracy < CONTROL_THRESHOLD:
                raise RuntimeError(
                    f"{cell.slot} block-0 accuracy {accuracy} below {CONTROL_THRESHOLD}"
                )
        measurements.append({**cell.fields(), **summary})
    return {"baselines": baselines, "cells": measurements}


def code_sha256() -> dict[str, str]:
    root = Path(__file__).parent
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def require_new_outputs(config: Config) -> None:
    require_new_output(config.out)
    if config.rows_out and (Path(config.rows_out).exists() or Path(config.rows_out).is_symlink()):
        raise FileExistsError(f"Row output already exists: {config.rows_out}")


def run_twoobj(config: Config, receiver: NameposBackend) -> dict[str, Any]:
    config.validate()
    require_new_outputs(config)
    n_layers = len(receiver.blocks)
    if n_layers < 1 or ("filler" in config.carriers and n_layers < 2):
        raise ValueError("Expected receiver blocks (at least two for filler propagation check)")
    control_layers = config.two_slot_layers if "filler" in config.carriers else (0,)
    if max(*config.src_layers, *config.tgt_layers, *control_layers) >= n_layers:
        raise ValueError("Requested layer outside receiver block range")
    forwards, row_forwards = planned_forwards(config, n_layers)
    print(f"Planned forward passes: {forwards} ({row_forwards} individual rows)", flush=True)
    profiles = generate_profiles(config.n_profiles)
    result: dict[str, Any] = {
        "schema_version": 3,
        "complete": False,
        "config": asdict(config),
        "receiver_revision": config.receiver_rev,
        "receiver": {"n_layers": n_layers, **receiver.metadata()},
        "code_sha256": code_sha256(),
        "labels": LABELS,
        "profiles": [asdict(p) for p in profiles],
        "layer_convention": "zero-based raw block output",
        "two_slot_layers": control_layers if "filler" in config.carriers else (),
        "delimiter": DELIMITER,
        "filler": FILLER,
        "planned_forward_passes": forwards,
        "planned_row_forwards": row_forwards,
        "tokenization_audit": {},
        "probes": {},
        "reading_notes": (
            "The 0.625 ceiling holds for a four-symbol text channel only; an unrestricted token "
            "could encode all 16 pairs. This is a self-graft of the receiver's own states. "
            "A positive result shows one position can carry two bindings for this receiver; "
            "it does not establish that a cross-model bridge works. Seeds resample query phrasing "
            "and candidate order over a shared pool of source profiles and are not independent "
            "replications and share donor states. Both queries reuse the same donor vector. "
            "Probes are computed once on the first seed's causal states; they do not depend "
            "on the query seed. Ridge tests linear decodability on held-out noun/template groups, "
            "using four outer folds (all profiles tested once), with lambda chosen by three "
            "inner group folds and refit on the outer training groups. Features are centred and "
            "scaled on each training split; lambda scales its mean Gram diagonal. Ties select "
            "the first candidate. The Wilson interval uses pooled held-out predictions. "
            "The empirical known-bad is the within-group permutation null (200 permutations, "
            "each repeating nested selection). The block-0 colour-token known-good is "
            "token_identity and by_construction; it validates wiring. Carrier delimiter probes "
            "are by_construction given constant within-group states. The sensitivity control "
            "adds a rank-four orthogonal code to real middle source block delimiter states, "
            "with per-row RMS in units of their mean dimension standard deviation. "
            "Detection uses the permutation p-value <= 0.05. If the unplanted baseline "
            "already passes this criterion, the smallest significant planted amplitude "
            "does not isolate the added code's detection limit. "
            "For a one-slot graft null, a positive probe establishes linear decodability. "
            "Unchanged label logits support insensitivity to the tested graft; changed logits "
            "with floor accuracy indicate an effect without correct binding recovery. A zero "
            "graft tests sensitivity to removing the carrier delimiter state. "
            "A negative probe "
            "supports 'not written' only in the sense of no detected linearly decodable code; "
            "nonlinear codes or inadequate probe power remain possible. A probe cannot establish "
            "causal use, and transplant failure can also reflect position/depth mismatch or "
            "distribution shift. Candidate order is shared "
            "within each factorial group and query role to keep the missing colour uniform. "
            "Carrier accuracy and the hidden-object accuracy of each one-colour text condition "
            "are 0.25 by construction: identical prompts have balanced labels, so no position "
            "bias can leak the hidden colour. Only the visible-object side (expected 1.0) of "
            "each one-colour condition is empirical. Interval units are the source profile "
            "and the (seed, group, object) cell, not the row. "
            "Derangements sample distinct nonzero shifts of both colour coordinates within "
            "each complete group, after independently randomizing each coordinate's colour "
            "order. Every draw is a bijection changing both colours, with distinct donors "
            "per recipient across draws. Draws are not replications. "
            "Deranged tables pool all draws; paired logp differences use the same recipient query "
            "and are averaged across the two query roles and draws within recipient_profile_id, "
            "the receiving profile (formerly source_profile_id). "
            "The four-label log-softmax is conditional on the four labels. Carrier deltas use "
            "the corresponding carrier and same recipient query. KL is carrier || grafted "
            "over the four conditional label probabilities. The logit change is the mean of "
            "the per-row maximum absolute raw label-logit difference. Non-blocking zero "
            "delimiter grafts measure this change at every target layer for each carrier "
            "over all recipient rows and query roles. "
            "To keep the default forward budget below 60000, add_norm is diagonal-only; "
            "replace covers the full Cartesian block grid. Bare has no colour sites. "
            "Donor labels refer to the donor colour in the recipient's candidate order. "
            "Tables use predicted labels as rows and own correct or donor labels as columns. "
            "object_index 0 is the first object and 1 is the second."
        ),
        "per_seed": [],
    }
    result["token_ids"] = verify_tokens(receiver)
    row_context = (
        gzip.open(config.rows_out, "xt", encoding="utf-8") if config.rows_out else nullcontext(None)
    )
    with row_context as stream:
        for seed in config.seeds:
            checks: dict[str, Any] = {}
            start = time.perf_counter()
            try:
                measurement = measure_seed(
                    receiver,
                    config,
                    seed,
                    profiles,
                    result["token_ids"],
                    checks,
                    result["tokenization_audit"],
                    result["probes"],
                    stream,
                )
                if stream is not None:
                    stream.write(json.dumps({"seed_complete": seed}) + "\n")
                    stream.flush()
            except Exception as exc:
                result["failed_seed"] = {
                    "seed": seed, "checks": checks, "error": str(exc),
                    "rows_partial": stream is not None,
                }
                write_partial(config.out, result)
                raise
            elapsed = time.perf_counter() - start
            seed_forwards = forwards // len(config.seeds)
            rate = seed_forwards / elapsed
            print(f"Seed {seed}: {elapsed:.3f}s, {rate:.3f} batched forwards/second", flush=True)
            result["per_seed"].append(
                {
                    "seed": seed,
                    "checks": checks,
                    **measurement,
                    "wall_time_seconds": elapsed,
                    "batched_forwards": seed_forwards,
                    "batched_forwards_per_second": rate,
                }
            )
            write_partial(config.out, result)
    result["complete"] = True
    return result


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "receiver-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--n-profiles", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--seeds", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--src-layers", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--tgt-layers", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-derangements", type=int, default=4)
    parser.add_argument("--carriers", nargs="+", choices=CARRIERS, default=CARRIERS)
    parser.add_argument("--rows-out", help="Optional gzip JSONL row records (new file)")
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args(argv))
    if args["smoke"]:
        for name, default in {
            "seeds": (0,),
            "n_profiles": 64,
            "src_layers": (0,),
            "tgt_layers": (0,),
        }.items():
            args.setdefault(name, default)
    for name in ("seeds", "src_layers", "tgt_layers", "carriers"):
        if name in args:
            args[name] = tuple(args[name])
    config = Config(**args)
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    require_new_outputs(config)
    receiver = TwoObjBackend(config.receiver, config.receiver_rev, config.device)
    write_final(config.out, run_twoobj(config, receiver))


if __name__ == "__main__":
    main()
