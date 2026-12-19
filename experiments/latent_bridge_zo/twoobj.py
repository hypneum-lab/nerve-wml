"""Receiver-only self-graft of two colour bindings at one pre-query position."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import product
from math import ceil
from pathlib import Path
from typing import Any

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
from .posctl import SOURCE_COUNTS, AnswerCounts, PosctlBackend, baseline_summary, concatenate, pool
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
TGT_LAYERS = (0, 2, 4, 6, 8)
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

    @property
    def two_slot_layers(self) -> tuple[int, ...]:
        return (0,) if self.smoke else TWO_SLOT_LAYERS

    def validate(self) -> None:
        minimum = 16 if self.smoke else 208
        if not minimum <= self.n_profiles <= MAX_PROFILES or self.n_profiles % 16:
            raise ValueError(f"n-profiles must be a multiple of 16 in [{minimum}, {MAX_PROFILES}]")
        if self.batch_size < 2:
            raise ValueError("Batch size must be at least two")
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

    def prompt(self, visible: tuple[bool, bool]) -> Prompt:
        a, b = self.profile.nouns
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
        return Prompt(content, DELIMITER, len(profile) + 1)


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
    donors: dict[str, dict[int, int]] = {condition: {} for condition in CONDITIONS}
    for group in batches(profiles, 16):
        by_colour = {p.colours: p.id for p in group}
        ids = rng.permutation([p.id for p in group]).tolist()
        donors["deranged"].update(zip(ids, ids[1:] + ids[:1], strict=True))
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
    visible: tuple[bool, bool],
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
        expected = [
            tokens[f" {c if show else FILLER}"]
            for c, show in zip(row.profile.colours, visible, strict=True)
        ]
        if [ids[j] for j in positions] != expected:
            raise RuntimeError("Expected exactly two single-token colour/filler positions")
        colour_sites.append(positions)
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


def blocking_checks(receiver, source, carrier, baseline, carrier_baseline, carrier_state, checks):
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
    zero = graft_positions(
        receiver.blocks, carrier.batch.run, carrier.sites["delimiter"],
        0, torch.zeros_like(carrier_state), "replace",
    )
    change = logits_change(carrier_baseline.label_logits, zero.label_logits)
    checks["delimiter_zero"] = {
        "layer": 0, "max_abs_logit_change": change,
        "atol": IDENTITY_ATOL, "passed": change > IDENTITY_ATOL,
    }
    if not checks["delimiter_zero"]["passed"]:
        raise RuntimeError(f"Zero delimiter graft did not change label logits: {change}")

    _, states = capture_positions(
        receiver.blocks, source.batch.run, source.sites["first"], (0, 1)
    )
    errors = []
    for offset in (0, -1):
        run = partial(
            graft_positions, receiver.blocks, carrier.batch.run,
            carrier.sites["first"] + offset, 0, states[0], "replace",
        )
        _, captured = capture_positions(receiver.blocks, run, carrier.sites["first"], (1,))
        errors.append(compare_rows(states[1], captured[1]))
    checks["propagation"] = {
        "site": "first", "target_layer": 0, "later_layer": 1,
        "rows": len(source.batch.positions), "relative_atol": RELATIVE_ATOL,
        "max_relative_error": errors[0], "earlier_max_relative_error": errors[1],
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
        max_abs_logit_error=errors[0], earlier_max_abs_logit_error=errors[1],
        carrier_full_text_logit_gap=gap, atol=IDENTITY_ATOL,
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


def cells(config: Config) -> list[Cell]:
    return [
        Cell("one_slot", k, j, mode, condition)
        for k, j, mode, condition in product(
            config.src_layers, config.tgt_layers, MODES, (*CONDITIONS, "random")
        )
    ] + [
        Cell("two_slot", k, k, mode, condition)
        for k, mode, condition in product(config.two_slot_layers, MODES, CONDITIONS)
    ]


def planned_forwards(config: Config, n_layers: int) -> tuple[int, int]:
    """Exact number of batched model calls and individual rows run, including checks."""
    n = config.n_profiles
    unequal = n * 3 // 4
    grid = cells(config)
    swapped = sum(cell.condition == "swapped" for cell in grid)
    regular = len(BASELINES) + len(grid) - swapped
    # check_grafts, delimiter zero, propagation capture and two grafts,
    # two embedding captures and two simultaneous embedding swaps.
    checks = len(check_layers(n_layers)) + 4 + 1 + 3 + 4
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


def summarize(
    results: Sequence[ForwardResult],
    queries: Sequence[Sequence[Query]],
    profiles: Sequence[Profile],
    donors: dict[int, int] | None = None,
) -> dict[str, Any]:
    per_query, records = [], []
    for obj, (result, rows) in enumerate(zip(results, queries, strict=True)):
        baseline = baseline_summary(result, list(rows))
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
        per_query.append({"object_index": obj, **donor_rates(summary)})
        for record, row, donor_label in zip(baseline["rows"], rows, donor_labels, strict=True):
            record.update(source_profile_id=row.profile.id, object_index=obj)
            if donors is not None:
                record.update(
                    donor_profile_id=donors[row.profile.id], donor_label=LABELS[donor_label]
                )
            records.append(record)
    return {**donor_rates(pool(per_query)), "per_query": per_query, "rows": records}


@torch.no_grad()
def measure_seed(receiver, config, seed, profiles, tokens, checks, tokenization_audit):
    queries = seed_queries(profiles, seed)
    donors = donor_profiles(profiles, seed)
    capture_layers = {
        "delimiter": config.src_layers,
        **dict.fromkeys(SLOTS, config.two_slot_layers),
    }
    bank_parts: dict[tuple[str, int], list[Tensor]] = {
        (site, k): [] for site, layers in capture_layers.items() for k in layers
    }
    bank_profile_ids = []
    baseline_parts = {name: [[], []] for name in BASELINES}
    targets: list[list[tuple[Sequence[Query], PreparedProfile]]] = [[], []]
    absolute_errors = {
        site: dict.fromkeys(layers, 0.0) for site, layers in capture_layers.items()
    }
    relative_errors = {
        site: dict.fromkeys(layers, 0.0) for site, layers in capture_layers.items()
    }
    checks["query_invariance"] = {
        "passed": False,
        "relative_atol": RELATIVE_ATOL,
        "max_abs_errors": absolute_errors,
        "max_relative_errors": relative_errors,
        "profiles_checked": 0,
    }
    # Evaluate baselines and verify every profile's causal state before recording cells.
    for group_index, paired in enumerate(
        zip(*(batches(q, config.batch_size) for q in queries), strict=True)
    ):
        for obj, rows in enumerate(paired):
            variants = [prepare_rows(receiver, rows, visible, tokens) for visible in TEXT_SLOTS]
            source, carrier = variants[:2]
            for variant, visible in zip(variants[1:], TEXT_SLOTS[1:], strict=True):
                verify_variant(source, variant, visible)
            if obj == 0:
                if group_index == 0 and not tokenization_audit:
                    tokenization_audit.update(
                        seed=seed, source=audit_row(receiver, source),
                        carrier=audit_row(receiver, carrier),
                    )
                full, reference = capture_profile(receiver, source, capture_layers)
                for key, state in reference.items():
                    bank_parts[key].append(state.cpu())
                bank_profile_ids.extend(row.profile.id for row in rows)
                if group_index == 0:
                    carrier_baseline, carrier_states = capture_positions(
                        receiver.blocks, carrier.batch.run, carrier.sites["delimiter"], (0,)
                    )
                    blocking_checks(
                        receiver, source, carrier, full, carrier_baseline, carrier_states[0], checks
                    )
                else:
                    carrier_baseline = carrier.batch.run()
            else:
                full, actual = capture_profile(receiver, source, capture_layers)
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
                carrier_baseline = carrier.batch.run()
            baseline_parts["full_text"][obj].append(full)
            baseline_parts["carrier"][obj].append(carrier_baseline)
            for name, variant in zip(BASELINES[2:], variants[2:], strict=True):
                baseline_parts[name][obj].append(variant.batch.run())
            targets[obj].append((rows, carrier))
    checks["query_invariance"]["passed"] = True
    baselines = {
        name: summarize([concatenate(parts) for parts in per_query], queries, profiles)
        for name, per_query in baseline_parts.items()
    }
    chance = baselines["carrier"]
    checks["known_bad"] = {
        "blocking": False,
        "by_construction": True,
        "accuracy": chance["accuracy"],
        "n": chance["total"],
        "per_query": [{"n": q["total"], "accuracy": q["accuracy"]} for q in chance["per_query"]],
    }
    bank = {key: torch.cat(parts) for key, parts in bank_parts.items()}
    assert bank_profile_ids == [row.profile.id for row in queries[0]] == list(range(len(profiles)))
    generator = torch.Generator().manual_seed(seed)
    random_bank = {k: random_matched(bank["delimiter", k], generator) for k in config.src_layers}
    swapped_queries = [[row for row in q if row.profile.id in donors["swapped"]] for q in queries]
    swapped_targets = [
        [
            (rows, prepare_rows(receiver, rows, (False, False), tokens))
            for rows in batches(q, config.batch_size)
        ]
        for q in swapped_queries
    ]
    measurements = []
    for cell in cells(config):
        condition = cell.condition
        mapping = donors.get(condition)
        is_swapped = condition == "swapped"
        parts = [[], []]
        for obj, target_batches in enumerate(swapped_targets if is_swapped else targets):
            for rows, target in target_batches:
                ids = [row.profile.id for row in rows]
                sites = ("delimiter",) if cell.slot == "one_slot" else SLOTS
                if mapping is None:
                    vectors = {"delimiter": random_bank[cell.source_layer][ids]}
                else:
                    selected = [mapping[i] for i in ids]
                    vectors = {site: bank[site, cell.source_layer][selected] for site in sites}
                vectors = {
                    site: vector.to(target.batch.positions.device)
                    for site, vector in vectors.items()
                }
                parts[obj].append(
                    graft_profile(receiver, target, cell.target_layer, vectors, cell.mode)
                )
        summary = summarize(
            [concatenate(p) for p in parts],
            swapped_queries if is_swapped else queries,
            profiles,
            mapping,
        )
        if condition.startswith("single_change_"):
            changed = 0 if condition == "single_change_first" else 1
            for obj, q in enumerate(summary["per_query"]):
                q["query_relation"] = "changed" if obj == changed else "unchanged"
        measurements.append({**asdict(cell), **summary})
    return {
        "baselines": baselines,
        "cells": measurements,
        "queries": [
            [
                {
                    "source_profile_id": row.profile.id,
                    "candidates": row.candidates,
                    "question_template": row.question_template,
                }
                for row in q
            ]
            for q in queries
        ],
        "donor_profiles": donors,
    }


def code_sha256() -> dict[str, str]:
    root = Path(__file__).parent
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def run_twoobj(config: Config, receiver: NameposBackend) -> dict[str, Any]:
    config.validate()
    require_new_output(config.out)
    n_layers = len(receiver.blocks)
    if n_layers < 2:
        raise ValueError("Propagation check requires at least two receiver blocks")
    if max(*config.src_layers, *config.tgt_layers, *config.two_slot_layers) >= n_layers:
        raise ValueError("Requested layer outside receiver block range")
    forwards, row_forwards = planned_forwards(config, n_layers)
    print(f"Planned forward passes: {forwards} ({row_forwards} individual rows)", flush=True)
    profiles = generate_profiles(config.n_profiles)
    result: dict[str, Any] = {
        "schema_version": 1,
        "complete": False,
        "config": asdict(config),
        "receiver_revision": config.receiver_rev,
        "receiver": {"n_layers": n_layers, **receiver.metadata()},
        "code_sha256": code_sha256(),
        "labels": LABELS,
        "profiles": [asdict(p) for p in profiles],
        "layer_convention": "zero-based raw block output",
        "two_slot_layers": config.two_slot_layers,
        "delimiter": DELIMITER,
        "filler": FILLER,
        "planned_forward_passes": forwards,
        "planned_row_forwards": row_forwards,
        "tokenization_audit": {},
        "reading_notes": (
            "The 0.625 ceiling holds for a four-symbol text channel only; an unrestricted token "
            "could encode all 16 pairs. This is a self-graft of the receiver's own states. "
            "A positive result shows one position can carry two bindings for this receiver; "
            "it does not establish that a cross-model bridge works. Seeds resample query phrasing "
            "and candidate order over a shared pool of source profiles and are not independent "
            "replications. Both queries reuse the same donor vector. Candidate order is shared "
            "within each factorial group and query role to keep the missing colour uniform. "
            "Carrier accuracy and the hidden-object accuracy of each one-colour text condition "
            "are 0.25 by construction: identical prompts have balanced labels, so no position "
            "bias can leak the hidden colour. Only the visible-object side (expected 1.0) of "
            "each one-colour condition is empirical. Interval units are the source profile "
            "and the (seed, group, object) cell, not the row. "
            "Deranged donors are a permutation within the same object-pair/template group. "
            "Donor labels refer to the donor colour in the recipient's candidate order. "
            "Tables use predicted labels as rows and own correct or donor labels as columns. "
            "object_index 0 is the first object and 1 is the second."
        ),
        "per_seed": [],
    }
    result["token_ids"] = verify_tokens(receiver)
    for seed in config.seeds:
        checks: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            measurement = measure_seed(
                receiver, config, seed, profiles, result["token_ids"], checks,
                result["tokenization_audit"],
            )
        except Exception as exc:
            result["failed_seed"] = {"seed": seed, "checks": checks, "error": str(exc)}
            write_partial(config.out, result)
            raise
        elapsed = time.perf_counter() - start
        seed_forwards = forwards // len(config.seeds)
        rate = seed_forwards / elapsed
        print(f"Seed {seed}: {elapsed:.3f}s, {rate:.3f} batched forwards/second", flush=True)
        result["per_seed"].append({
            "seed": seed, "checks": checks, **measurement,
            "wall_time_seconds": elapsed, "batched_forwards": seed_forwards,
            "batched_forwards_per_second": rate,
        })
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
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args(argv))
    if args["smoke"]:
        for name, default in {
            "seeds": (0,), "n_profiles": 32, "src_layers": (0,), "tgt_layers": (0,),
        }.items():
            args.setdefault(name, default)
    for name in ("seeds", "src_layers", "tgt_layers"):
        if name in args:
            args[name] = tuple(args[name])
    config = Config(**args)
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    require_new_output(config.out)
    receiver = TwoObjBackend(config.receiver, config.receiver_rev, config.device)
    write_final(config.out, run_twoobj(config, receiver))


if __name__ == "__main__":
    main()
