"""Receiver-only positive control for the stage-b final-token self-graft map.

The donor sees the full text (target and candidate list). In the deranged
condition following the source means copying the source episode's predicted
letter, not its target identity: candidate order differs between episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .episodes import LABELS, Episode, derange_targets, generate_episodes, stage_rng
from .graft import (
    IDENTITY_ATOL,
    MODES,
    ForwardResult,
    PreparedBatch,
    capture_states,
    check_grafts,
    check_layers,
    graft_forward,
)
from .hf_backend import HFBackend
from .namepos import require_new_output, write_final
from .stage0 import Backend, PredictionCounts, batches, layer_grid, write_partial

CONDITIONS = ("intact", "deranged")
SOURCE_COUNTS = (
    "source_answer_chosen",
    "source_answer_differs",
    "source_answer_chosen_when_differs",
)
TABLE_COUNTS = ("pred_vs_correct", "pred_vs_source")


class PosctlBackend(HFBackend):
    def __init__(self, path: str, revision: str, device: str) -> None:
        tokenizer_path = Path(path) / "tokenizer.json"
        digest = hashlib.sha256()
        size = 0
        try:
            with tokenizer_path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    size += len(chunk)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Receiver tokenizer.json not found: {tokenizer_path}") from exc
        self.tokenizer_fingerprint = digest.hexdigest()
        self.tokenizer_file_size_bytes = size
        super().__init__(path, revision, device)

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "tokenizer_file_size_bytes": self.tokenizer_file_size_bytes,
            "tokenizer_fingerprint_method": "sha256(tokenizer.json)",
        }


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_episodes: int = 300
    layer_stride: int = 1
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False

    def validate(self) -> None:
        if self.n_episodes < 2 or self.layer_stride < 1 or self.batch_size < 2:
            raise ValueError("Need at least two episodes, positive stride and batch size >= 2")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if re.fullmatch(r"[0-9a-fA-F]{40}", self.receiver_rev) is None:
            raise ValueError("Expected a 40-hex receiver revision")


def seed_episodes(seed: int, n: int) -> tuple[list[Episode], list[int]]:
    rng = stage_rng(seed, "b")
    episodes = generate_episodes(n, rng)
    return episodes, derange_targets(episodes, rng).tolist()


def planned_forwards(config: Config, n_layers: int) -> int:
    # Per batch: text capture, question capture and one forward per diagonal cell.
    # First-batch check_grafts: capture, identities, zero, transplant, hidden states.
    cells = len(layer_grid(n_layers, config.layer_stride)) * len(MODES) * len(CONDITIONS)
    checks = len(check_layers(n_layers)) + 4
    return len(config.seeds) * (ceil(config.n_episodes / config.batch_size) * (2 + cells) + checks)


@dataclass
class AnswerCounts(PredictionCounts):
    source_answer_chosen: int = 0
    source_answer_differs: int = 0
    source_answer_chosen_when_differs: int = 0
    pred_vs_correct: list[list[int]] = field(
        default_factory=lambda: [[0] * len(LABELS) for _ in LABELS]
    )
    pred_vs_source: list[list[int]] = field(
        default_factory=lambda: [[0] * len(LABELS) for _ in LABELS]
    )

    def add_graft(
        self,
        result: ForwardResult,
        rows: Sequence[Episode],
        source_answers: Sequence[int],
        condition: str,
    ) -> None:
        if len(source_answers) != len(rows):
            raise ValueError("Source answer count does not match episode rows")
        self.add(result, rows)
        for prediction, row, source in zip(
            result.label_logits.argmax(dim=-1).tolist(), rows, source_answers, strict=True
        ):
            chosen = prediction == source
            differs = condition == "deranged" and source != row.correct_label
            self.source_answer_chosen += int(chosen)
            self.source_answer_differs += int(differs)
            self.source_answer_chosen_when_differs += int(chosen and differs)
            self.pred_vs_correct[prediction][row.correct_label] += 1
            self.pred_vs_source[prediction][source] += 1

    def summary(self, expected: int) -> dict[str, Any]:
        return {
            **count_summary(self, expected),
            **{name: getattr(self, name) for name in SOURCE_COUNTS},
            **{name: getattr(self, name) for name in TABLE_COUNTS},
        }


def count_summary(count: PredictionCounts, expected: int) -> dict[str, Any]:
    return {
        "correct": count.correct,
        "total": count.total,
        "accuracy": count.correct / expected,
        **count.diagnostics("a", expected),
    }


def baseline_summary(result: ForwardResult, episodes: list[Episode]) -> dict[str, Any]:
    count = PredictionCounts()
    count.add(result, episodes)
    return {
        **count_summary(count, len(episodes)),
        "rows": [
            {
                "predicted_label": LABELS[pred],
                "correct_label": LABELS[row.correct_label],
                "correct": pred == row.correct_label,
                "label_mass": mass,
            }
            for pred, row, mass in zip(
                result.label_logits.argmax(dim=-1).tolist(),
                episodes,
                result.label_mass.tolist(),
                strict=True,
            )
        ],
    }


def concatenate(parts: Sequence[ForwardResult]) -> ForwardResult:
    return ForwardResult(
        torch.cat([part.label_logits.cpu() for part in parts]),
        torch.cat([part.label_mass.cpu() for part in parts]),
    )


@torch.no_grad()
def measure_seed(
    receiver: Backend,
    config: Config,
    episodes: list[Episode],
    permutation: list[int],
    layers: Sequence[int],
    checks: dict[str, Any],
) -> dict[str, Any]:
    blocks = receiver.blocks
    last = len(blocks) - 1
    n = len(episodes)
    indices = list(range(n))
    donors = {"intact": indices, "deranged": permutation}

    text_parts = []
    state_parts: dict[int, list[Tensor]] = {k: [] for k in layers}
    for rows in batches(episodes, config.batch_size):
        prepared = receiver.prepare([e.text for e in rows])
        result, states = capture_states(blocks, prepared.run, layers)
        text_parts.append(result)
        for k, state in states.items():
            state_parts[k].append(state.cpu())
    text = concatenate(text_parts)
    sources = {k: torch.cat(parts) for k, parts in state_parts.items()}
    answers = text.label_logits.argmax(dim=-1).tolist()
    source_answers = {
        condition: [answers[i] for i in donor_indices]
        for condition, donor_indices in donors.items()
    }

    # Evaluate both endpoint controls on every row before measuring other cells.
    # Reuse these very same forwards for the last-block replace cells.
    question_parts = []
    endpoint_parts: dict[str, list[ForwardResult]] = {c: [] for c in CONDITIONS}
    prepared_batches: list[tuple[Sequence[int], PreparedBatch, Tensor]] = []
    for batch in batches(indices, config.batch_size):
        prepared = receiver.prepare([episodes[i].question for i in batch])
        result, reference = capture_states(blocks, prepared.run, [last])
        question_parts.append(result)
        prepared_batches.append((batch, prepared, reference[last]))
        for condition in CONDITIONS:
            vector = sources[last][[donors[condition][i] for i in batch]].to(reference[last])
            endpoint_parts[condition].append(
                graft_forward(blocks, prepared.run, last, vector, "replace")
            )
    endpoints = {c: concatenate(parts) for c, parts in endpoint_parts.items()}
    if any(result.label_logits.shape != (n, len(LABELS)) for result in (text, *endpoints.values())):
        raise RuntimeError("Endpoint control row count does not match the episode count")
    intact_logits = endpoints["intact"].label_logits
    intact_matches = int((intact_logits.argmax(-1) == text.label_logits.argmax(-1)).sum())
    error = float((intact_logits - text.label_logits).abs().max())
    good = {
        "rows": n,
        "prediction_matches": intact_matches,
        "max_abs_logit_error": error,
        "atol": IDENTITY_ATOL,
        "passed": intact_matches == n and error <= IDENTITY_ATOL,
    }
    deranged_logits = endpoints["deranged"].label_logits
    deranged_predictions = deranged_logits.argmax(-1).tolist()
    deranged_error = float((deranged_logits - text.label_logits[permutation]).abs().max())
    matches = sum(
        p == a for p, a in zip(deranged_predictions, source_answers["deranged"], strict=True)
    )
    differs = sum(
        a != e.correct_label for a, e in zip(source_answers["deranged"], episodes, strict=True)
    )
    bad = {
        "rows": n,
        "prediction_matches": matches,
        "source_answer_differs": differs,
        "max_abs_logit_error": deranged_error,
        "atol": IDENTITY_ATOL,
        "passed": matches == n and differs > 0 and deranged_error <= IDENTITY_ATOL,
    }
    checks.update(known_good=good, known_bad=bad)
    if not good["passed"]:
        raise RuntimeError(f"Known-good last-block replace check failed: {good}")
    if not bad["passed"]:
        raise RuntimeError(f"Known-bad last-block replace check failed: {bad}")

    graft_checks = {
        "rows": len(prepared_batches[0][0]),
        "passed": False,
    }
    checks["graft_checks"] = graft_checks
    existing = check_grafts(blocks, prepared_batches[0][1])
    graft_checks.update(
        {
            "identity_errors": existing.identity_errors,
            "capture_errors": existing.capture_errors,
            "zero_change": existing.zero_change,
            "transplant_error": existing.transplant_error,
            "transplant_baseline_change": existing.transplant_baseline_change,
            "passed": existing.zero_change > IDENTITY_ATOL,
        }
    )
    if existing.zero_change <= IDENTITY_ATOL:
        raise RuntimeError("Zero-vector graft did not change receiver label logits above tolerance")

    counts = {
        (k, mode, condition): AnswerCounts()
        for k in layers
        for mode in MODES
        for condition in CONDITIONS
    }
    for condition in CONDITIONS:
        counts[last, "replace", condition].add_graft(
            endpoints[condition],
            episodes,
            source_answers[condition],
            condition,
        )
    for batch, prepared, reference in prepared_batches:
        rows = [episodes[i] for i in batch]
        for k in layers:
            for condition in CONDITIONS:
                vector = sources[k][[donors[condition][i] for i in batch]].to(reference)
                for mode in MODES:
                    if k == last and mode == "replace":
                        continue
                    result = graft_forward(blocks, prepared.run, k, vector, mode)
                    counts[k, mode, condition].add_graft(
                        result,
                        rows,
                        [source_answers[condition][i] for i in batch],
                        condition,
                    )
    return {
        "baselines": {
            "text": baseline_summary(text, episodes),
            "no_graft": baseline_summary(concatenate(question_parts), episodes),
        },
        "cells": [
            {
                "source_layer": k,
                "target_layer": k,
                "mode": mode,
                "condition": condition,
                **count.summary(n),
            }
            for (k, mode, condition), count in counts.items()
        ],
    }


def pool(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(row["correct"] for row in rows)
    total = sum(row["total"] for row in rows)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "predicted_labels": [
            sum(row["predicted_labels"][i] for row in rows) for i in range(len(LABELS))
        ],
        "mean_label_mass": sum(row["mean_label_mass"] * row["total"] for row in rows) / total,
        **{key: sum(row[key] for row in rows) for key in SOURCE_COUNTS if key in rows[0]},
        **{
            key: [
                [sum(row[key][i][j] for row in rows) for j in range(len(LABELS))]
                for i in range(len(LABELS))
            ]
            for key in TABLE_COUNTS
            if key in rows[0]
        },
    }


def pooled_measurements(seeds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fields = ("source_layer", "target_layer", "mode", "condition")
    return {
        "baselines": {
            name: pool([seed["baselines"][name] for seed in seeds]) for name in ("text", "no_graft")
        },
        "cells": [
            {**{field: cell_rows[0][field] for field in fields}, **pool(cell_rows)}
            for cell_rows in zip(*(seed["cells"] for seed in seeds), strict=True)
        ],
    }


def run_posctl(config: Config, receiver: Backend) -> dict[str, Any]:
    config.validate()
    require_new_output(config.out)
    n_layers = len(receiver.blocks)
    if n_layers < 1:
        raise ValueError("Receiver must expose decoder blocks")
    layers = layer_grid(n_layers, config.layer_stride)
    forwards = planned_forwards(config, n_layers)
    print(f"Planned forward passes: {forwards}", flush=True)
    result: dict[str, Any] = {
        "schema_version": 1,
        "complete": False,
        "config": asdict(config),
        "receiver_revision": config.receiver_rev,
        "receiver": {"n_layers": n_layers, **receiver.metadata()},
        "labels": LABELS,
        "episode_stage": "b",
        "derangement_scope": "entire seed episode batch",
        "layer_convention": "zero-based raw block output",
        "layer_grid": layers,
        "planned_forward_passes": forwards,
        "reading_notes": (
            "Candidate order differs between episodes. Following the source in a deranged cell "
            "means copying the source row's predicted text letter, not its target identity. "
            "source_answer_chosen counts all matches; source_answer_chosen_when_differs counts "
            "matches among the source_answer_differs rows (deranged only). Both tables use "
            "predicted labels as rows, with columns for the row's own correct label "
            "(pred_vs_correct) or the source episode's predicted text label (pred_vs_source). "
            "Pooled counts are descriptive; use seed-level measurements for inference. "
            "The last-block known-good and known-bad checks are true by construction once the "
            "hook is wired: they verify plumbing, not transmission. The informative cells are "
            "the intact cells below the last block; they are a result, not a control. This "
            "module grafts the state computed on text, where the receiver has already seen "
            "the candidates and may have computed the letter. A positive result shows that "
            "a computed letter can be carried by the final-token state, not that a transmitted "
            "identity would be usable."
        ),
        "per_seed": [],
    }
    for seed in config.seeds:
        checks: dict[str, Any] = {}
        try:
            episodes, permutation = seed_episodes(seed, config.n_episodes)
            measurement = measure_seed(receiver, config, episodes, permutation, layers, checks)
        except Exception as exc:
            result["failed_seed"] = {"seed": seed, "checks": checks, "error": str(exc)}
            write_partial(config.out, result)
            raise
        result["per_seed"].append(
            {"seed": seed, "checks": checks, "permutation": permutation, **measurement}
        )
        result["pooled"] = pooled_measurements(result["per_seed"])
        write_partial(config.out, result)
    result["complete"] = True
    return result


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "receiver-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--n-episodes", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--layer-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds, args.n_episodes, args.layer_stride = [0, 1], 16, 9
    args.seeds = tuple(args.seeds)
    config = Config(**vars(args))
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    require_new_output(config.out)
    receiver = PosctlBackend(config.receiver, config.receiver_rev, config.device)
    write_final(config.out, run_posctl(config, receiver))


if __name__ == "__main__":
    main()
