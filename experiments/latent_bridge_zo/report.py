"""Render a completed schema-v2 Stage 0 result without loading any models."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
from typing import Any

# Schema-v2 modes (graft.py) and axes (stage0.Results.summarize).
MODES = ("replace", "add_norm")
CONDITIONS = ("intact", "deranged")
FIELDS = {
    "a": ("condition",),
    "b": ("source_layer", "target_layer", "mode", "condition"),
    "c": ("model", "layer"),
}


def accuracy(counts: dict[str, Any]) -> Fraction:
    return Fraction(counts["correct"], counts["total"])


def exact_sign_test(differences: Sequence[Fraction | float]) -> float:
    """Two-sided binomial sign test, excluding zero differences."""
    positive = sum(value > 0 for value in differences)
    negative = sum(value < 0 for value in differences)
    n = positive + negative
    tail = sum(comb(n, k) for k in range(min(positive, negative) + 1))
    return float(min(1, Fraction(2 * tail, 2**n)))


def validate_cell(cell: dict, key: tuple, seeds: list[int], labels: list[str]) -> None:
    rows = cell["per_seed"]
    if sorted(row["seed"] for row in rows) != sorted(seeds):
        raise ValueError(f"Missing, duplicate or unexpected seeds for {key}")
    pooled = cell["pooled"]
    for row in [*rows, pooled]:
        correct, total = row["correct"], row["total"]
        if (
            type(correct) is not int
            or type(total) is not int
            or not 0 <= correct <= total
            or total < 1
        ):
            raise ValueError(f"Invalid counts for {key}")
        if key[0] in ("a", "b"):
            histogram = row["predicted_labels"]
            if (
                len(histogram) != len(labels)
                or sum(histogram) != total
                or any(type(n) is not int or n < 0 for n in histogram)
            ):
                raise ValueError(f"Invalid predicted-label histogram for {key}")
        if key[0] == "b":
            chosen, present = row["source_target_chosen"], row["source_target_present"]
            if not (
                type(chosen) is int and type(present) is int and 0 <= chosen <= present <= total
            ):
                raise ValueError(f"Invalid source-target counts for {key}")
    count_fields = ["correct", "total"]
    if key[0] == "b":
        count_fields += ["source_target_chosen", "source_target_present"]
    for field in count_fields:
        if pooled[field] != sum(row[field] for row in rows):
            raise ValueError(f"Pooled {field} disagrees with seed counts for {key}")
    if key[0] in ("a", "b"):
        if pooled["predicted_labels"] != [
            sum(row["predicted_labels"][i] for row in rows) for i in range(len(labels))
        ]:
            raise ValueError(f"Pooled histogram disagrees with seed counts for {key}")
    if pooled["accuracy"] != float(accuracy(pooled)):
        raise ValueError(f"Pooled accuracy disagrees with counts for {key}")
    low, high = pooled["wilson_95"]
    if not 0 <= low <= high <= 1:
        raise ValueError(f"Invalid Wilson interval for {key}")


def index_cells(result: dict) -> dict[tuple, dict]:
    """Check every requested stage and seed before rendering any output."""
    if result.get("complete") is not True:
        raise ValueError("Result is incomplete: complete must be true")
    if result.get("schema_version") != 2:
        raise ValueError("Unsupported schema_version: expected 2")
    config = result["config"]
    seeds = config["seeds"]
    stages = config["stages"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonempty seeds")
    if not stages or len(set(stages)) != len(stages) or not set(stages) <= FIELDS.keys():
        raise ValueError("Invalid configured stages")
    if result["completed"] != {stage: seeds for stage in stages}:
        raise ValueError("Completed stages/seeds disagree with config")
    layers = result["layer_grid"]["layers"]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Expected distinct nonempty layer_grid.layers")
    labels = result["labels"]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Expected distinct nonempty labels")

    expected = set()
    if "a" in stages:
        expected.update(("a", condition) for condition in ("text", "no_info"))
    if "b" in stages:
        expected.update(("b", *axes) for axes in product(layers, layers, MODES, CONDITIONS))
    if "c" in stages:
        for model in ("receiver", "sender"):
            expected.update(
                ("c", model, layer) for layer in range(result["models"][model]["n_layers"])
            )

    cells = {}
    for cell in result["cells"]:
        stage = cell["stage"]
        key = (stage, *(cell[field] for field in FIELDS[stage]))
        if key in cells:
            raise ValueError(f"Duplicate stage {stage} cell: {key[1:]}")
        if key not in expected:
            raise ValueError(f"Unexpected stage {stage} cell: {key[1:]}")
        validate_cell(cell, key, seeds, labels)
        cells[key] = cell
    missing = expected - cells.keys()
    if missing:
        key = min(missing)
        raise ValueError(f"Missing stage {key[0]} cell: {key[1:]}")
    return cells


def decimal(value: float | Fraction) -> str:
    return f"{float(value):.6f}"


def count_text(counts: dict) -> str:
    return f"{counts['correct']}/{counts['total']}"


def interval_text(counts: dict) -> str:
    low, high = counts["wilson_95"]
    return f"[{decimal(low)}, {decimal(high)}]"


def histogram_text(labels: list[str], counts: Sequence[int]) -> str:
    return ", ".join(f"{label}: {count}" for label, count in zip(labels, counts, strict=True))


def table(lines: list[str], headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def stage_a(lines: list[str], cells: dict, labels: list[str]) -> None:
    lines.extend(["## Stage a — receiver competence", ""])
    rows = []
    for condition in ("text", "no_info"):
        pooled = cells["a", condition]["pooled"]
        rows.append(
            [
                condition,
                count_text(pooled),
                decimal(accuracy(pooled)),
                interval_text(pooled),
                histogram_text(labels, pooled["predicted_labels"]),
                decimal(pooled["mean_label_mass"]) if "mean_label_mass" in pooled else "—",
            ]
        )
    table(
        lines,
        [
            "Condition",
            "Correct/total",
            "Accuracy",
            "Wilson 95%",
            "Predicted labels",
            "Mean label mass",
        ],
        rows,
    )


def stage_b(
    lines: list[str], cells: dict, layers: list[int], seeds: list[int], labels: list[str]
) -> None:
    lines.extend(
        [
            "## Stage b — self-graft map",
            "",
            "Rows are source layers, columns are target layers.",
            "",
        ]
    )
    differences = {}
    for mode in MODES:
        matrices = {title: {} for title in (*CONDITIONS, "intact − deranged")}
        for source, target in product(layers, repeat=2):
            for condition in CONDITIONS:
                matrices[condition][source, target] = accuracy(
                    cells["b", source, target, mode, condition]["pooled"]
                )
            delta = matrices["intact"][source, target] - matrices["deranged"][source, target]
            matrices["intact − deranged"][source, target] = delta
            differences[source, target, mode] = delta
        for title, matrix in matrices.items():
            lines.extend([f"### {mode} — {title}", ""])
            table(
                lines,
                ["Source \\ Target", *map(str, layers)],
                [
                    [str(source), *(decimal(matrix[source, target]) for target in layers)]
                    for source in layers
                ],
            )

    lines.extend(["### Largest intact − deranged differences", ""])
    ranked = sorted(differences, key=lambda key: (-differences[key], key))[:10]
    rows = []
    top_deltas = []
    for rank, (source, target, mode) in enumerate(ranked, start=1):
        intact = cells["b", source, target, mode, "intact"]
        deranged = cells["b", source, target, mode, "deranged"]
        intact_seeds = {row["seed"]: accuracy(row) for row in intact["per_seed"]}
        deranged_seeds = {row["seed"]: accuracy(row) for row in deranged["per_seed"]}
        deltas = [intact_seeds[seed] - deranged_seeds[seed] for seed in seeds]
        if rank == 1:
            top_deltas = deltas
        pooled = deranged["pooled"]
        rows.append(
            [
                str(rank),
                str(source),
                str(target),
                mode,
                count_text(intact["pooled"]),
                count_text(pooled),
                decimal(differences[source, target, mode]),
                *(decimal(delta) for delta in deltas),
                "consistent" if all(delta > 0 for delta in deltas) else "—",
                f"{pooled['source_target_chosen']}/{pooled['source_target_present']}",
            ]
        )
    table(
        lines,
        [
            "Rank",
            "Source",
            "Target",
            "Mode",
            "Intact correct/total",
            "Deranged correct/total",
            "Difference",
            *(f"Seed {seed} Δ" for seed in seeds),
            "Consistency",
            "Deranged source_target_chosen / source_target_present",
        ],
        rows,
    )
    nonzero = sum(delta != 0 for delta in top_deltas)
    source, target, mode = ranked[0]
    intact_interval = interval_text(cells["b", source, target, mode, "intact"]["pooled"])
    deranged_interval = interval_text(cells["b", source, target, mode, "deranged"]["pooled"])
    lines.extend(
        [
            f"Top cell exact two-sided paired sign test: p = {exact_sign_test(top_deltas):.12g} "
            f"(n = {len(seeds)} seeds, {nonzero} nonzero differences). "
            "Zero differences are excluded.",
            "",
            f"Top cell pooled Wilson 95% intervals: intact {intact_interval}, "
            f"deranged {deranged_interval}.",
            "The top cell was selected on these same seeds, so its intervals are optimistic. "
            "The sign test is also exploratory after selection.",
            "",
            "### Label bias across all cells",
            "",
        ]
    )
    rows = []
    for mode, condition in product(MODES, CONDITIONS):
        histograms = [
            cells["b", source, target, mode, condition]["pooled"]["predicted_labels"]
            for source, target in product(layers, repeat=2)
        ]
        histogram = [sum(counts) for counts in zip(*histograms, strict=True)]
        rows.append([mode, condition, histogram_text(labels, histogram)])
    table(lines, ["Mode", "Condition", "Predicted labels"], rows)


def stage_c(lines: list[str], cells: dict, seeds: list[int]) -> None:
    lines.extend(["## Stage c — held-out probe accuracy", ""])
    for model in ("receiver", "sender"):
        lines.extend([f"### {model}", ""])
        rows = []
        for key in sorted(cells):
            if key[:2] != ("c", model):
                continue
            cell = cells[key]
            per_seed = {row["seed"]: accuracy(row) for row in cell["per_seed"]}
            values = [per_seed[seed] for seed in seeds]
            rows.append(
                [
                    str(key[2]),
                    decimal(accuracy(cell["pooled"])),
                    *(decimal(value) for value in values),
                    decimal(min(values)),
                    decimal(max(values)),
                ]
            )
        table(
            lines,
            ["Layer", "Pooled accuracy", *(f"Seed {seed}" for seed in seeds), "Min", "Max"],
            rows,
        )


def render_report(result: dict) -> str:
    cells = index_cells(result)
    stages = result["config"]["stages"]
    seeds = sorted(result["config"]["seeds"])
    layers = sorted(result["layer_grid"]["layers"])
    labels = result["labels"]
    lines = ["# Latent bridge — Stage 0 report", ""]
    if "a" in stages:
        stage_a(lines, cells, labels)
    if "b" in stages:
        stage_b(lines, cells, layers, seeds, labels)
    if "c" in stages:
        stage_c(lines, cells, seeds)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.result.open(encoding="utf-8") as source:
            report = render_report(json.load(source))
        if args.out is None:
            print(report, end="")
        else:
            with args.out.open("x", encoding="utf-8") as output:
                output.write(report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Report error: {error}\n")


if __name__ == "__main__":
    main()
