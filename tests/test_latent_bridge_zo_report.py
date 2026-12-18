"""CPU-only tests for the schema-v2 Stage 0 reporting CLI."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

from experiments.latent_bridge_zo.report import exact_sign_test, main, render_report


@pytest.fixture
def result() -> dict:
    seeds = [41, 7, 9, 13, 21]
    layers = [0, 2, 4]
    totals = [10, 20, 10, 10, 10]
    baseline = [2, 4, 2, 2, 2]
    cells = []

    def add(stage: str, correct: list[int], **axes: object) -> None:
        rows = []
        for seed, count, total in zip(seeds, correct, totals, strict=True):
            row = {"seed": seed, "correct": count, "total": total}
            if stage in ("a", "b"):
                row["predicted_labels"] = [total - count, count, 0, 0]
            if stage == "a":
                row["mean_label_mass"] = 0.5
            if stage == "b":
                row["source_target_chosen"] = int(axes["condition"] == "deranged")
                row["source_target_present"] = (
                    3 * total // 10 if axes["condition"] == "deranged" else 0
                )
            rows.append(row)
        pooled = {
            "correct": sum(correct),
            "total": sum(totals),
            "accuracy": sum(correct) / sum(totals),
            "wilson_95": [0.1, 0.9],
        }
        if stage in ("a", "b"):
            pooled["predicted_labels"] = [
                sum(counts)
                for counts in zip(*(row["predicted_labels"] for row in rows), strict=True)
            ]
        if stage == "a":
            pooled["mean_label_mass"] = 0.5
        if stage == "b":
            for field in ("source_target_chosen", "source_target_present"):
                pooled[field] = sum(row[field] for row in rows)
        cells.append({"stage": stage, **axes, "per_seed": rows, "pooled": pooled})

    add("a", [8, 16, 8, 8, 8], condition="text")
    add("a", baseline, condition="no_info")
    for source, target, mode, condition in product(
        layers, layers, ("replace", "add_norm"), ("intact", "deranged")
    ):
        correct = baseline
        if (source, target, mode) == (4, 0, "add_norm"):
            correct = [8, 12, 8, 8, 8] if condition == "intact" else [2, 8, 2, 2, 2]
        add("b", correct, source_layer=source, target_layer=target, mode=mode, condition=condition)
    models = {"receiver": {"n_layers": 5}, "sender": {"n_layers": 2}}
    for model, meta in models.items():
        for layer in range(meta["n_layers"]):
            add("c", [2, 8, 6, 8, 10], model=model, layer=layer)
    return {
        "schema_version": 2,
        "complete": True,
        "config": {"seeds": seeds, "stages": ["a", "b", "c"]},
        "completed": {stage: seeds.copy() for stage in ("a", "b", "c")},
        "layer_grid": {"layers": layers},
        "labels": ["A", "B", "C", "D"],
        "models": models,
        "cells": cells,
    }


def test_report_planted_signal_and_all_sections(result: dict) -> None:
    report = render_report(result)
    ranking = report.split("### Largest intact − deranged differences\n", 1)[1]
    rows = ranking.splitlines()[3:13]
    assert rows[0] == (
        "| 1 | 4 | 0 | add_norm | 44/60 | 16/60 | 0.466667 | 0.200000 | "
        "0.600000 | 0.600000 | 0.600000 | 0.600000 | consistent | 5/18 |"
    )
    assert len(rows) == 10
    assert rows[-1].startswith("| 10 |")
    assert all("| — |" in row for row in rows[1:])
    assert "p = 0.0625 (n = 5 seeds, 5 nonzero differences)" in report
    assert "selected on these same seeds, so its intervals are optimistic" in report
    assert (
        "| text | 48/60 | 0.800000 | [0.100000, 0.900000] | A: 12, B: 48, C: 0, D: 0 | 0.500000 |"
        in report
    )
    assert "### add_norm — intact\n\n" in report
    assert "| 4 | 0.733333 | 0.200000 | 0.200000 |" in report
    assert "| 4 | 0.266667 | 0.200000 | 0.200000 |" in report
    assert "| 4 | 0.466667 | 0.000000 | 0.000000 |" in report
    assert "| add_norm | intact | A: 400, B: 140, C: 0, D: 0 |" in report
    assert "| add_norm | deranged | A: 428, B: 112, C: 0, D: 0 |" in report
    assert "| replace | intact | A: 432, B: 108, C: 0, D: 0 |" in report
    assert (
        "| 4 | 0.566667 | 0.400000 | 0.600000 | 0.800000 | "
        "1.000000 | 0.200000 | 0.200000 | 1.000000 |"
        in report
    )
    assert "### sender" in report


def test_seed_and_cell_order_do_not_change_report(result: dict) -> None:
    original = render_report(result)
    result["cells"].reverse()
    result["layer_grid"]["layers"].reverse()
    for cell in result["cells"]:
        if cell.get("condition") == "deranged":
            cell["per_seed"].reverse()
    assert render_report(result) == original


@pytest.mark.parametrize(
    ("differences", "expected"),
    [
        ([1, 1, 1, 1, 1], 0.0625),
        ([1, 1, 1, 1, -1], 0.375),
        ([-1, -1, -1, -1, -1], 0.0625),
        ([1, 1, 1, 0, 0], 0.25),
        ([0, 0, 0, 0, 0], 1.0),
    ],
)
def test_sign_test(differences: list[int], expected: float) -> None:
    assert exact_sign_test(differences) == expected


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("complete", False, "incomplete"),
        ("complete", 1, "incomplete"),
        ("complete", None, "incomplete"),
        ("schema_version", 1, "schema_version"),
        ("schema_version", None, "schema_version"),
    ],
)
def test_refuses_bad_header(
    result: dict,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    field: str,
    value: object,
    message: str,
) -> None:
    result[field] = value
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    with pytest.raises(SystemExit) as exc:
        main([str(path)])
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert message in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("remove_whole_mode", [False, True])
def test_missing_stage_b_cell(result: dict, remove_whole_mode: bool) -> None:
    cells = result["cells"]
    if remove_whole_mode:
        cells[:] = [cell for cell in cells if cell.get("mode") != "replace"]
    else:
        cells.pop(next(i for i, cell in enumerate(cells) if cell["stage"] == "b"))
    with pytest.raises(ValueError, match="Missing stage b cell"):
        render_report(result)


def test_duplicate_cell_refused(result: dict) -> None:
    result["cells"].append(result["cells"][2])
    with pytest.raises(ValueError, match="Duplicate stage b cell"):
        render_report(result)


def test_missing_seed_refused(result: dict) -> None:
    result["cells"][2]["per_seed"].pop()
    with pytest.raises(ValueError, match="Missing, duplicate or unexpected seeds"):
        render_report(result)


def test_optional_stages_and_label_mass(result: dict) -> None:
    result["config"]["stages"] = ["a"]
    result["completed"] = {"a": result["config"]["seeds"]}
    result["cells"] = [cell for cell in result["cells"] if cell["stage"] == "a"]
    del result["cells"][0]["pooled"]["mean_label_mass"]
    report = render_report(result)
    assert "Stage a" in report
    assert "Stage b" not in report
    assert "Stage c" not in report
    assert "| A: 12, B: 48, C: 0, D: 0 | — |" in report


def test_cli_stdout_and_exclusive_creation(
    result: dict, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "result.json"
    out = tmp_path / "report.md"
    path.write_text(json.dumps(result))
    command = [sys.executable, "-m", "experiments.latent_bridge_zo.report", str(path)]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert completed.stdout == render_report(result)
    main([str(path), "--out", str(out)])
    assert out.read_text() == completed.stdout
    out.write_text("existing content")
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--out", str(out)])
    assert exc.value.code != 0
    assert "File exists" in capsys.readouterr().err
    assert out.read_text() == "existing content"
