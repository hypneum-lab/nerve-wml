"""CPU-only, synthetic JSONL checks for the standalone ridge row analysis."""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.latent_bridge_zo import ridge_rows as analysis

SCRIPT = Path(analysis.__file__).resolve()
PRIMARY = ("held_out_names", "name_last_token", 11, 0, "full")
SECONDARY = ("held_out_names", "final_token", 23, "embed", "8")


def write_fixture(tmp_path):
    targets = ["Mara", "Mira", "Zed", "Felix", "Noel"]
    trains = [
        ["Mary", "Miry", "Mark", "Xenia"],
        ["Mary", "Mark", "Xenia", "Nora"],
    ]
    # (target, template id, candidate order, prediction, intact logp)
    episodes = [
        [
            ("Mara", 0, ["Mara", "Mira", "Zed", "Felix"], 0, -1.0),
            ("Mira", 0, ["Mara", "Mira", "Zed", "Felix"], 0, -3.0),
            ("Mara", 1, ["Zed", "Mara", "Mira", "Felix"], 2, -2.0),
        ],
        [
            ("Mara", 0, ["Mara", "Mira", "Zed", "Felix"], 0, -0.5),
            ("Mira", 2, ["Zed", "Mara", "Mira", "Felix"], 3, -4.0),
        ],
    ]
    records = []
    summary = {
        "schema_version": 3,
        "complete": True,
        "rows_partial": False,
        "labels": ["A", "B", "C", "D"],
        "names": sorted(set(targets + trains[0] + trains[1])),
        "derangements": 4,
        "templates": ["Find {name}.", "Choose {name}.", "Select {name}."],
        "per_seed": [],
    }

    for seed, games in enumerate(episodes):
        template_ids = sorted({game[1] for game in games})
        seed_report = {"seed": seed, "regimes": {}, "game_templates": template_ids}
        summary["per_seed"].append(seed_report)
        for regime in ("held_out_names", "seen_names"):
            held_out = regime == "held_out_names"
            split = {
                "train_names": trains[seed] if held_out else summary["names"],
                "test_names": targets if held_out else summary["names"],
                "test_templates": template_ids,
                "train_templates": [],
            }
            # In seed 1 the recipient fold is index 1, with a different training set.
            folds = [split]
            fold = 0
            if held_out and seed == 1:
                folds.insert(0, {**split, "train_names": targets, "test_names": trains[seed]})
                fold = 1
            context = {"seed": seed, "regime": regime}

            def emit(condition, axes, draw=None, *, games=games, context=context, fold=fold):
                hits = []
                for name, template, candidates, prediction, intact_lp in games:
                    correct = candidates.index(name)
                    if condition == "intact":
                        predicted, lp = prediction, intact_lp
                    elif condition in ("text", "literal") or (
                        condition == "native" and axes["target_layer"] == 0
                    ):
                        predicted, lp = correct, -0.1
                    else:
                        predicted, lp = 0, -5.0 if draw is None else -3.0 - draw
                    hit = predicted == correct
                    record = {
                        **context,
                        **axes,
                        "fold": fold,
                        "condition": condition,
                        "target": name,
                        "template": template,
                        "candidates": candidates,
                        "correct_label": correct,
                        "predicted_label": predicted,
                        "correct": hit,
                        "logp_correct": lp,
                        "delta_accuracy_vs_no_message": int(hit) - (correct == 0),
                        "delta_logp_vs_no_message": lp + 5.0,
                    }
                    if draw is not None:
                        record["derangement"] = draw
                        record["donor"] = [other for other in targets if other != name][draw]
                    if condition == "deranged_in_candidates":
                        record["donor"] = next(other for other in candidates if other != name)
                    records.append(record)
                    hits.append(hit)
                return {"correct": sum(hits), "total": len(hits)}

            common = {
                condition: emit(condition, {}) for condition in ("text", "no_message", "literal")
            }
            shared = {}
            for layer in (0, "embed"):
                shared[str(layer)] = {
                    **common,
                    **{
                        condition: emit(condition, {"target_layer": layer})
                        for condition in ("native", "mean_only")
                    },
                }
            cells = []
            for site, sender, target, rank in (
                ("name_last_token", 11, 0, "full"),
                ("final_token", 23, "embed", "8"),
            ):
                axes = {"site": site, "sender_layer": sender, "target_layer": target}
                row_axes = {**axes, "rank": rank}
                conditions = {
                    condition: emit(condition, row_axes)
                    for condition in ("intact", "shuffled_fit", "deranged_in_candidates")
                }
                draws = [emit("deranged", row_axes, i) for i in range(4)]
                conditions["deranged"] = {
                    key: sum(draw[key] for draw in draws) for key in ("correct", "total")
                }
                cells.append(
                    {
                        **context,
                        **axes,
                        "shared_controls_ref": str(target),
                        "game": {rank: {"conditions": conditions}},
                    }
                )
            seed_report["regimes"][regime] = {
                "cells": cells,
                "shared_controls": shared,
                "splits": folds,
            }
        records.append({"seed_complete": seed})

    rows_path, summary_path = tmp_path / "rows.jsonl.gz", tmp_path / "summary.json"
    write_rows(rows_path, records)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return rows_path, summary_path, summary, records


def write_rows(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record) + "\n\n  \n")


def get_cell(result, cell=PRIMARY):
    return next(
        entry
        for entry in result["cells"]
        if all(entry[key] == value for key, value in analysis.describe_cell(cell).items())
    )


def test_full_analysis_and_name_clustered_se(tmp_path):
    rows, summary, _, _ = write_fixture(tmp_path)
    result = analysis.analyze(rows, summary)
    assert result["cross_check"] == {
        "cells_compared": 32,
        "shared_controls_compared": 40,
        "mismatches": 0,
        "details": [],
        "incorrect_row_flags": 0,
        "pairing_errors": 0,
        "passed": True,
    }
    assert len(result["cells"]) == 2
    assert result["allow_partial"] is False
    assert result["summary_status"] == {"complete": True, "rows_partial": False}
    for key, path in (("rows", rows), ("summary", summary), ("script", SCRIPT)):
        assert result["sha256"][key] == hashlib.sha256(path.read_bytes()).hexdigest()
    cell = get_cell(result)
    template = cell["by_template"]
    assert template["per_seed"]["0"]["0"]["intact"] == {"correct": 1, "total": 2, "accuracy": 0.5}
    pooled = template["pooled"]["0"]
    assert pooled["intact"] == {"correct": 2, "total": 3, "accuracy": 2 / 3}
    assert pooled["deranged"] == {"correct": 8, "total": 12, "accuracy": 2 / 3}
    assert pooled["no_message"] == pooled["intact"]
    assert pooled["text"] == pooled["native"] == {"correct": 3, "total": 3, "accuracy": 1.0}
    assert cell["by_correct_label"]["A"] == {
        "correct": 2,
        "total": 2,
        "accuracy": 1.0,
        "mean_logp_correct": -0.75,
    }
    assert cell["by_correct_label"]["D"]["accuracy"] is None
    assert cell["confusion_predicted_x_correct"] == {
        "A": {"A": 2, "B": 1, "C": 0, "D": 0},
        "B": {"A": 0, "B": 0, "C": 0, "D": 0},
        "C": {"A": 0, "B": 1, "C": 0, "D": 0},
        "D": {"A": 0, "B": 0, "C": 1, "D": 0},
    }
    # Mira is distance 1 in seed 0 and distance 2 in seed 1. Mara is
    # distance 1 in both, contributing three rows versus Mira's single row.
    strata = cell["stratification"]
    close = strata["min_levenshtein"]["1"]
    assert close["accuracy_intact"] == pytest.approx({"mean": 1 / 3, "n_names": 2, "se": 1 / 3})
    # The four draws average to -4.5. Mara's three deltas average to 10/3,
    # Mira's one is 1.5. The equal-name mean and sample SE are 29/12 and 11/12.
    assert close["logp_intact_minus_deranged"] == pytest.approx(
        {
            "mean": 29 / 12,
            "n_names": 2,
            "se": 11 / 12,
        }
    )
    assert close["logp_intact_minus_no_message"] == pytest.approx(
        {
            "mean": 35 / 12,
            "n_names": 2,
            "se": 11 / 12,
        }
    )
    assert strata["min_levenshtein"]["2"]["accuracy_intact"] == {
        "mean": 0.0,
        "n_names": 1,
        "se": None,
    }
    assert strata["min_levenshtein"]["3"]["accuracy_intact"] == {
        "mean": None,
        "n_names": 0,
        "se": None,
    }
    assert strata["train_prefix_2_count"][">=2"]["accuracy_intact"]["n_names"] == 1
    assert strata["train_prefix_3_count"]["1"]["accuracy_intact"]["n_names"] == 1
    assert strata["name_length"]["<=4"]["accuracy_intact"]["n_names"] == 2
    assert close["n_pairs_per_seed"] == {"0": 2, "1": 1}
    assert close["n_names"] == 2
    assert close["per_seed"]["0"]["accuracy_intact"] == pytest.approx(
        {"mean": 0.25, "n_names": 2, "se": 0.25}
    )
    assert close["per_seed"]["1"]["accuracy_intact"] == {
        "mean": 1.0,
        "n_names": 1,
        "se": None,
    }
    assert close["seed_centred"]["accuracy_intact"] == pytest.approx(
        {"mean": 0.0625, "n_names": 2, "se": 0.3125}
    )
    for metric in ("logp_intact_minus_deranged", "logp_intact_minus_no_message"):
        assert close["seed_centred"][metric] == pytest.approx(
            {"mean": 0.25, "n_names": 2, "se": 1.0}
        )
    assert strata["min_levenshtein"]["3"]["n_pairs_per_seed"] == {"0": 0, "1": 0}
    assert strata["min_levenshtein"]["3"]["n_names"] == 0
    assert "confounded with seed" in result["notes"]["stratification"]
    assert cell["per_name"] == [
        {
            "name": "Mara",
            "n_rows": 3,
            "accuracy_intact": 2 / 3,
            "logp_intact_minus_deranged": 10 / 3,
            "logp_intact_minus_no_message": 23 / 6,
            "bins_per_seed": {
                seed: {
                    "min_levenshtein": "1",
                    "train_prefix_2_count": ">=2",
                    "train_prefix_3_count": ">=2",
                    "name_length": "<=4",
                }
                for seed in ("0", "1")
            },
        },
        {
            "name": "Mira",
            "n_rows": 2,
            "accuracy_intact": 0.0,
            "logp_intact_minus_deranged": 1.0,
            "logp_intact_minus_no_message": 1.5,
            "bins_per_seed": {
                "0": {
                    "min_levenshtein": "1",
                    "train_prefix_2_count": "1",
                    "train_prefix_3_count": "1",
                    "name_length": "<=4",
                },
                "1": {
                    "min_levenshtein": "2",
                    "train_prefix_2_count": "0",
                    "train_prefix_3_count": "0",
                    "name_length": "<=4",
                },
            },
        },
    ]
    closest = cell["closest_distractor_on_error"]
    assert closest["A"]["errors"] == closest["A"]["closest"] == 1
    assert closest["not_A"]["errors"] == 2
    assert closest["not_A"]["nearest_including_ties_rate"] == 0.5
    assert closest["not_A"]["nearest_including_ties_expected"] == pytest.approx(1 / 3)
    assert closest["not_A"]["unique_nearest_expected"] == pytest.approx(1 / 3)
    assert closest["not_A"]["n_names"] == 2
    for metric in ("nearest_including_ties_rate", "unique_nearest_rate"):
        assert closest["not_A"]["name_clustered"][metric] == pytest.approx(
            {"mean": 0.5, "n_names": 2, "se": 0.5}
        )
    seen = get_cell(result, ("seen_names", *PRIMARY[1:]))
    assert "stratification" not in seen and "closest_distractor_on_error" not in seen


def test_all_cells_and_matching_layer_control(tmp_path):
    rows, summary, _, _ = write_fixture(tmp_path)
    result = analysis.analyze(rows, summary, None)
    assert len(result["cells"]) == 4
    other = get_cell(result, SECONDARY)
    assert other["by_template"]["pooled"]["0"]["native"]["accuracy"] == 2 / 3
    assert other["by_template"]["pooled"]["0"]["text"]["accuracy"] == 1.0


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )


def test_cli_filter_and_exclusive_output(tmp_path):
    rows, summary, _, _ = write_fixture(tmp_path)
    out = tmp_path / "analysis.json"
    cli = ("--rows", rows, "--summary", summary, "--out", out)
    process = run_cli(*cli, "--cells", "held_out_names,final_token,23,embed,8")
    assert process.returncode == 0, process.stderr
    result = json.loads(out.read_text())
    assert len(result["cells"]) == 1 and get_cell(result, SECONDARY)
    original = out.read_bytes()
    process = run_cli(*cli, "--all-cells")
    assert process.returncode != 0 and "Output already exists" in process.stderr
    assert out.read_bytes() == original
    process = run_cli("--self-test")
    assert process.returncode == 0, process.stderr
    assert "consistent input accepted" in process.stdout
    assert "deliberately wrong correct count detected" in process.stdout


def test_missing_requested_cell(tmp_path):
    rows, summary, _, _ = write_fixture(tmp_path)
    out = tmp_path / "analysis.json"
    missing = "held_out_names,final_token,99,embed,8"
    process = run_cli(
        "--rows", rows, "--summary", summary, "--out", out,
        "--cells", "held_out_names,final_token,23,embed,8", missing,
    )
    assert process.returncode != 0
    assert "Requested cells absent from summary" in process.stderr
    assert missing in process.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    "flags",
    [
        {"complete": False, "rows_partial": False},
        {"complete": True, "rows_partial": True},
        {"complete": True},
        {"rows_partial": False},
        {"complete": 1, "rows_partial": 0},
    ],
)
def test_partial_summary_requires_override(tmp_path, flags):
    rows, summary_path, summary, _ = write_fixture(tmp_path)
    for key in ("complete", "rows_partial"):
        del summary[key]
    summary.update(flags)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    out = tmp_path / "analysis.json"
    cli = ("--rows", rows, "--summary", summary_path, "--out", out)
    process = run_cli(*cli)
    assert process.returncode != 0
    assert "complete=true and rows_partial=false" in process.stderr
    assert "--allow-partial" in process.stderr
    assert not out.exists()
    process = run_cli(*cli, "--allow-partial")
    assert process.returncode == 0, process.stderr
    result = json.loads(out.read_text())
    assert result["allow_partial"] is True
    assert result["summary_status"] == {key: flags.get(key) for key in ("complete", "rows_partial")}


@pytest.mark.parametrize(
    "kind", ["unselected_cell", "shared_copy", "missing_rows", "unexpected_seed", "duplicate_draw"]
)
def test_cross_check_detects_bad_data(tmp_path, kind):
    rows, summary_path, summary, records = write_fixture(tmp_path)
    regime = summary["per_seed"][0]["regimes"]["held_out_names"]
    if kind == "unselected_cell":
        regime["cells"][1]["game"]["8"]["conditions"]["intact"]["correct"] += 1
    elif kind == "shared_copy":
        # JSON copies of the shared no-message aggregate must each be checked.
        copy = dict(regime["shared_controls"]["embed"]["no_message"])
        copy["correct"] += 1
        regime["shared_controls"]["embed"]["no_message"] = copy
    elif kind == "missing_rows":
        records = [
            row
            for row in records
            if not (
                row.get("condition") == "shuffled_fit"
                and row.get("seed") == 0
                and row.get("regime") == "held_out_names"
                and row.get("sender_layer") == 11
            )
        ]
        write_rows(rows, records)
    elif kind == "unexpected_seed":
        row = next(row for row in records if row.get("condition") == "intact")
        records.append({**row, "seed": 99})
        write_rows(rows, records)
    else:
        row = next(row for row in records if row.get("condition") == "deranged")
        row["derangement"] = 1  # Same total and correct count, but a missing draw ID.
        write_rows(rows, records)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    out = tmp_path / "failed.json"
    process = run_cli("--rows", rows, "--summary", summary_path, "--out", out)
    assert process.returncode == 1, process.stderr
    check = json.loads(out.read_text())["cross_check"]
    assert check["passed"] is False
    if kind == "duplicate_draw":
        assert check["mismatches"] == 0 and check["pairing_errors"] == 1
    else:
        assert check["mismatches"] == 1 and len(check["details"]) == 1


def test_levenshtein_bins_and_tied_distractor():
    assert analysis.levenshtein("kitten", "sitting") == 3
    assert analysis.name_bins("Mara", ["Mary", "Mark", "Miranda"]) == {
        "min_levenshtein": "1",
        "train_prefix_2_count": ">=2",
        "train_prefix_3_count": ">=2",
        "name_length": "<=4",
    }
    closest = analysis.Closest()
    closest.add(
        {
            "target": "Mara",
            "candidates": ["Mary", "Mara", "Mark", "Zed"],
            "correct_label": 1,
            "predicted_label": 0,
        }
    )
    report = closest.report()
    assert report["nearest_including_ties_rate"] == 1.0 and report["tied_errors"] == 1
    assert report["nearest_including_ties_expected"] == pytest.approx(2 / 3)
    assert report["unique_nearest_rate"] is None
    assert report["name_clustered"]["unique_nearest_rate"] == {
        "mean": None, "n_names": 0, "se": None
    }


def test_planted_nearest_errors():
    closest = analysis.Closest()
    tied = {
        "target": "Mara",
        "candidates": ["Mara", "Mary", "Mark", "Zed"],
        "correct_label": 0,
        "predicted_label": 1,
    }
    unique = {
        "target": "Mira",
        "candidates": ["Mira", "Mara", "Zed", "Felix"],
        "correct_label": 0,
        "predicted_label": 1,
    }
    closest.add(tied)
    closest.add(tied)
    closest.add(unique)
    report = closest.report()
    assert report["errors"] == report["closest"] == 3
    assert report["n_names"] == 2
    assert report["tied_errors"] == 2
    assert report["unique_nearest_errors"] == 1
    assert report["nearest_including_ties_rate"] == report["unique_nearest_rate"] == 1
    assert report["nearest_including_ties_expected"] == pytest.approx(5 / 9)
    assert report["unique_nearest_expected"] == pytest.approx(1 / 3)
    clustered = report["name_clustered"]
    assert clustered["nearest_including_ties_rate"] == {"mean": 1, "n_names": 2, "se": 0}
    assert clustered["nearest_including_ties_expected"] == pytest.approx(0.5)
    assert clustered["unique_nearest_rate"] == {"mean": 1, "n_names": 1, "se": None}

    # A non-nearest error on the repeated target changes the row and name rates differently.
    closest.add({**tied, "predicted_label": 3})
    report = closest.report()
    assert report["nearest_including_ties_rate"] == 3 / 4
    assert report["name_clustered"]["nearest_including_ties_rate"] == pytest.approx(
        {"mean": 5 / 6, "n_names": 2, "se": 1 / 6}
    )
    unique_mara = {**tied, "candidates": ["Mara", "Mary", "Felix", "Zed"]}
    closest.add(unique_mara)
    closest.add({**unique_mara, "predicted_label": 3})
    report = closest.report()
    assert report["unique_nearest_errors"] == 3
    assert report["unique_nearest_rate"] == 2 / 3
    assert report["name_clustered"]["unique_nearest_rate"] == pytest.approx(
        {"mean": 0.75, "n_names": 2, "se": 0.25}
    )


def test_seed_centred_stratification_removes_pure_seed_effect():
    cell = analysis.CellAnalysis(PRIMARY, [0, 1], ["A", "B", "C", "D"])
    # All names have identical scores within a seed, but Mira moves from
    # distance 1 to 2, unbalancing the seed composition of both bins.
    for seed, train, values in (
        (0, ["Mary", "Miry"], (1, 3.0, 4.0)),
        (1, ["Mary"], (0, 1.0, 2.0)),
    ):
        for name in ("Mara", "Mira", "Lara"):
            cell.add_pair(seed, name, analysis.name_bins(name, train), values)
    distance = cell.stratification_report()["min_levenshtein"]
    assert distance["1"]["n_pairs_per_seed"] == {"0": 2, "1": 1}
    assert distance["2"]["n_pairs_per_seed"] == {"0": 1, "1": 2}
    assert distance["1"]["n_names"] == distance["2"]["n_names"] == 2
    assert distance["1"]["accuracy_intact"]["mean"] == 0.75
    assert distance["2"]["accuracy_intact"]["mean"] == 0.25
    for bin_id in ("1", "2"):
        for metric in analysis.METRICS:
            assert distance[bin_id]["seed_centred"][metric] == {
                "mean": 0, "n_names": 2, "se": 0
            }
        assert distance[bin_id]["per_seed"]["0"]["accuracy_intact"]["mean"] == 1
        assert distance[bin_id]["per_seed"]["1"]["accuracy_intact"]["mean"] == 0


def test_per_name_sorted_by_paired_logp():
    cell = analysis.CellAnalysis(PRIMARY, [0], ["A", "B", "C", "D"])
    for name, delta in (("Mara", 1.0), ("Mira", 2.0), ("Lara", 1.0)):
        cell.add_pair(0, name, analysis.name_bins(name, ["Mary"]), (1, delta, 0.0))
    report = cell.report({}, {(0, PRIMARY[0]): []})
    assert [entry["name"] for entry in report["per_name"]] == ["Mira", "Lara", "Mara"]
