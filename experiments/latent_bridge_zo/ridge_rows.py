"""Stream ridge_bridge game rows into offline, spelling-aware diagnostics.

Use --cells REGIME,SITE,SENDER,TARGET,RANK to select cells (space-separated
for multiple cells). Counts are always checked against the entire summary.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REGIMES = ("held_out_names", "seen_names")
COMMON = ("text", "no_message", "literal")
LAYER_CONTROLS = ("native", "mean_only")
TEMPLATE_CONDITIONS = ("intact", "deranged", "no_message", "text", "native")
METRICS = ("accuracy_intact", "logp_intact_minus_deranged", "logp_intact_minus_no_message")
BINS = {
    "min_levenshtein": ("1", "2", "3", ">=4"),
    "train_prefix_2_count": ("0", "1", ">=2"),
    "train_prefix_3_count": ("0", "1", ">=2"),
    "name_length": ("<=4", "5", "6", ">=7"),
}
Cell = tuple[str, str, int, int | str, str]
DEFAULT_CELLS = {
    (regime, site, sender, target, "full")
    for regime in REGIMES
    for site, sender, target in (
        ("name_last_token", 11, 0),
        ("name_last_token", 21, 0),
        ("final_token", 21, "embed"),
        ("final_token", 21, 0),
    )
}


class HashingReader:
    """Hash the compressed bytes as gzip consumes them."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        return data


@dataclass(slots=True)
class Count:
    correct: int = 0
    total: int = 0

    def add(self, hit):
        self.correct += hit
        self.total += 1

    def merge(self, other):
        self.correct += other.correct
        self.total += other.total

    def counts(self):
        return {"correct": self.correct, "total": self.total}

    def report(self):
        return {**self.counts(), "accuracy": self.correct / self.total if self.total else None}


@dataclass(slots=True)
class Mean:
    total: float = 0.0
    count: int = 0

    def add(self, value):
        self.total += value
        self.count += 1

    def value(self):
        return self.total / self.count if self.count else None


@dataclass(slots=True)
class NameMeans:
    metrics: dict = field(default_factory=lambda: {metric: Mean() for metric in METRICS})

    def add(self, values):
        for metric, value in zip(METRICS, values, strict=True):
            self.metrics[metric].add(value)

    def report(self):
        return {metric: mean.value() for metric, mean in self.metrics.items()}


@dataclass(slots=True)
class Pair:
    """Sufficient statistics for one recipient, including distinct draw IDs."""

    intact: Mean = field(default_factory=Mean)
    deranged: Mean = field(default_factory=Mean)
    draws: set = field(default_factory=set)
    hit: int = 0
    delta_no_message: float = 0.0

    def add(self, row, hit):
        if row["condition"] == "intact":
            self.intact.add(row["logp_correct"])
            self.hit = hit
            self.delta_no_message = row["delta_logp_vs_no_message"]
        else:
            self.deranged.add(row["logp_correct"])
            self.draws.add(row["derangement"])

    def values(self, expected_draws):
        if (
            self.intact.count != 1
            or self.deranged.count != expected_draws
            or self.draws != set(range(expected_draws))
        ):
            return None
        return self.hit, self.intact.value() - self.deranged.value(), self.delta_no_message


@lru_cache(maxsize=65536)
def levenshtein(left, right):
    """Unit-cost insertion, deletion and substitution distance."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def name_bins(name, train_names):
    target = name.casefold()
    train = [other.casefold() for other in train_names]
    distance = min(levenshtein(target, other) for other in train)
    if distance == 0:
        raise ValueError(f"Held-out name {name!r} occurs in its training fold")
    result = {"min_levenshtein": str(distance) if distance < 4 else ">=4"}
    for length in (2, 3):
        count = sum(len(target) >= length and other.startswith(target[:length]) for other in train)
        result[f"train_prefix_{length}_count"] = str(count) if count < 2 else ">=2"
    size = len(name)
    result["name_length"] = "<=4" if size <= 4 else ">=7" if size >= 7 else str(size)
    return result


def name_stats(values):
    n = len(values)
    return {
        "mean": statistics.mean(values) if n else None,
        "n_names": n,
        "se": statistics.stdev(values) / math.sqrt(n) if n > 1 else None,
    }


def clustered_stats(names):
    """Each distinct name contributes its mean once within a stratum."""
    return {
        metric: name_stats([entry.metrics[metric].value() for entry in names.values()])
        for metric in METRICS
    }


@dataclass(slots=True)
class Closest:
    errors: int = 0
    closest: int = 0
    tied: int = 0
    expected_sum: float = 0.0
    unique_closest: int = 0
    nearest_by_name: dict = field(default_factory=lambda: defaultdict(Mean))
    expected_by_name: dict = field(default_factory=lambda: defaultdict(Mean))
    unique_by_name: dict = field(default_factory=lambda: defaultdict(Mean))

    def add(self, row):
        target = row["target"].casefold()
        distances = {
            i: levenshtein(target, candidate.casefold())
            for i, candidate in enumerate(row["candidates"])
            if i != row["correct_label"]
        }
        nearest = {i for i, distance in distances.items() if distance == min(distances.values())}
        hit = row["predicted_label"] in nearest
        expected = len(nearest) / len(distances)
        self.errors += 1
        self.closest += hit
        self.tied += len(nearest) > 1
        self.expected_sum += expected
        self.unique_closest += hit and len(nearest) == 1
        name = row["target"]
        self.nearest_by_name[name].add(hit)
        self.expected_by_name[name].add(expected)
        if len(nearest) == 1:
            self.unique_by_name[name].add(hit)

    def report(self):
        unique = self.errors - self.tied
        return {
            "errors": self.errors,
            "closest": self.closest,
            "n_names": len(self.nearest_by_name),
            "nearest_including_ties_rate": self.closest / self.errors if self.errors else None,
            "nearest_including_ties_expected": (
                self.expected_sum / self.errors if self.errors else None
            ),
            "tied_errors": self.tied,
            "unique_nearest_errors": unique,
            "unique_nearest_rate": self.unique_closest / unique if unique else None,
            "unique_nearest_expected": 1 / 3,
            "name_clustered": {
                "nearest_including_ties_rate": name_stats(
                    [mean.value() for mean in self.nearest_by_name.values()]
                ),
                "nearest_including_ties_expected": (
                    statistics.mean(mean.value() for mean in self.expected_by_name.values())
                    if self.expected_by_name
                    else None
                ),
                "unique_nearest_rate": name_stats(
                    [mean.value() for mean in self.unique_by_name.values()]
                ),
                "unique_nearest_expected": 1 / 3,
            },
        }


def describe_cell(cell):
    return dict(zip(("regime", "site", "sender_layer", "target_layer", "rank"), cell, strict=True))


def cell_key(row, regime, rank):
    return regime, row["site"], row["sender_layer"], row["target_layer"], str(rank)


def shared_key(regime, condition, layer=None):
    return regime, None, None, layer if condition in LAYER_CONTROLS else None, None


def expected_counts(summary):
    """Yield every summary comparison, including each copy of common controls."""
    for report in summary["per_seed"]:
        seed = report["seed"]
        for regime, data in report["regimes"].items():
            for layer, conditions in data["shared_controls"].items():
                target = int(layer) if layer.isdecimal() else layer
                for condition, stats in conditions.items():
                    yield (seed, shared_key(regime, condition, target), condition), stats, target
            for cell in data["cells"]:
                for rank, game in cell["game"].items():
                    for condition, stats in game["conditions"].items():
                        yield (seed, cell_key(cell, regime, rank), condition), stats, None


def cross_check(expected, observed):
    mismatches = []
    fitted = shared = 0
    expected_keys = set()
    for key, stats, target in expected:
        expected_keys.add(key)
        seed, cell, condition = key
        if cell[1] is None:
            shared += 1
        else:
            fitted += 1
        wanted = {"correct": stats["correct"], "total": stats["total"]}
        actual = observed[key].counts() if key in observed else None
        if actual != wanted:
            mismatches.append(
                {
                    "seed": seed,
                    **describe_cell(cell),
                    "condition": condition,
                    "summary_target_layer": target,
                    "expected": wanted,
                    "observed": actual,
                }
            )
    for seed, cell, condition in sorted(observed.keys() - expected_keys, key=str):
        mismatches.append(
            {
                "seed": seed,
                **describe_cell(cell),
                "condition": condition,
                "expected": None,
                "observed": observed[seed, cell, condition].counts(),
            }
        )
    return {
        "cells_compared": fitted,
        "shared_controls_compared": shared,
        "mismatches": len(mismatches),
        "details": mismatches,
    }


class CellAnalysis:
    def __init__(self, cell, seeds, labels):
        self.cell = cell
        self.seeds = sorted(seeds)
        self.labels = labels
        self.by_label = [(Count(), Mean()) for _ in labels]
        self.confusion = [[0 for _ in labels] for _ in labels]
        self.closest = {"A": Closest(), "not_A": Closest()}
        self.names = defaultdict(NameMeans)
        self.seed_names = defaultdict(lambda: defaultdict(NameMeans))
        self.bins_per_name = defaultdict(dict)
        self.strata = {
            feature: {bin_id: defaultdict(NameMeans) for bin_id in bins}
            for feature, bins in BINS.items()
        }
        self.pairing_errors = 0

    def add_intact(self, row, hit):
        correct, predicted = row["correct_label"], row["predicted_label"]
        count, logp = self.by_label[correct]
        count.add(hit)
        logp.add(row["logp_correct"])
        self.confusion[predicted][correct] += 1
        if self.cell[0] == REGIMES[0] and not hit:
            self.closest["A" if predicted == 0 else "not_A"].add(row)

    def add_pair(self, seed, name, bins, values):
        if values is None:
            self.pairing_errors += 1
            return
        self.names[name].add(values)
        if bins:
            self.seed_names[seed][name].add(values)
            previous = self.bins_per_name[name].setdefault(seed, bins)
            if previous != bins:
                raise ValueError(f"Inconsistent bins for name {name!r} in seed {seed}")
        for feature, bin_id in bins.items():
            self.strata[feature][bin_id][name].add(values)

    def stratification_report(self):
        seed_means = {
            seed: {
                metric: stats["mean"]
                for metric, stats in clustered_stats(self.seed_names[seed]).items()
            }
            for seed in self.seeds
        }
        result = {}
        for feature, bins in self.strata.items():
            result[feature] = {}
            for bin_id, names in bins.items():
                per_seed = {}
                n_pairs_per_seed = {}
                centred = defaultdict(NameMeans)
                for seed in self.seeds:
                    seed_names = {
                        name: means
                        for name, means in self.seed_names[seed].items()
                        if self.bins_per_name[name][seed][feature] == bin_id
                    }
                    per_seed[str(seed)] = clustered_stats(seed_names)
                    n_pairs_per_seed[str(seed)] = len(seed_names)
                    for name, means in seed_names.items():
                        centred[name].add(
                            means.metrics[metric].value() - seed_means[seed][metric]
                            for metric in METRICS
                        )
                result[feature][bin_id] = {
                    **clustered_stats(names),
                    "per_seed": per_seed,
                    "seed_centred": clustered_stats(centred),
                    "n_pairs_per_seed": n_pairs_per_seed,
                    "n_names": len(names),
                }
        return result

    def report(self, templates, game_templates):
        per_seed = {}
        pooled = defaultdict(lambda: defaultdict(Count))
        for seed in self.seeds:
            seed_report = {}
            for template in sorted(game_templates[seed, self.cell[0]]):
                conditions = {}
                for condition in TEMPLATE_CONDITIONS:
                    cell = self.cell
                    if condition in COMMON or condition in LAYER_CONTROLS:
                        cell = shared_key(cell[0], condition, cell[3])
                    count = templates.get((seed, cell, condition, template), Count())
                    conditions[condition] = count.report()
                    pooled[template][condition].merge(count)
                seed_report[str(template)] = conditions
            per_seed[str(seed)] = seed_report
        result = {
            **describe_cell(self.cell),
            "by_template": {
                "per_seed": per_seed,
                "pooled": {
                    str(template): {
                        condition: count.report() for condition, count in counts.items()
                    }
                    for template, counts in sorted(pooled.items())
                },
            },
            "by_correct_label": {
                label: {**count.report(), "mean_logp_correct": logp.value()}
                for label, (count, logp) in zip(self.labels, self.by_label, strict=True)
            },
            "confusion_predicted_x_correct": {
                label: dict(zip(self.labels, counts, strict=True))
                for label, counts in zip(self.labels, self.confusion, strict=True)
            },
            "per_name": [
                {
                    "name": name,
                    "n_rows": means.metrics[METRICS[0]].count,
                    **means.report(),
                    "bins_per_seed": {
                        str(seed): bins
                        for seed, bins in sorted(self.bins_per_name.get(name, {}).items())
                    },
                }
                for name, means in sorted(
                    self.names.items(),
                    key=lambda item: (
                        -item[1].metrics["logp_intact_minus_deranged"].value(),
                        item[0],
                    ),
                )
            ],
            "pairing_errors": self.pairing_errors,
        }
        if self.cell[0] == REGIMES[0]:
            result["stratification"] = self.stratification_report()
            result["closest_distractor_on_error"] = {
                group: stats.report() for group, stats in self.closest.items()
            }
        return result


def analyze(
    rows_path, summary_path, selected=DEFAULT_CELLS, *, allow_partial=False, require_selected=False
):
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes)
    summary_status = {key: summary.get(key) for key in ("complete", "rows_partial")}
    if not allow_partial and (
        summary_status["complete"] is not True or summary_status["rows_partial"] is not False
    ):
        raise ValueError(
            "Summary must have complete=true and rows_partial=false; "
            "use --allow-partial to override "
            f"(found complete={summary_status['complete']!r}, "
            f"rows_partial={summary_status['rows_partial']!r})"
        )
    expected = list(expected_counts(summary))
    available = defaultdict(set)
    for (seed, cell, _), _, _ in expected:
        if cell[1] is not None:
            available[cell].add(seed)
    missing = (selected or set()) - set(available)
    if require_selected and missing:
        cells = ", ".join(",".join(map(str, cell)) for cell in sorted(missing, key=str))
        raise ValueError(f"Requested cells absent from summary: {cells}")
    chosen = set(available) if selected is None else set(available) & selected
    labels = summary["labels"]
    analyses = {cell: CellAnalysis(cell, available[cell], labels) for cell in chosen}
    names = set(summary["names"])
    features, game_templates = {}, {}
    for report in summary["per_seed"]:
        seed = report["seed"]
        for regime, data in report["regimes"].items():
            game_templates[seed, regime] = set()
            for fold, split in enumerate(data["splits"]):
                game_templates[seed, regime].update(split["test_templates"])
                for name in split["test_names"]:
                    if name not in names:
                        raise ValueError(f"Unknown split name {name!r}")
                    features[seed, regime, fold, name] = (
                        name_bins(name, split["train_names"]) if regime == REGIMES[0] else {}
                    )
    counts = defaultdict(Count)
    templates = defaultdict(Count)
    pending = defaultdict(dict)
    bad_correct_flags = 0
    draws = summary["derangements"]
    shared_selected = {
        (seed, shared_key(cell[0], condition, cell[3]))
        for cell, analysis in analyses.items()
        for seed in analysis.seeds
        for condition in TEMPLATE_CONDITIONS
        if condition in COMMON or condition in LAYER_CONTROLS
    }

    def finish_seed(seed):
        for (cell, fold, name, _), pair in pending.pop(seed, {}).items():
            bins = features.get((seed, cell[0], fold, name))
            values = pair.values(draws) if bins is not None else None
            analyses[cell].add_pair(seed, name, bins, values)

    with rows_path.open("rb") as raw:
        hashing = HashingReader(raw)
        with gzip.GzipFile(fileobj=hashing, mode="rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "seed_complete" in row:
                    finish_seed(row["seed_complete"])
                    continue
                seed, regime, condition = row["seed"], row["regime"], row["condition"]
                if condition in COMMON or condition in LAYER_CONTROLS:
                    cell = shared_key(regime, condition, row.get("target_layer"))
                else:
                    cell = cell_key(row, regime, row["rank"])
                hit = int(row["predicted_label"] == row["correct_label"])
                bad_correct_flags += hit != row["correct"]
                counts[seed, cell, condition].add(hit)
                selected_cell = cell in chosen and seed in available[cell]
                if condition in TEMPLATE_CONDITIONS and (
                    selected_cell or (seed, cell) in shared_selected
                ):
                    templates[seed, cell, condition, row["template"]].add(hit)
                if not selected_cell or condition not in ("intact", "deranged"):
                    continue
                if condition == "intact":
                    analyses[cell].add_intact(row, hit)
                key = (cell, row["fold"], row["target"], row["template"])
                if key not in pending[seed]:
                    pending[seed][key] = Pair()
                pending[seed][key].add(row, hit)
        rows_hash = hashing.digest.hexdigest()
    for seed in list(pending):
        finish_seed(seed)
    check = cross_check(expected, counts)
    check["incorrect_row_flags"] = bad_correct_flags
    check["pairing_errors"] = sum(analysis.pairing_errors for analysis in analyses.values())
    check["passed"] = not (check["mismatches"] or bad_correct_flags or check["pairing_errors"])
    return {
        "sha256": {
            "rows": rows_hash,
            "summary": hashlib.sha256(summary_bytes).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "cross_check": check,
        "allow_partial": allow_partial,
        "summary_status": summary_status,
        "missing_requested_cells": [
            describe_cell(cell) for cell in sorted(missing, key=str)
        ],
        "templates": summary["templates"],
        "notes": {
            "counts": "Shared controls are compared for every target-layer copy in the summary.",
            "pairing": "One intact row minus the mean of its distinct derangement draws; "
            "no-message contrast uses the exact per-row delta written by ridge_bridge.",
            "stratification": "Bins are per (name, seed) and may overlap in names across seeds. "
            "Distances and prefixes use casefolded names in the row's own training fold. "
            "Pooled statistics are confounded with seed: they pool rows across seeds per name "
            "within each bin, then give every distinct name equal weight. Per-seed statistics "
            "average rows per name within each seed. Seed-centred statistics subtract the "
            "mean over names for the seed and cell from each (name, seed) mean, then average "
            "these residuals per name within each bin. All SEs use sample SD over names.",
            "closest": "All tied nearest distractors count as closest. The tie-aware expected "
            "rate averages the fraction of nearest distractors on error rows; unique "
            "nearest rows have the uniform 1/3 reference. Name-clustered rates and the "
            "tie-aware expected rate average per-name rates with equal name weight; "
            "SEs use sample SD over names.",
        },
        "cells": [
            analyses[cell].report(templates, game_templates) for cell in sorted(chosen, key=str)
        ],
    }


def self_test():
    """Exercise a consistent CLI input and a deliberately false summary count."""
    with tempfile.TemporaryDirectory() as directory:
        rows = Path(directory) / "rows.jsonl.gz"
        summary = Path(directory) / "summary.json"
        cell = describe_cell(("held_out_names", "name_last_token", 11, 0, "full"))
        record = {
            **cell,
            "seed": 0,
            "condition": "intact",
            "fold": 0,
            "target": "Alice",
            "template": 0,
            "candidates": ["Alice", "Bob", "Carol", "David"],
            "predicted_label": 0,
            "correct_label": 0,
            "correct": True,
            "logp_correct": -0.5,
            "delta_logp_vs_no_message": 0.5,
        }
        with gzip.open(rows, "wt", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n\n")
            output.write(
                json.dumps(
                    {
                        **record,
                        "condition": "deranged",
                        "derangement": 0,
                        "logp_correct": -1.0,
                        "delta_logp_vs_no_message": 0.0,
                    }
                )
                + "\n"
            )
        stats = {"correct": 1, "total": 1}
        data = {
            "complete": True,
            "rows_partial": False,
            "labels": ["A", "B", "C", "D"],
            "names": record["candidates"],
            "templates": ["{name}"],
            "derangements": 1,
            "per_seed": [
                {
                    "seed": 0,
                    "regimes": {
                        "held_out_names": {
                            "splits": [
                                {
                                    "train_names": ["Bob", "Carol", "David"],
                                    "test_names": ["Alice"],
                                    "test_templates": [0],
                                }
                            ],
                            "shared_controls": {},
                            "cells": [
                                {
                                    **cell,
                                    "game": {
                                        "full": {
                                            "conditions": {
                                                "intact": stats,
                                                "deranged": stats.copy(),
                                            }
                                        }
                                    },
                                }
                            ],
                        }
                    },
                }
            ],
        }
        summary.write_text(
            json.dumps(data),
            encoding="utf-8",
        )
        report_path = Path(directory) / "report.json"
        status = main(
            [
                "--rows", str(rows),
                "--summary", str(summary),
                "--out", str(report_path),
                "--all-cells",
            ]
        )
        if status != 0 or not json.loads(report_path.read_text())["cross_check"]["passed"]:
            raise RuntimeError(f"Known-good CLI analysis failed: exit status {status}")
        stats["correct"] = 0
        summary.write_text(json.dumps(data), encoding="utf-8")
        check = analyze(rows, summary, None)["cross_check"]
        if (
            check["passed"]
            or check["mismatches"] != 1
            or check["details"][0]["observed"]
            != {
                "correct": 1,
                "total": 1,
            }
        ):
            raise RuntimeError(f"Known-bad cross-check failed: {check}")
    print("Self-test passed: consistent input accepted; deliberately wrong correct count detected.")


def parse_cell(value):
    try:
        regime, site, sender, target, rank = value.split(",")
        if regime not in REGIMES or site not in ("name_last_token", "final_token"):
            raise ValueError
        return regime, site, int(sender), target if target == "embed" else int(target), str(rank)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected REGIME,SITE,SENDER,TARGET,RANK") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--cells", nargs="+", type=parse_cell, metavar="REGIME,SITE,SENDER,TARGET,RANK"
    )
    selection.add_argument("--all-cells", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        if not any((args.rows, args.summary, args.out)):
            return 0
    if not all((args.rows, args.summary, args.out)):
        parser.error("--rows, --summary and --out are required")
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Output already exists: {args.out}")
    selected = None if args.all_cells else set(args.cells) if args.cells else DEFAULT_CELLS
    try:
        result = analyze(
            args.rows,
            args.summary,
            selected,
            allow_partial=args.allow_partial,
            require_selected=args.cells is not None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    if not result["cross_check"]["passed"]:
        print("Cross-check failed; see output cross_check block.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
