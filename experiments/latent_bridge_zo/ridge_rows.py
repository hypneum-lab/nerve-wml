"""Stream ridge_bridge game rows into offline, spelling-aware diagnostics.

Use --cells REGIME,SITE,SENDER,TARGET,RANK[,MODE] to select cells (space-separated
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
from itertools import product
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
MODES = ("reconstruction", "game")
FITTED = ("intact", "deranged", "deranged_in_candidates", "shuffled_fit")
CONTROLS = ("no_message", "text", "native")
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
    deranged_hits: int = 0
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
            self.deranged_hits += hit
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
    fields = ("regime", "site", "sender_layer", "target_layer", "rank", "selection_mode")
    return dict(zip(fields[: len(cell)], cell, strict=True))


def cell_key(row, regime, rank, mode=None):
    base = regime, row["site"], row["sender_layer"], row["target_layer"], str(rank)
    return base if mode is None else (*base, mode)


def has_modes(summary):
    return (
        summary.get("schema_version", 0) >= 4
        or "selection_modes" in summary
        or any(
            "selection_modes" in cell
            for report in summary["per_seed"]
            for data in report["regimes"].values()
            for cell in data["cells"]
        )
    )


def mode_reports(cell, modern):
    if not modern:
        return {None: cell}
    reports = cell.get("selection_modes", {})
    if set(reports) != set(MODES):
        raise ValueError(f"Missing or unexpected selection modes for {cell['site']}")
    return reports


def run_axes(summary):
    config = summary.get("config", {})
    return [
        config.get(key) or summary.get(axis)
        for key, axis in (
            ("sites", "sites"),
            ("sender_layer_filter", "sender_layers"),
            ("target_layer_filter", "target_layers"),
            ("game_ranks", "game_ranks"),
        )
    ]


def default_cells(summary, *, skipped=None):
    axes = dict(
        zip(("site", "sender_layer", "target_layer", "rank"), run_axes(summary), strict=True)
    )
    selected = set()
    for regime, (site, sender), target, mode in product(
        REGIMES,
        (("name_last_token", 11), ("name_last_token", 21), ("final_token", 21)),
        (0, "embed"),
        MODES,
    ):
        cell = (regime, site, sender, target, "full", mode)
        reasons = [
            {"axis": axis, "value": value}
            for (axis, allowed), value in zip(axes.items(), cell[1:-1], strict=True)
            if allowed is not None and str(value) not in set(map(str, allowed))
        ]
        if not reasons:
            selected.add(cell)
        elif skipped is not None:
            skipped.append({**describe_cell(cell), "reasons": reasons})
    return selected


def shared_key(regime, condition, layer=None):
    return regime, None, None, layer if condition in LAYER_CONTROLS else None, None


def expected_counts(summary, modern=None):
    """Yield every summary comparison, including each copy of common controls."""
    if modern is None:
        modern = has_modes(summary)
    for report in summary["per_seed"]:
        seed = report["seed"]
        for regime, data in report["regimes"].items():
            for layer, conditions in data["shared_controls"].items():
                target = int(layer) if layer.isdecimal() else layer
                for condition, stats in conditions.items():
                    yield (seed, shared_key(regime, condition, target), condition), stats, target
            for cell in data["cells"]:
                for mode, mode_report in mode_reports(cell, modern).items():
                    for rank, game in mode_report["game"].items():
                        key = cell_key(cell, regime, rank, mode)
                        for condition, stats in game["conditions"].items():
                            yield (seed, key, condition), stats, None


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
        "conditions_compared": fitted,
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
        self.label_counts = {c: [Count() for _ in labels] for c in FITTED + CONTROLS}
        self.non_a_deltas = {c: defaultdict(Mean) for c in ("deranged", "no_message")}
        self.groups = {
            factor: defaultdict(Count) for factor in ("template", "correct_label", "name")
        }
        self.pairing_errors = 0

    def add_intact(self, row, hit):
        correct, predicted = row["correct_label"], row["predicted_label"]
        count, logp = self.by_label[correct]
        count.add(hit)
        logp.add(row["logp_correct"])
        self.confusion[predicted][correct] += 1
        if self.cell[0] == REGIMES[0]:
            self.groups["template"][row["seed"], row["template"]].add(hit)
            self.groups["correct_label"][correct].add(hit)
            self.groups["name"][row["target"]].add(hit)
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
        result["label_accuracy"] = {}
        for condition, counts in self.label_counts.items():
            non_a = Count()
            for count in counts[1:]:
                non_a.merge(count)
            result["label_accuracy"][condition] = {
                "by_correct_label": {
                    label: count.report() for label, count in zip(self.labels, counts, strict=True)
                },
                "not_A": non_a.report(),
            }
        result["not_A_intact_minus"] = {
            condition: name_stats([mean.value() for mean in names.values()])
            for condition, names in self.non_a_deltas.items()
        }
        if self.cell[0] == REGIMES[0]:
            result["descriptive_eta_squared"] = {}
            for factor, groups in self.groups.items():
                total = sum(group.total for group in groups.values())
                result["descriptive_eta_squared"][factor] = {
                    "eta_squared": eta_squared(groups),
                    "null_reference": (len(groups) - 1) / (total - 1) if total > 1 else None,
                }
            result["stratification"] = self.stratification_report()
            result["closest_distractor_on_error"] = {
                group: stats.report() for group, stats in self.closest.items()
            }
        return result


def eta_squared(groups):
    total = sum(group.total for group in groups.values())
    hits = sum(group.correct for group in groups.values())
    if hits == 0 or hits == total:
        return None
    mean = hits / total
    between = sum(g.total * (g.correct / g.total - mean) ** 2 for g in groups.values())
    return between / (total * mean * (1 - mean))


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
    modern = has_modes(summary)
    skipped_default_cells = []
    if modern and selected is DEFAULT_CELLS:
        selected = default_cells(summary, skipped=skipped_default_cells)
    elif modern and selected is not None:
        expanded = set()
        for cell in selected:
            if len(cell) == 5:
                expanded.update((*cell, mode) for mode in MODES)
            else:
                expanded.add(cell)
        selected = expanded
    expected = list(expected_counts(summary, modern))
    available = defaultdict(set)
    for (seed, cell, _), _, _ in expected:
        if cell[1] is not None:
            available[cell].add(seed)
    missing = (selected or set()) - set(available)
    if modern:
        seeds = {report["seed"] for report in summary["per_seed"]}
        required = set(available) | (selected or set())
        sites, senders, targets, ranks = run_axes(summary)
        if all((sites, senders, targets, ranks)):
            required.update(product(REGIMES, sites, senders, targets, map(str, ranks), MODES))
        missing.update(cell for cell in required if available.get(cell) != seeds)
    if (require_selected or modern) and missing:
        cells = ", ".join(",".join(map(str, cell)) for cell in sorted(missing, key=str))
        raise ValueError(f"Requested cells absent from summary: {cells}")
    chosen = set(available) if selected is None else set(available) & selected
    if not chosen:
        print("Warning: no cells selected for analysis.", file=sys.stderr)
    compared = {cell[:-1] for cell in chosen} if modern else set()
    tracked = {(*base, mode) for base in compared for mode in MODES} | chosen
    alphas = defaultdict(dict)
    contrasts = {
        base: {metric: defaultdict(Mean) for metric in ("accuracy", "logp_correct")}
        for base in compared
    }
    labels = summary["labels"]
    analyses = {cell: CellAnalysis(cell, available[cell], labels) for cell in tracked}
    names = set(summary["names"])
    features, game_templates = {}, {}
    for report in summary["per_seed"]:
        seed = report["seed"]
        for regime, data in report["regimes"].items():
            for cell in data["cells"] if modern else ():
                for mode, report_data in mode_reports(cell, modern).items():
                    for rank in report_data["game"]:
                        base = cell_key(cell, regime, rank)
                        if base in compared:
                            folds = (
                                report_data["held_out_name_folds"]
                                if regime == REGIMES[0]
                                else [report_data["seen_names_fit"]]
                            )
                            alphas[base].setdefault(str(seed), {})[mode] = {
                                str(fold.get("fold", 0)): fold["alpha"] for fold in folds
                            }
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

    shared_hits = defaultdict(dict)

    def finish_seed(seed):
        controls = shared_hits.pop(seed, {})
        pairs = pending.pop(seed, {})
        for (cell, episode), pair in pairs.items():
            fold, name, _, label, _ = episode
            analysis = analyses[cell]
            bins = features.get((seed, cell[0], fold, name))
            values = pair.values(draws) if bins is not None else None
            analysis.add_pair(seed, name, bins, values)
            if values is None:
                continue
            if label:
                delta = pair.hit - pair.deranged_hits / draws
                analysis.non_a_deltas["deranged"][name].add(delta)
            for condition in CONTROLS:
                key = (shared_key(cell[0], condition, cell[3]), condition, episode)
                if key not in controls:
                    analysis.pairing_errors += 1
                    continue
                hit = controls[key]
                analysis.label_counts[condition][label].add(hit)
                if label and condition == "no_message":
                    analysis.non_a_deltas[condition][name].add(pair.hit - hit)
            if modern:
                base, mode = cell[:-1], cell[-1]
                other = "reconstruction" if mode == "game" else "game"
                counterpart = pairs.get(((*base, other), episode))
                if counterpart is None or counterpart.intact.count != 1:
                    analysis.pairing_errors += 1
                elif mode == "game":
                    contrasts[base]["accuracy"][name].add(pair.hit - counterpart.hit)
                    contrasts[base]["logp_correct"][name].add(
                        pair.intact.value() - counterpart.intact.value()
                    )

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
                    cell = cell_key(row, regime, row["rank"], row.get("selection_mode"))
                hit = int(row["predicted_label"] == row["correct_label"])
                bad_correct_flags += hit != row["correct"]
                counts[seed, cell, condition].add(hit)
                selected_cell = cell in tracked and seed in available[cell]
                if condition in TEMPLATE_CONDITIONS and (
                    selected_cell or (seed, cell) in shared_selected
                ):
                    templates[seed, cell, condition, row["template"]].add(hit)
                if not selected_cell and (seed, cell) not in shared_selected:
                    continue
                episode = (
                    row["fold"],
                    row["target"],
                    row["template"],
                    row["correct_label"],
                    tuple(row["candidates"]),
                )
                if condition in CONTROLS and (seed, cell) in shared_selected:
                    key = (cell, condition, episode)
                    if key in shared_hits[seed]:
                        raise ValueError(f"Duplicate shared row for seed {seed}: {key}")
                    shared_hits[seed][key] = hit
                if selected_cell and condition in FITTED:
                    analyses[cell].label_counts[condition][row["correct_label"]].add(hit)
                if not selected_cell or condition not in ("intact", "deranged"):
                    continue
                if condition == "intact":
                    analyses[cell].add_intact(row, hit)
                key = (cell, episode)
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
        "missing_requested_cells": [describe_cell(cell) for cell in sorted(missing, key=str)],
        "skipped_default_cells": skipped_default_cells,
        "templates": summary["templates"],
        "notes": {
            "variance": "Descriptive one-way eta squared for intact binary row outcomes. "
            "With no effect, the expected eta squared for 0/1 outcomes is about (g-1)/(N-1) "
            "for g groups and N rows. The template factor groups by (seed, template) and "
            "therefore absorbs the seed effect across seeds. Each share describes one factor "
            "on its own.",
            "counts": "Shared controls are compared for every target-layer copy in the summary. "
            "The unit of cells_compared and conditions_compared is cell x condition "
            "within each seed.",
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
        "selection_mode_comparisons": [
            {
                **describe_cell(base),
                "alphas_by_seed_and_fold": alphas[base],
                "game_minus_reconstruction": {
                    metric: name_stats([mean.value() for mean in names.values()])
                    for metric, names in contrasts[base].items()
                },
            }
            for base in sorted(compared, key=str)
        ],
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
            for condition in CONTROLS:
                print(json.dumps({**record, "condition": condition}), file=output)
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
                            "shared_controls": {
                                "0": {condition: stats.copy() for condition in CONTROLS}
                            },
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
                "--rows",
                str(rows),
                "--summary",
                str(summary),
                "--out",
                str(report_path),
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
        stats["correct"] = 1
        data["schema_version"] = 4
        regime = data["per_seed"][0]["regimes"]["held_out_names"]
        fitted = regime["cells"][0]
        game = fitted["game"]
        fitted["selection_modes"] = {
            mode: {"game": game, "held_out_name_folds": [{"fold": 0, "alpha": 1.0}]}
            for mode in MODES
        }
        fitted["game"] = "selection_modes.reconstruction.game"
        with gzip.open(rows, "rt", encoding="utf-8") as source:
            original = [json.loads(line) for line in source if line.strip()]
        with gzip.open(rows, "wt", encoding="utf-8") as output:
            for row in original:
                if row["condition"] in CONTROLS:
                    print(json.dumps(row), file=output)
                else:
                    for mode in MODES:
                        print(json.dumps({**row, "selection_mode": mode}), file=output)
        summary.write_text(json.dumps(data), encoding="utf-8")
        modern = analyze(rows, summary, None)
        if not modern["cross_check"]["passed"] or len(modern["selection_mode_comparisons"]) != 1:
            raise RuntimeError("Two-mode self-test failed")
    print("Self-test passed: consistent input accepted; deliberately wrong correct count detected.")


def parse_cell(value):
    try:
        regime, site, sender, target, rank, *mode = value.split(",")
        if mode and (len(mode) != 1 or mode[0] not in MODES):
            raise ValueError
        if regime not in REGIMES or site not in ("name_last_token", "final_token"):
            raise ValueError
        return (
            regime,
            site,
            int(sender),
            target if target == "embed" else int(target),
            rank,
            *mode,
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected REGIME,SITE,SENDER,TARGET,RANK[,MODE]") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--cells", nargs="+", type=parse_cell, metavar="REGIME,SITE,SENDER,TARGET,RANK[,MODE]"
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
