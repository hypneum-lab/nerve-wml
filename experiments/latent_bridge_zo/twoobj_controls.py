"""Position, binding, sensitivity and necessity controls for the two-object self-graft."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product
from math import ceil, sqrt
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy.stats import t

from . import twoobj
from .ridge_bridge import ridge_fit

PROBE_SITES = ("delimiter", "before_end", "question_first", "before_colour")
GRAFT_SITES = {
    "delimiter": ("delimiter",),
    "first_colour": ("first",),
    "second_colour": ("second",),
    "both_colours": twoobj.SLOTS,
}
CONDITIONS = ("zero", "deranged", "mean")
AMPLITUDES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.25)
PUBLISHED_END = {
    0: {"first": 1.0, "second": 1.0, "pair": 1.0},
    4: {"first": 0.8828, "second": 1.0, "pair": 0.9102},
    8: {"first": 0.8242, "second": 1.0, "pair": 0.9062},
    12: {"first": 0.8438, "second": 0.9883, "pair": 0.8906},
    16: {"first": 0.8711, "second": 0.9922, "pair": 0.8516},
    20: {"first": 0.7773, "second": 1.0, "pair": 0.7383},
    24: {"first": 0.8594, "second": 0.9688, "pair": 0.6875},
}
PUBLISHED_END_SOURCE = (
    "docs/superpowers/research/2026-12-20-latent-bridge-zo/cells.json, "
    "twoobj_full2.probe_delimiter_acc_by_block"
)
REFERENCE_SPLIT = [[2, 11, 3, 10], [0, 4, 7, 5], [14, 12, 6, 9], [13, 8, 1, 15]]
REPRODUCTION_ATOL = 0.0157
MIN_COLOUR_DROP = 0.25
SENSITIVITY_DRAWS = 5
ALPHA = 0.05


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_profiles: int = twoobj.MAX_PROFILES
    layers: tuple[int, ...] = twoobj.SRC_LAYERS
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False

    def validate(self) -> None:
        twoobj.Config(
            self.receiver,
            self.receiver_rev,
            self.out,
            seeds=self.seeds,
            n_profiles=self.n_profiles,
            src_layers=self.layers,
            tgt_layers=self.layers,
            batch_size=self.batch_size,
            device=self.device,
            smoke=self.smoke,
        ).validate()
        if 0 not in self.layers:
            raise ValueError("Block 0 is required for the necessity control")


def planned_forwards(config: Config) -> tuple[int, int]:
    """Both query roles per seed, including embedding ablation, plus K2 capture."""
    sweeps = (
        2 * len(config.seeds) * (2 + len(config.layers) * len(GRAFT_SITES) * len(CONDITIONS)) + 1
    )
    return sweeps * ceil(config.n_profiles / config.batch_size), sweeps * config.n_profiles


def reverse_query(query: twoobj.Query) -> twoobj.Query:
    """Swap sentences while preserving the queried noun, colours and candidate order."""
    profile = replace(
        query.profile, nouns=query.profile.nouns[::-1], colours=query.profile.colours[::-1]
    )
    return replace(query, profile=profile, object_index=1 - query.object_index)


def prepare_sites(receiver, rows, tokens) -> twoobj.PreparedProfile:
    prepared = twoobj.prepare_rows(receiver, rows, (True, True), tokens)
    # Use the same offset-aware tokenizer preparation for the question's first
    # word, which can span several tokens or include a preceding newline.
    question_prompts = []
    for row in rows:
        prompt = row.prompt((True, True))
        start = prompt.start + len(twoobj.DELIMITER) + 1
        word = prompt.content[start:].split(maxsplit=1)[0]
        question_prompts.append(replace(prompt, word=word, start=start))
    questions = receiver.prepare_positioned(question_prompts)
    batch = prepared.batch
    if not (
        torch.equal(batch.input_ids, questions.input_ids)
        and torch.equal(batch.attention_mask, questions.attention_mask)
    ):
        raise RuntimeError("Question anchor changed tokenization")
    sites = {
        **prepared.sites,
        "before_end": prepared.sites["delimiter"] - 1,
        "question_first": torch.tensor(
            [example["token_span"][0] for example in questions.examples],
            device=batch.positions.device,
        ),
        "before_colour": prepared.sites["first"] - 1,
    }
    for i, row in enumerate(rows):
        before, first, second, pre_end, end, question = (
            int(sites[site][i])
            for site in (
                "before_colour",
                "first",
                "second",
                "before_end",
                "delimiter",
                "question_first",
            )
        )
        if not (
            0
            <= before
            < first
            < second
            <= pre_end
            < end
            < question
            < batch.examples[i]["first_candidate_position"]
        ):
            raise RuntimeError("Invalid ordering of probe and graft sites")
        if not batch.attention_mask[i, before]:
            raise RuntimeError("Pre-colour control position is padding")
        # Every factorial group has an identical causal prefix at this site.
        prefix = batch.input_ids[i, : before + 1][batch.attention_mask[i, : before + 1].bool()]
        if i == 0 or row.profile.group != rows[i - 1].profile.group:
            reference_prefix = prefix
        elif not torch.equal(prefix, reference_prefix):
            raise RuntimeError("Pre-colour causal prefix varies within a group")
    return twoobj.PreparedProfile(batch, sites)


def audit_sites(receiver, prepared, rows, audit):
    """Record one complete tokenization per group and all observed site token IDs."""
    for i, row in enumerate(rows):
        for site, positions in prepared.sites.items():
            token = int(prepared.batch.input_ids[i, int(positions[i])])
            audit["site_tokens"].setdefault(site, {})[token] = receiver.tokenizer.decode(
                [token], clean_up_tokenization_spaces=False
            )
        if i == 0 or row.profile.group != rows[i - 1].profile.group:
            batch = replace(
                prepared.batch,
                input_ids=prepared.batch.input_ids[i : i + 1],
                attention_mask=prepared.batch.attention_mask[i : i + 1],
                examples=prepared.batch.examples[i : i + 1],
                positions=prepared.batch.positions[i : i + 1],
            )
            sample = twoobj.PreparedProfile(
                batch, {site: pos[i : i + 1] for site, pos in prepared.sites.items()}
            )
            audit["examples"][row.profile.group] = twoobj.audit_row(receiver, sample)


def probe_targets(profiles):
    groups = torch.tensor([p.group for p in profiles])
    labels = tuple(
        torch.tensor([twoobj.COLOURS.index(p.colours[i]) for p in profiles]) for i in range(2)
    )
    return groups, labels, twoobj.probe_split(profiles)


def chance_check(probe):
    """Record compatibility with chance and no significant above-chance decoding."""
    lower, upper = probe["wilson_95"]
    chance = probe["chance"]
    return {
        "accuracy": probe["test_accuracy"],
        "chance": chance,
        "wilson_95": probe["wilson_95"],
        "p_value": probe["permutation_null"]["p_value"],
        "passed": lower <= chance <= upper and probe["permutation_null"]["p_value"] > ALPHA,
    }


def reproduction_check(config, split, layer, name, probe):
    published = PUBLISHED_END.get(layer, {}).get(name)
    differences = []
    if config.n_profiles != 256:
        differences.append("reference uses 256 profiles")
    if config.seeds[0] != 0:
        differences.append("reference uses first seed 0")
    if config.batch_size != 64:
        differences.append("reference uses batch size 64")
    if split != REFERENCE_SPLIT:
        differences.append("reference uses the default 256-profile split")
    if published is None:
        differences.append("no published value for this block")
    accuracy = probe["test_accuracy"]
    error = abs(accuracy - published) if published is not None else None
    return {
        "source": PUBLISHED_END_SOURCE,
        "published_accuracy": published,
        "accuracy": accuracy,
        "absolute_error": error,
        "atol": REPRODUCTION_ATOL,
        "p_value": probe["permutation_null"]["p_value"],
        "blocking": not differences,
        "non_blocking_reasons": differences,
        "passed": error <= REPRODUCTION_ATOL if error is not None else None,
    }


def position_probes(bank, profiles, config, device, output):
    groups, labels, split = probe_targets(profiles)
    output.update(split=split, lambda_candidates=twoobj.RIDGE_LAMBDAS, positions={}, checks={})
    for site, layer in product(PROBE_SITES, config.layers):
        probes = output["positions"].setdefault(site, {}).setdefault(layer, {})
        targets = {name: (label, 4) for name, label in zip(twoobj.SLOTS, labels, strict=True)}
        if site == "delimiter":
            targets["pair"] = (4 * labels[0] + labels[1], 16)
        for name, (target, n_classes) in targets.items():
            probe = twoobj.ridge_probe(
                bank[site, layer].to(device), target, groups, split, n_classes
            )
            probes[name] = probe
            key = f"{site}/{layer}/{name}"
            if site == "delimiter":
                check = reproduction_check(config, split, layer, name, probe)
                output["checks"][key] = check
                if check["blocking"] and not check["passed"]:
                    raise RuntimeError(f"Known-good End probe failed: {key}: {check}")
            if site == "before_colour":
                check = {**chance_check(probe), "by_construction": True}
                output["checks"][key] = check
                if not check["passed"]:
                    raise RuntimeError(f"Known-bad probe failed: {key}: {check}")


def cross_order_probe(source, target, source_labels, target_labels, groups, split):
    """Nested source-order CV, refit on source groups, test on reversed held-out groups.

    Use a shared within-group row permutation for the paired labels in each
    order. Ridge projections are label-independent; all null draws select their
    own penalty using only source-order inner validation predictions.
    """
    source, target = source.double(), target.double()
    groups = groups.to(source.device)
    source_labels, target_labels = source_labels.to(source.device), target_labels.to(source.device)
    group_rows = torch.stack([(groups == group).nonzero().flatten() for group in groups.unique()])
    generator = torch.Generator(device=source.device).manual_seed(0)
    n_perm = twoobj.PROBE_PERMUTATIONS
    shuffle = torch.rand(
        (n_perm, *group_rows.shape), generator=generator, device=source.device, dtype=source.dtype
    ).argsort(dim=-1)
    identity = torch.arange(len(groups), device=source.device)
    permuted = identity.expand(n_perm, -1).clone()
    permuted[:, group_rows.flatten()] = (
        group_rows.expand(n_perm, -1, -1).gather(2, shuffle).flatten(1)
    )
    indices = torch.cat((identity[None], permuted)).T
    train_labels = source_labels[indices]
    test_labels = target_labels[indices]
    responses = torch.nn.functional.one_hot(train_labels, 4).double().flatten(1)
    folds = [
        torch.isin(groups, torch.tensor(ids, device=source.device)).nonzero().flatten()
        for ids in split
    ]
    penalties = twoobj.RIDGE_LAMBDAS

    def counts(train, test, features, labels):
        x = source[train]
        mean, std = x.mean(0), x.std(0, unbiased=False)
        std = torch.where(std > 0, std, 1.0)
        x = (x - mean) / std
        other = (features[test] - mean) / std
        scale = float(x.square().sum(1).mean().clamp_min(1e-12))
        # Fitting the identity gives the linear projection for every response
        # column, including the intercept. Reuse the repository ridge solver.
        eye = torch.eye(len(train), device=x.device, dtype=x.dtype)
        projections = torch.stack(
            [ridge_fit(x, eye, penalty * scale, dual=True).predict(other) for penalty in penalties]
        )
        predictions = (
            (projections @ responses[train])
            .reshape(len(penalties), len(test), n_perm + 1, 4)
            .argmax(-1)
        )
        return (predictions == labels[test]).sum(1)

    correct = torch.zeros(n_perm + 1, device=source.device, dtype=torch.long)
    fold_results = []
    for i, held_out in enumerate(folds):
        inner = [f for j, f in enumerate(folds) if i != j]
        validation = sum(
            counts(torch.cat([f for k, f in enumerate(inner) if k != j]), val, source, train_labels)
            for j, val in enumerate(inner)
        )
        best = validation.argmax(0)
        train = torch.cat(inner)
        held_correct = counts(train, held_out, target, test_labels).gather(0, best[None])[0]
        correct += held_correct
        fold_results.append(
            {
                "test_groups": split[i],
                "n_test": len(held_out),
                "lambda": penalties[int(best[0])],
                "validation_accuracy": float(validation[best[0], 0].double() / len(train)),
                "test_accuracy": float(held_correct[0].double() / len(held_out)),
            }
        )
    accuracy = correct.double() / len(groups)
    null = accuracy[1:]
    return {
        "test_accuracy": float(accuracy[0]),
        "chance": 0.25,
        "n_test": len(groups),
        "folds": fold_results,
        "permutation_null": {
            "n_permutations": n_perm,
            "mean": float(null.mean()),
            "p95": float(null.quantile(0.95)),
            "p_value": (1 + int((correct[1:] >= correct[0]).sum())) / (n_perm + 1),
        },
    }


def binding_probes(bank, reversed_bank, profiles, config, device, output):
    groups, labels, split = probe_targets(profiles)
    pairs = {p.group: p.nouns for p in profiles}
    output["noun_pairs_seen_in_training"] = all(
        {pairs[g] for g in held_out} <= {pair for g, pair in pairs.items() if g not in held_out}
        for held_out in split
    )
    for layer in config.layers:
        ordinary = bank["delimiter", layer].to(device)
        reversed_states = reversed_bank["delimiter", layer].to(device)
        output[layer] = directions = {}
        for direction, source, target, first, second in (
            ("original_to_reversed", ordinary, reversed_states, labels[0], labels[1]),
            ("reversed_to_original", reversed_states, ordinary, labels[1], labels[0]),
        ):
            directions[direction] = {
                name: cross_order_probe(source, target, a, b, groups, split)
                for name, a, b in (
                    ("noun_first_original", labels[0], labels[0]),
                    ("noun_second_original", labels[1], labels[1]),
                    ("mentioned_first", first, second),
                )
            }
        same_order = {
            name: twoobj.ridge_probe(reversed_states, label, groups, split, 4)
            for name, label in zip(
                ("noun_first_original", "noun_second_original"), labels, strict=True
            )
        }
        same_order["mentioned_first"] = same_order["noun_second_original"]
        directions["reversed_to_reversed"] = same_order


def sensitivity_labels(profiles, seed):
    """Random binary tables with two positives per row and column of each colour grid."""
    rows = [np.isin(np.arange(4), pair) for pair in combinations(range(4), 2)]
    tables = [
        np.stack(table) for table in product(rows, repeat=4) if np.all(np.sum(table, axis=0) == 2)
    ]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 19]))
    labels = []
    for group in twoobj.batches(profiles, 16):
        table = tables[int(rng.integers(len(tables)))]
        labels.extend(int(table[tuple(twoobj.COLOURS.index(c) for c in p.colours)]) for p in group)
    return torch.tensor(labels)


def sensitivity_probe(bank, profiles, config, device, output):
    groups, _, split = probe_targets(profiles)
    layer = sorted(config.layers)[len(config.layers) // 2]
    seed = config.seeds[0]
    features = bank["delimiter", layer].to(device=device, dtype=torch.float64)
    unit = features.std(0, unbiased=False).mean()
    output.update(layer=layer, seed=seed, mean_dimension_std=float(unit), draws=[])
    if not unit > 0:
        raise RuntimeError("Sensitivity amplitude unit is zero")
    for draw_seed in np.random.SeedSequence(seed).spawn(SENSITIVITY_DRAWS):
        label_seed, direction_seed = map(int, draw_seed.generate_state(2, dtype=np.uint64))
        labels = sensitivity_labels(profiles, label_seed).to(device)
        generator = torch.Generator(device=features.device).manual_seed(direction_seed)
        direction = torch.randn(
            features.shape[1], device=features.device, dtype=features.dtype, generator=generator
        )
        direction = direction / direction.square().mean().sqrt()
        code = (2 * labels[:, None] - 1) * direction
        baseline = twoobj.ridge_probe(features, labels, groups, split, 2)
        check = chance_check(baseline)
        draw = {
            "label_seed": label_seed,
            "direction_seed": direction_seed,
            "labels": labels.tolist(),
            "baseline": baseline,
            "baseline_at_chance": check["passed"],
            "checks": {"amplitude_zero": {**check, "blocking": False}},
            "amplitudes": [],
        }
        output["draws"].append(draw)
        for amplitude in AMPLITUDES:
            planted = features + amplitude * unit * code
            draw["amplitudes"].append(
                {
                    "amplitude": amplitude,
                    "per_row_rms": float(amplitude * unit),
                    **twoobj.ridge_probe(planted, labels, groups, split, 2),
                }
            )
        detected = next(
            (
                item["amplitude"]
                for item in draw["amplitudes"]
                if item["permutation_null"]["p_value"] <= ALPHA
            ),
            None,
        )
        draw["smallest_detected_amplitude"] = detected if check["passed"] else None
        draw["status"] = (
            "limit_not_interpretable" if not check["passed"]
            else "no_detection" if detected is None else "detected"
        )
    valid = [draw for draw in output["draws"] if draw["baseline_at_chance"]]
    limits = [
        draw["smallest_detected_amplitude"]
        for draw in valid
        if draw["smallest_detected_amplitude"] is not None
    ]
    output.update(
        n_baselines_at_chance=len(valid),
        n_valid_detections=len(limits),
        median_smallest_detected_amplitude=median(limits) if limits else None,
        status=(
            "limit_not_interpretable" if not valid
            else "no_detection" if not limits else "detected"
        ),
    )


def paired_clusters(results, baseline, queries, profiles, scores, baseline_scores):
    labels = torch.tensor([[row.correct_label for row in rows] for rows in queries])
    predicted = torch.stack([result.label_logits.argmax(-1) for result in results])
    original = torch.stack([result.label_logits.argmax(-1) for result in baseline])
    correct_delta = (predicted == labels).double() - (original == labels).double()
    logp_delta = scores - baseline_scores
    label_delta = (
        torch.nn.functional.one_hot(predicted, 4).double()
        - torch.nn.functional.one_hot(original, 4).double()
    )
    differences = torch.cat((correct_delta[..., None], logp_delta[..., None], label_delta), dim=-1)
    groups = torch.tensor([p.group for p in profiles])
    ids = groups.unique()
    means = torch.stack([differences[:, groups == group].mean(dim=(0, 1)) for group in ids])
    average = means.mean(0)
    se = means.std(0, unbiased=True) / sqrt(len(ids))
    half_width = float(t.ppf(0.975, df=len(ids) - 1)) * se
    return {
        "n_clusters": len(ids),
        "metrics": {
            name: {
                "mean": float(average[i]),
                "cluster_se": float(se[i]),
                "ci95": [float(average[i] - half_width[i]), float(average[i] + half_width[i])],
            }
            for i, name in enumerate(("accuracy", "logp_correct", *twoobj.LABELS))
        },
        "per_group": [
            {
                "group": int(group),
                "accuracy": float(mean[0]),
                "logp_correct": float(mean[1]),
                "label_proportion": mean[2:].tolist(),
            }
            for group, mean in zip(ids, means, strict=True)
        ],
    }


def capture_rows(receiver, rows, config, tokens, layers, audit=None):
    batches, results, parts = [], [], {}
    for chunk in twoobj.batches(rows, config.batch_size):
        prepared = prepare_sites(receiver, chunk, tokens)
        if audit is not None:
            audit_sites(receiver, prepared, chunk, audit)
        result, states = twoobj.capture_profile(receiver, prepared, layers)
        results.append(result)
        batches.append((chunk, prepared))
        for key, state in states.items():
            parts.setdefault(key, []).append(state.cpu())
    return (
        batches,
        twoobj.concatenate(results),
        {key: torch.cat(values) for key, values in parts.items()},
    )


def graft_condition(receiver, batches, bank, sites, layer, condition, mapping):
    vectors = {}
    for site in sites:
        states = bank[site, layer]
        if condition == "zero":
            vectors[site] = torch.zeros_like(states)
        elif condition == "deranged":
            vectors[site] = states[[mapping[i] for i in range(len(states))]]
        else:
            vectors[site] = states.double().mean(0).to(states.dtype).expand_as(states)
    results = []
    for rows, target in batches:
        ids = [row.profile.id for row in rows]
        selected = {
            site: vector[ids].to(target.batch.positions.device) for site, vector in vectors.items()
        }
        results.append(twoobj.graft_profile(receiver, target, layer, selected, "replace"))
    return twoobj.concatenate(results)


def zero_colour_embedding(receiver, batches, bank, site):
    results = []
    for rows, target in batches:
        ids = [row.profile.id for row in rows]
        device = target.batch.positions.device
        vector = torch.zeros_like(bank[site, 0][ids], device=device)
        eligible = torch.arange(len(rows), device=device)
        results.append(
            twoobj.graft_embedding(
                receiver.blocks[0], target.batch, target.sites[site], vector, eligible
            )
        )
    return twoobj.concatenate(results)


def colour_necessity_check(baseline, ablated, *, blocking):
    per_query = []
    for original, changed in zip(baseline, ablated, strict=True):
        accuracy = original["accuracy"]
        drop = accuracy - changed["accuracy"]
        per_query.append(
            {
                "object_index": original["object_index"],
                "baseline_accuracy": accuracy,
                "ablated_accuracy": changed["accuracy"],
                "accuracy_drop": drop,
                "passed": accuracy >= twoobj.CONTROL_THRESHOLD and drop >= MIN_COLOUR_DROP,
            }
        )
    return {
        "baseline_threshold": twoobj.CONTROL_THRESHOLD,
        "minimum_accuracy_drop": MIN_COLOUR_DROP,
        "per_query": per_query,
        "blocking": blocking,
        "passed": all(item["passed"] for item in per_query),
    }


def measure_seed(receiver, config, seed, profiles, tokens, result, seed_result, first_seed):
    queries = twoobj.seed_queries(profiles, seed)
    layers = {site: config.layers for site in ("delimiter", *twoobj.SLOTS)}
    targets, baseline, banks = [], [], []
    for obj, rows in enumerate(queries):
        probe_capture = first_seed and obj == 0
        capture_layers = (
            {**layers, **dict.fromkeys(PROBE_SITES, config.layers)} if probe_capture else layers
        )
        audit = result["tokenization_audit"]["original"] if probe_capture else None
        batches, forward, bank = capture_rows(receiver, rows, config, tokens, capture_layers, audit)
        targets.append(batches)
        baseline.append(forward)
        banks.append(bank)
    seed_result["baseline"], baseline_scores = twoobj.summarize(baseline, queries, profiles)
    if first_seed:
        position_probes(banks[0], profiles, config, receiver.device, result["position_probes"])
        reversed_rows = [reverse_query(row) for row in queries[0]]
        _, _, reversed_bank = capture_rows(
            receiver,
            reversed_rows,
            config,
            tokens,
            {"delimiter": config.layers},
            result["tokenization_audit"]["reversed"],
        )
        binding_probes(
            banks[0], reversed_bank, profiles, config, receiver.device, result["binding"]
        )
        sensitivity_probe(banks[0], profiles, config, receiver.device, result["sensitivity"])
    embedding_ablated = [
        zero_colour_embedding(receiver, batches, bank, site)
        for batches, bank, site in zip(targets, banks, twoobj.SLOTS, strict=True)
    ]
    embedding_summary, _ = twoobj.summarize(embedding_ablated, queries, profiles)
    baseline_queries = seed_result["baseline"]["per_query"]
    check = colour_necessity_check(
        baseline_queries, embedding_summary["per_query"], blocking=True
    )
    seed_result["checks"]["colour_necessity"] = check
    if not check["passed"]:
        raise RuntimeError(
            "Known-good embedding colour ablation did not meet minimum accuracy drop"
        )

    mapping = twoobj.derangements(profiles, seed, 1)[0]
    seed_result["donor_profiles"] = mapping
    block0_single = {}
    for layer, (slot, sites), condition in product(config.layers, GRAFT_SITES.items(), CONDITIONS):
        grafted = [
            graft_condition(receiver, batch, bank, sites, layer, condition, mapping)
            for batch, bank in zip(targets, banks, strict=True)
        ]
        summary, scores = twoobj.summarize(grafted, queries, profiles)
        summary["paired_vs_full_text"] = paired_clusters(
            grafted, baseline, queries, profiles, scores, baseline_scores
        )
        seed_result["cells"].append(
            {"layer": layer, "slot": slot, "sites": sites, "condition": condition, **summary}
        )
        if layer == 0 and condition == "zero":
            if slot in ("first_colour", "second_colour"):
                obj = ("first_colour", "second_colour").index(slot)
                block0_single[obj] = summary["per_query"][obj]
            elif slot == "both_colours":
                seed_result["checks"]["colour_necessity_block0_output_both"] = (
                    colour_necessity_check(
                        baseline_queries, summary["per_query"], blocking=False
                    )
                )
    seed_result["checks"]["colour_necessity_block0_output"] = colour_necessity_check(
        baseline_queries, [block0_single[obj] for obj in range(2)], blocking=False
    )


READING_NOTES = (
    "All blocks are zero-based raw block outputs. Original-order probes use the first seed and "
    "first query role, matching twoobj. End reproduction compares first, second and pair "
    "accuracy separately against the published values for each block, with absolute tolerance "
    "0.0157 (four profiles of 256 allowing for published rounding). Reference profiles, first "
    "seed, batch size and split reproduce the same states in fp32, including the default smoke "
    "subset of blocks. Comparisons in other configurations or unpublished blocks are descriptive. "
    "The pre-colour causal "
    "prefix is identical within each complete factorial group. For blocking chance checks, "
    "the pooled Wilson 95% interval must contain chance and the permutation p must exceed "
    "0.05. The pre-colour known-bad is by construction and checks wiring only. "
    "K2 holds out complete noun/template groups even across orders. Noun targets follow the "
    "original noun roles (the first is nouns[0] of each object pair, which differs by group); "
    "mentioned-first follows the sentence slot. Transfer therefore relies on noun-specific "
    "features learned in training. K2 transfer is uninterpretable if test noun pairs are "
    "unseen in training; noun_pairs_seen_in_training records coverage across all outer folds. "
    "Noun transfer supports "
    "order-invariant linear binding; first-mentioned transfer supports an order-based code. "
    "For the source-order first noun, the noun and mentioned-first probes share training labels "
    "and predictions. On the other order their test labels agree only when the colours agree "
    "(one quarter of profiles), so their two accuracies sum to at most 1.25. A mixed code can "
    "produce intermediate accuracies on both targets, subject to that bound. The probe trained "
    "and tested on reversed states measures within-order decoding; strong within-order accuracy "
    "with weak transfer supports a change of representation across orders. "
    "Each direction uses the same four outer group folds and three source-order inner folds; "
    "the shared row permutation preserves the relationships of labels across paired orders. "
    "Sensitivity uses a seeded random binary table with exact balance conditional on either "
    "colour within a group, and equal label probability for every pair over the random draw. "
    "A joint pair occurs once per group, so joint empirical independence within a group is "
    "unidentifiable. The rank-one signed direction has unit dimension RMS. Amplitudes are "
    "relative to the mean per-dimension standard deviation of real middle-block End states. "
    "Five independent seeded label draws and directions reuse the same states. Detection uses "
    "p <= 0.05 at each amplitude. Each unplanted baseline has a non-blocking chance check "
    "(Wilson interval contains 0.5 and p > 0.05); a non-chance baseline makes that draw's limit "
    "uninterpretable. The median is taken over detected grid amplitudes with chance baselines; "
    "counts distinguish valid draws without detections. No multiplicity correction is applied. "
    "Necessity interventions use original-order full-text prompts for both query roles, "
    "with one colour-changing, within-group bijection per seed and a global mean per site, "
    "block and query role. Zeroing the queried colour embedding before block 0 must lower "
    "each object's accuracy by at least 0.25 from a competent full-text baseline (at least "
    "0.95). The block-0-output zero ablations are descriptive because block-0 attention can "
    "already have propagated colour information into other positions. "
    "Single-key attention blocking is skipped because the "
    "prepared backend exposes only a binary padding mask. "
    "Reading logp is conditional on the four labels. Paired differences are intervention minus "
    "unmodified full text for the same query. Confidence intervals are Student-t intervals "
    "over group means, averaging both query roles and all profiles within the group. Label "
    "deltas are changes in predicted-label proportions. Seeds resample queries and donors "
    "over the same groups; they are reported separately."
)


@torch.no_grad()
def run_controls(config: Config, receiver: twoobj.TwoObjBackend) -> dict[str, Any]:
    config.validate()
    twoobj.require_new_output(config.out)
    if max(config.layers) >= len(receiver.blocks):
        raise ValueError("Requested layer outside receiver block range")
    forwards, rows = planned_forwards(config)
    print(f"Planned forward passes: {forwards} ({rows} individual rows)", flush=True)
    profiles = twoobj.generate_profiles(config.n_profiles)
    result = {
        "schema_version": 1,
        "complete": False,
        "config": asdict(config),
        "receiver_revision": config.receiver_rev,
        "receiver": {"n_layers": len(receiver.blocks), **receiver.metadata()},
        "code_sha256": twoobj.code_sha256(),
        "profiles": [asdict(p) for p in profiles],
        "reversed_profiles": [
            asdict(replace(p, nouns=p.nouns[::-1], colours=p.colours[::-1])) for p in profiles
        ],
        "labels": twoobj.LABELS,
        "layer_convention": "zero-based raw block output",
        "probe_seed": config.seeds[0],
        "planned_forward_passes": forwards,
        "planned_row_forwards": rows,
        "tokenization_audit": {
            order: {"examples": {}, "site_tokens": {}} for order in ("original", "reversed")
        },
        "position_probes": {},
        "binding": {},
        "sensitivity": {},
        "per_seed": [],
        "attention_mask_control": {"status": "skipped", "reason": "No single-key mask API"},
        "reading_notes": READING_NOTES,
    }
    actual = [0, 0]

    def count_forward(_module, _args, kwargs):
        actual[0] += 1
        actual[1] += len(kwargs["input_ids"])

    handle = receiver.model.register_forward_pre_hook(count_forward, with_kwargs=True)
    try:
        result["token_ids"] = twoobj.verify_tokens(receiver)
        for i, seed in enumerate(config.seeds):
            seed_result = {"seed": seed, "checks": {}, "cells": []}
            result["failed_seed"] = seed_result
            before = actual.copy()
            started = perf_counter()
            try:
                measure_seed(
                    receiver, config, seed, profiles, result["token_ids"], result, seed_result,
                    i == 0,
                )
            finally:
                elapsed = perf_counter() - started
                seed_result["wall_seconds"] = elapsed
                seed_result["batched_forwards"] = actual[0] - before[0]
                seed_result["row_forwards"] = actual[1] - before[1]
                seed_result["forwards_per_second"] = (
                    seed_result["batched_forwards"] / elapsed if elapsed > 0 else None
                )
            result["per_seed"].append(seed_result)
            del result["failed_seed"]
            result.update(actual_forward_passes=actual[0], actual_row_forwards=actual[1])
            twoobj.write_partial(config.out, result)
        if tuple(actual) != (forwards, rows):
            raise RuntimeError(
                f"Forward count mismatch: planned {(forwards, rows)}, actual {tuple(actual)}"
            )
    except (Exception, KeyboardInterrupt) as exc:
        result.update(
            error=str(exc) or type(exc).__name__,
            error_type=type(exc).__name__,
            actual_forward_passes=actual[0],
            actual_row_forwards=actual[1],
        )
        twoobj.write_partial(config.out, result)
        raise
    finally:
        handle.remove()
    result["complete"] = True
    return result


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "receiver-rev", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--n-profiles", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--layers", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args(argv))
    if args["smoke"]:
        args.setdefault("seeds", (0,))
        args.setdefault("n_profiles", 256)
        args.setdefault("layers", (0, 12))
    for name in ("seeds", "layers"):
        if name in args:
            args[name] = tuple(args[name])
    config = Config(**args)
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> None:
    config = parse_args(argv)
    twoobj.require_new_output(config.out)
    receiver = twoobj.TwoObjBackend(config.receiver, config.receiver_rev, config.device)
    twoobj.write_final(config.out, run_controls(config, receiver))


if __name__ == "__main__":
    main()
