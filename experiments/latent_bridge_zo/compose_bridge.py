"""Cross-model transmission of two object-colour bindings under pair holdout."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import ridge_bridge as ridge
from . import twoobj
from .episodes import LABELS
from .namepos import PositionBatch
from .stage0 import batches, write_partial

COLOURS = (*twoobj.COLOURS, "black", "white")
PAIRS = tuple((i, (i + f) % 6) for f in range(1, 6) for i in range(6))
FIRST, SECOND, END = "first_colour_token", "second_colour_token", "delimiter_token"
SITES = (FIRST, SECOND, END)
SOURCES = ("two_slot", END, SECOND)
CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second")
SEEN_MIN = 0.80
SELF_MIN = 0.95
SITE_DEFINITIONS = {
    FIRST: "Post-block residual at the first colour token before the profile delimiter.",
    SECOND: "Post-block residual at the second colour token before the profile delimiter.",
    END: "Post-block residual at the single End token on the delimiter line.",
    "first_filler_token": "First unknown token in the receiver carrier before End.",
    "second_filler_token": "Second unknown token in the receiver carrier before End.",
    "receiver_slots": "Targets use the two colour tokens. Replacement indexes the two "
    "corresponding unknown tokens in the filler carrier.",
}
READING_NOTES = [
    "0.25 is the floor imposed by label rotation for a receiver strongly preferring A. "
    "Carrier accuracy and label preferences are measured on each seed.",
    "Compare intact with deranged and no_message (carrier) in accuracy and correct-label "
    "mean log probability conditional on A-D. Resample ordered pairs, keeping both queries "
    "and all contexts together. Seeds share source states and are not replications.",
    "One-slot and two-slot use identical sender blocks, receiver blocks, game rows and "
    "inner-game penalty rule. Two-slot uses independent matching-slot maps with a common "
    "relative alpha. One-slot predicts the concatenated target. Reconstruction is diagnostic.",
    "Swapping sends offset f to 6-f. The donor pair was seen in held-out training except "
    "at f=3. Single-change always leaves the held-out fold. Interpret these as binding "
    "interventions. Only deranged preserves the held-out conjunction regime in every fold.",
    "With a single preferred label, 0.5 is also the nominal carrier floor for presence "
    "and conditional binding. Use the measured per-query carrier and paired differences.",
    "The seen-pairs two-slot S11 to R0 threshold of 0.80 is provisional, not validated "
    "by the PI. Record it per query. The fitted receiver-to-receiver R0 control requires "
    "0.95 per query. Donor-follow uses all rows, including unavailable donor colours.",
]
OUTCOME_GUIDE = {
    "two_slot_high": "Expected positional binding plus lexical colour.",
    "one_slot": "Require intact held-out binding well above 0.5 for EACH query, with "
    "presence and binding gains over both carrier and deranged. Check that swapped "
    "answers follow the donor for EACH query on the six out-of-sample offset-3 pairs. "
    "Read other swapped folds and single-change donors as in-sample interventions.",
    "presence_high_binding_near_half": "Consistent with a bag of colours.",
    "seen_high_held_out_low": "Consistent with a conjunctive, non-factorised code.",
    "both_low": "Bindings are not transmitted by this ridge map at this block with this graft.",
}


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    sender: str
    sender_rev: str
    out: str
    rows_out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    batch_size: int = 88
    device: str = "cuda"
    smoke: bool = False

    @property
    def contexts(self):
        return 4 if self.smoke else 16

    @property
    def sender_layers(self):
        return (11,) if self.smoke else (11, 17, 21)

    @property
    def target_layers(self):
        return (0,) if self.smoke else (0, 2)

    def validate(self):
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if self.batch_size < 1:
            raise ValueError("Expected positive batch size")
        if not all(
            re.fullmatch("[a-fA-F0-9]{40}", r) for r in (self.sender_rev, self.receiver_rev)
        ):
            raise ValueError("Expected pinned 40-hex sender and receiver revisions")


def profiles(n_contexts):
    result = []
    for a, b in PAIRS:
        for ctx in range(n_contexts):
            nouns = twoobj.OBJECT_PAIRS[ctx % 4]
            template = (ctx // 4 + ctx % 4) % 4
            result.append(
                twoobj.Profile(len(result), ctx, nouns, template, (COLOURS[a], COLOURS[b]))
            )
    return result


def queries(items, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for p in items:
        pair = PAIRS.index(tuple(map(COLOURS.index, p.colours)))
        for obj in range(2):
            colour = p.colours[obj]
            absent = [c for c in COLOURS if c not in p.colours]
            others = [p.colours[1 - obj], *rng.choice(absent, 2, replace=False).tolist()]
            rng.shuffle(others)
            others.insert((pair + p.group + 2 * obj + seed) % 4, colour)
            rows.append(twoobj.Query(p, obj, tuple(others), int(rng.integers(2))))
    return rows


def splits(config, seed):
    rng = np.random.default_rng(seed)
    pairs = tuple(range(30))
    contexts = tuple(range(config.contexts))

    offsets = tuple(tuple(range(i, i + 6)) for i in range(0, 30, 6))
    result = {}
    for f, test in enumerate(offsets, start=1):
        train = tuple(i for i in pairs if i not in test)
        result["held_out_pairs", f] = ridge.Split(
            train, test, contexts, contexts, tuple(part for part in offsets if part != test)
        )
    n = 2 if config.smoke else 4
    train_contexts = contexts[:-n]
    result["seen_pairs", 0] = ridge.Split(
        pairs,
        pairs,
        train_contexts,
        contexts[-n:],
        (),
        ridge.name_folds(train_contexts, rng, min(len(train_contexts), ridge.INNER_FOLDS)),
    )
    return result


def axes(config, key, split):
    """Validate the outer product before partitioning its training axis."""
    regime, fold = key
    expected = splits(config, 0)[key]
    if (split.train_names, split.test_names, split.train_templates, split.test_templates) != (
        expected.train_names,
        expected.test_names,
        expected.train_templates,
        expected.test_templates,
    ):
        raise RuntimeError(f"Outer {regime} split escaped declared fold {fold}")
    # ridge.inner_partitions requires disjoint names AND templates; the outer
    # test product is never an argument to inner CV.
    inner = replace(split, test_names=(), test_templates=())
    if regime == "held_out_pairs":
        if (
            inner.inner_validation_templates
            or inner.inner_validation_names != expected.inner_validation_names
        ):
            raise RuntimeError("Inner folds must partition training pairs by offset")
    elif inner.inner_validation_names or not all(inner.inner_validation_templates):
        raise RuntimeError("Inner folds must partition training contexts")
    return list(ridge.inner_partitions(inner))


def donor_maps(config, seed):
    rng = np.random.default_rng(seed)
    maps = {name: [0] * (30 * config.contexts) for name in CONDITIONS}
    for ctx, offset in product(range(config.contexts), range(1, 6)):
        shift = int(rng.integers(1, 6))
        for a in range(6):
            b = (a + offset) % 6
            absent = sorted(set(range(6)) - {a, b})
            donors = (
                (a, b),
                ((a + shift) % 6, (b + shift) % 6),
                (b, a),
                (int(rng.choice(absent)), b),
                (a, int(rng.choice(absent))),
            )
            idx = PAIRS.index((a, b)) * config.contexts + ctx
            for name, pair in zip(CONDITIONS, donors, strict=True):
                maps[name][idx] = PAIRS.index(pair) * config.contexts + ctx
    return maps


def planned_forwards(config):
    b = config.batch_size
    n = config.contexts
    # Sender prefix capture, four receiver text variants (full also captures
    # native states), then one two-position native graft per receiver block.
    controls = ceil(30 * n / b) + (4 + len(config.target_layers)) * ceil(60 * n / b)
    per_fold = {}
    for key, split in splits(config, 0).items():
        inner = sum(ceil(2 * len(v) * len(c) / b) for _, _, v, c in axes(config, key, split))
        outer = ceil(2 * len(split.test_names) * len(split.test_templates) / b)
        per_fold[key] = len(ridge.GAME_ALPHAS) * inner + len(CONDITIONS) * outer
    cells = len(SOURCES) * len(config.sender_layers) * len(config.target_layers)
    per_cell = sum(per_fold.values())
    self_control = ceil(2 * 30 * len(splits(config, 0)["seen_pairs", 0].test_templates) / b)
    per_seed = controls + self_control + cells * per_cell
    return dict(
        preflight=controls,
        receiver_to_receiver=self_control,
        per_cell=per_cell,
        seen_fold=per_fold["seen_pairs", 0],
        held_out_fold=per_fold["held_out_pairs", 1],
        cells=cells,
        per_seed=per_seed,
        total=len(config.seeds) * per_seed,
    )


def token_ids(backend):
    ids = twoobj.verify_tokens(backend)
    for word in COLOURS[4:]:
        key = " " + word
        encoded = backend.tokenizer.encode(key, add_special_tokens=False)
        if len(encoded) != 1 or encoded[0] in ids.values():
            raise ValueError(f"Expected distinct single token for {key!r}, got {encoded}")
        ids[key] = encoded[0]
    return ids


def prepared(backend, rows, visible, tokens, *, prefix=False):
    prompts = [row.prompt(visible) for row in rows]
    if prefix:
        contents = [p.content[: p.start + len(twoobj.DELIMITER)] for p in prompts]
        rendered = [backend.render(content) for content in contents]
        encoded = backend.tokenizer(
            rendered,
            padding=True,
            add_special_tokens=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        ends = []
        for sequence in ids.tolist():
            if sequence.count(tokens[twoobj.DELIMITER]) != 1:
                raise RuntimeError("Expected unique End in rendered sender prefix")
            ends.append(sequence.index(tokens[twoobj.DELIMITER]))
        run = backend.prepare(contents)
        pos = torch.tensor(ends, device=backend.device)
        batch = PositionBatch(run.run, run.hidden_states, pos, [], ids, mask)
    else:
        batch = backend.prepare_positioned(prompts)
        if any(length != 1 for length in batch.span_lengths):
            raise RuntimeError("Expected single-token delimiter")
    colour_ids = {tokens[" " + word] for word in (*COLOURS, twoobj.FILLER)}
    slots = []
    for row, ids, end in zip(rows, batch.input_ids.tolist(), batch.positions.tolist(), strict=True):
        expected = [
            tokens[" " + (c if show else twoobj.FILLER)]
            for c, show in zip(row.profile.colours, visible, strict=True)
        ]
        positions = [j for j, t in enumerate(ids[:end]) if t in colour_ids]
        if (
            ids[end] != tokens[twoobj.DELIMITER]
            or [ids[j] for j in positions] != expected
            or any(ids[:end].count(tokens[" " + noun]) != 1 for noun in row.profile.nouns)
        ):
            raise RuntimeError("Unexpected object, colour or delimiter tokens in profile")
        slots.append(positions)
    first, second = torch.tensor(slots, device=backend.device).T
    # twoobj.verify_variant expects its internal site keys.
    return twoobj.PreparedProfile(
        batch, dict(first=first, second=second, delimiter=batch.positions)
    )


def audit(backend, batch, index, *, filler=False):
    sites = {}
    names = ("first_filler_token", "second_filler_token", END) if filler else SITES
    for name, key in zip(names, ("first", "second", "delimiter"), strict=True):
        pos = int(batch.sites[key][index])
        token = int(batch.batch.input_ids[index, pos])
        sites[name] = dict(
            position=pos,
            token_id=token,
            decoded_token=backend.tokenizer.decode([token], clean_up_tokenization_spaces=False),
        )
    return sites


def graft(receiver, carrier, layer, vector):
    first, second = vector.chunk(2, dim=-1)
    return twoobj.graft_profile(
        receiver, carrier, layer, dict(first=first, second=second), "replace"
    ).label_logits


def metrics(logits, rows, baseline=None):
    """Four-label game metrics plus the binding-specific conditional rates."""
    shared = ridge.summarize(logits, logits if baseline is None else baseline, rows)
    pred = logits.argmax(-1)
    other = torch.tensor([r.candidates.index(r.profile.colours[1 - r.object_index]) for r in rows])
    labels = torch.tensor([r.correct_label for r in rows])
    correct = (pred == labels).double()
    present = correct.bool() | (pred == other)
    counts = dict(zip(LABELS, shared["predicted_labels"], strict=True))
    result = dict(
        total=len(rows),
        accuracy=shared["accuracy"],
        mean_logp_correct=shared["logp_correct"],
        predicted_labels=counts,
        predicted_label_distribution={label: n / len(rows) for label, n in counts.items()},
        accuracy_by_correct_label={
            label: float(correct[labels == i].mean()) if (labels == i).any() else None
            for i, label in enumerate(LABELS)
        },
        presence=float(present.double().mean()),
        binding=float(correct.sum() / present.sum()) if present.any() else None,
        other_present_rate=float((pred == other).double().mean()),
    )
    if baseline is not None:
        for key in ("delta_accuracy_vs_no_message", "delta_logp_vs_no_message"):
            result[key] = shared[key]
    return result


def summary(logits, rows, baseline):
    result = metrics(logits, rows, baseline)
    result["per_query"] = []
    for obj in range(2):
        indices = [i for i, row in enumerate(rows) if row.object_index == obj]
        query_report = metrics(logits[indices], [rows[i] for i in indices], baseline[indices])
        query_report["object_index"] = obj
        result["per_query"].append(query_report)
    return result


def paired(intact, control, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.profile.colours].append(i)
    _, hit, lp = ridge.row_metrics(intact, rows)
    _, base_hit, base_lp = ridge.row_metrics(control, rows)
    delta = torch.stack((hit - base_hit, lp - base_lp), dim=1)
    means = np.array([delta[idx].mean(0).tolist() for idx in groups.values()])
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    bounds = np.quantile(means[draws].mean(1), [0.025, 0.975], axis=0)
    return dict(
        unit="ordered_colour_pair",
        n_clusters=len(groups),
        per_pair=[
            dict(pair=p, accuracy=a, mean_logp_correct=logp_delta)
            for p, (a, logp_delta) in zip(groups, means.tolist(), strict=True)
        ],
        **{
            name: dict(mean=float(means[:, j].mean()), bootstrap_ci95=bounds[:, j].tolist())
            for j, name in enumerate(("accuracy", "mean_logp_correct"))
        },
    )


def paired_summary(intact, control, rows):
    result = paired(intact, control, rows)
    result["per_query"] = []
    for obj in range(2):
        indices = [i for i, row in enumerate(rows) if row.object_index == obj]
        subset = [rows[i] for i in indices]
        left, right = intact[indices], control[indices]
        report = paired(left, right, subset)
        # Recompute each conditional rate after resampling whole pairs. A
        # cluster with zero present predictions still contributes its rows.
        counts = defaultdict(lambda: np.zeros((2, 3), dtype=int))
        predictions = zip(left.argmax(-1).tolist(), right.argmax(-1).tolist(), strict=True)
        for row, choices in zip(subset, predictions, strict=True):
            for side, choice in enumerate(choices):
                present = row.candidates[choice] in row.profile.colours
                counts[row.profile.colours][side] += (choice == row.correct_label, present, 1)
        clusters = np.stack(list(counts.values()))
        draws = np.random.default_rng(0).integers(len(clusters), size=(2000, len(clusters)))
        totals = np.concatenate((clusters.sum(0)[None], clusters[draws].sum(1)))
        for key, numerator, denominator in (("binding", 0, 1), ("presence", 1, 2)):
            valid = (totals[:, :, denominator] > 0).all(axis=1)
            ratios = totals[valid, :, numerator] / totals[valid, :, denominator]
            differences = ratios[:, 0] - ratios[:, 1]
            point = float(differences[0]) if valid[0] else None
            samples = differences[int(valid[0]) :]
            report[key] = dict(
                mean=point,
                bootstrap_ci95=(
                    np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else None
                ),
                defined_bootstrap_draws=len(samples),
            )
        report["object_index"] = obj
        result["per_query"].append(report)
    return result


def donor_follow(report, logits, rows, mapping, items, *, swapped=False):
    choices = logits.argmax(-1).tolist()
    hits = [
        row.candidates[pred] == items[mapping[row.profile.id]].colours[row.object_index]
        for row, pred in zip(rows, choices, strict=True)
    ]
    for obj, summary_row in [(None, report), *enumerate(report["per_query"])]:
        selected = [
            hit
            for row, hit in zip(rows, hits, strict=True)
            if obj is None or row.object_index == obj
        ]
        rate = sum(selected) / len(selected)
        summary_row["donor_follow_rate"] = rate
        if swapped:
            summary_row["swapped_follow_rate"] = rate


def write_rows(output, metadata, condition, logits, rows, donor_ids=None, items=None):
    predicted, hits, lp = ridge.row_metrics(logits, rows)
    for i, (row, pred, hit, prob) in enumerate(
        zip(rows, predicted.tolist(), hits.tolist(), lp.tolist(), strict=True)
    ):
        p = row.profile
        record = dict(
            **metadata,
            condition=condition,
            profile_id=p.id,
            context=p.group,
            nouns=p.nouns,
            template=p.template,
            ordered_pair=p.colours,
            object_index=row.object_index,
            question_template=row.question_template,
            candidates=row.candidates,
            correct_label=LABELS[row.correct_label],
            predicted_label=LABELS[pred],
            correct=bool(hit),
            logp_correct=prob,
            label_logits=dict(zip(LABELS, logits[i].tolist(), strict=True)),
        )
        if donor_ids is not None:
            donor = items[donor_ids[i]]
            a, b = map(COLOURS.index, donor.colours)
            record.update(
                donor_profile_id=donor.id, donor_pair=donor.colours, donor_offset=(b - a) % 6
            )
        output.write(json.dumps(record, allow_nan=False) + "\n")


def block_preflight(checks):
    for name, report in checks.items():
        for q in report["per_query"]:
            if name == "no_message":
                q["label_A_share_at_least_0_75"] = q["predicted_labels"]["A"] / q["total"] >= 0.75
                if not 0.20 <= q["accuracy"] <= 0.30:
                    raise RuntimeError("Blocking carrier known-bad failed")
            elif name.startswith("native") or name == "full_text":
                if q["accuracy"] < twoobj.CONTROL_THRESHOLD:
                    raise RuntimeError(f"Blocking {name} known-good failed")


def preflight(config, receiver, sender, rows, tokens, output, report):
    x, y, scores = defaultdict(list), defaultdict(list), defaultdict(list)
    audit_rows = [{"profile_id": r.profile.id, "object_index": r.object_index} for r in rows[:6:2]]
    for start in range(0, len(rows) // 2, config.batch_size):
        group = rows[2 * start : 2 * (start + config.batch_size) : 2]
        source = prepared(sender, group, (True, True), tokens[0], prefix=True)
        for i, row in enumerate(rows[:6:2]):
            offset = row.profile.id - start
            if 0 <= offset < len(group):
                audit_rows[i]["sender"] = audit(sender, source, offset)
        _, captured = twoobj.capture_profile(
            sender, source, dict.fromkeys(source.sites, config.sender_layers)
        )
        for (site, layer), value in captured.items():
            x[site, layer].append(value)
    names = ("full_text", "no_message", "text_first_only", "text_second_only")
    for start in range(0, len(rows), config.batch_size):
        group = rows[start : start + config.batch_size]
        source = prepared(receiver, group, (True, True), tokens[1])
        result, states = twoobj.capture_profile(
            receiver, source, dict.fromkeys(twoobj.SLOTS, config.target_layers)
        )
        scores["full_text"].append(result.label_logits.cpu())
        for layer in config.target_layers:
            y[layer].append(torch.cat([states[s, layer] for s in twoobj.SLOTS], dim=1))
        for name, visible in zip(names[1:], twoobj.TEXT_SLOTS[1:], strict=True):
            variant = prepared(receiver, group, visible, tokens[1])
            twoobj.verify_variant(source, variant, visible)
            scores[name].append(variant.batch.run().label_logits.cpu())
            if name == "no_message":
                for j, entry in enumerate(audit_rows):
                    i = 2 * j - start
                    if not 0 <= i < len(group):
                        continue
                    entry.update(
                        receiver_target=audit(receiver, source, i),
                        receiver_carrier=audit(receiver, variant, i, filler=True),
                    )
                for layer in config.target_layers:
                    scores[f"native_R{layer}"].append(
                        graft(receiver, variant, layer, y[layer][-1]).cpu()
                    )
    targets = {}
    for layer, chunks in y.items():
        both = torch.cat(chunks)
        if not torch.allclose(both[::2], both[1::2], atol=1e-4, rtol=1e-5):
            raise RuntimeError("Receiver target states differ across queries")
        targets[layer] = both[::2].contiguous()
    scores = {name: torch.cat(parts) for name, parts in scores.items()}
    report.update(
        site_audit=audit_rows,
        controls={k: summary(v, rows, scores["no_message"]) for k, v in scores.items()},
    )
    for name, logits in scores.items():
        write_rows(output, dict(seed=report["seed"]), name, logits, rows)
    block_preflight(report["controls"])
    return {k: torch.cat(v) for k, v in x.items()}, targets, scores["no_message"]


@dataclass
class Game:
    ids: torch.Tensor
    rows: list
    carriers: list


def game(config, receiver, rows, names, contexts, tokens):
    ids = ridge.pair_indices(names, contexts, config.contexts, receiver.device)
    selected = [rows[2 * i + obj] for i in ids.tolist() for obj in range(2)]
    carriers = [
        prepared(receiver, group, (False, False), tokens)
        for group in batches(selected, config.batch_size)
    ]
    return Game(ids, selected, carriers)


def score(receiver, game, layer, vectors):
    # Both queries receive the same pair of predicted states.
    repeated = vectors.repeat_interleave(2, dim=0)
    parts = []
    offset = 0
    for carrier in game.carriers:
        end = offset + len(carrier.batch.positions)
        parts.append(graft(receiver, carrier, layer, repeated[offset:end]).cpu())
        offset = end
    if offset != len(repeated):
        raise RuntimeError("Prediction and carrier counts differ")
    return torch.cat(parts)


def components(source, layer, bank, y):
    if source == "two_slot":
        return list(zip((bank[s, layer] for s in twoobj.SLOTS), y.chunk(2, dim=1), strict=True))
    key = {END: "delimiter", SECOND: "second"}[source]
    return [(bank[key, layer], y)]


def ridge_path(x, y, train, valid):
    """Dual ridge path in prediction space, avoiding one dense map per alpha."""
    a, b = x[train].double(), y[train].double()
    scale = ridge.lambda_scale(a)
    xm, ym = a.mean(0), b.mean(0)
    a = a - xm
    eigen, basis = torch.linalg.eigh(a @ a.T)
    left = ((x[valid].double() - xm) @ a.T) @ basis
    right = basis.T @ (b - ym)
    return [
        ((left / (eigen.clamp_min(0) + alpha * scale)) @ right + ym).to(y.dtype)
        for alpha in ridge.GAME_ALPHAS
    ]


def select_game_lambda(receiver, parts, layer, inner_games):
    """T3 adapter of ridge.select_game_lambda with a two-position inner game."""
    logp = np.zeros(len(ridge.GAME_ALPHAS))
    error = np.zeros_like(logp)
    count = 0
    for train, validation in inner_games:
        paths = [ridge_path(x, y, train, validation.ids) for x, y in parts]
        truth = torch.cat([y[validation.ids] for _, y in parts], dim=1).double()
        centre = torch.cat([y[train].double().mean(0) for _, y in parts])
        denominator = float((truth - centre).square().sum())
        if denominator <= 0:
            raise RuntimeError("Undefined centred validation target error")
        for i, pieces in enumerate(zip(*paths, strict=True)):
            vector = torch.cat(pieces, dim=1)
            logits = score(receiver, validation, layer, vector)
            logp[i] += float(ridge.row_metrics(logits, validation.rows)[2].sum())
            error[i] += float((truth - vector).square().sum()) / denominator
        count += len(validation.rows)

    def selection(values, maximize):
        i = int(values.argmax() if maximize else values.argmin())
        return dict(
            alpha=ridge.GAME_ALPHAS[i],
            grid_edge=i in (0, len(values) - 1),
            **ridge.criterion_report(ridge.GAME_ALPHAS, values.tolist(), maximize=maximize),
        )

    return dict(
        game=selection(logp / count, True),
        reconstruction=selection(np.sqrt(error / len(inner_games)), False),
    )


def fit_predict(parts, train, alpha):
    predictions, penalties = [], []
    for x, y in parts:
        penalty = alpha * ridge.lambda_scale(x[train])
        model = ridge.ridge_fit(x[train], y[train], penalty)
        predictions.append(model.predict(x).to(y.dtype))
        penalties.append(penalty)
    return torch.cat(predictions, dim=1), penalties


def prepare_games(config, receiver, rows, seed, tokens, regimes=("held_out_pairs", "seen_pairs")):
    games = {}
    for key, split in splits(config, seed).items():
        if key[0] not in regimes:
            continue
        partitions = axes(config, key, split)
        inner = []
        for train, tc, valid, vc in partitions:
            inner.append(
                (
                    ridge.pair_indices(train, tc, config.contexts, receiver.device),
                    game(config, receiver, rows, valid, vc, tokens),
                )
            )
        train = ridge.pair_indices(
            split.train_names, split.train_templates, config.contexts, receiver.device
        )
        games[key] = (
            train,
            inner,
            game(config, receiver, rows, split.test_names, split.test_templates, tokens),
        )
    return games


def measure_cell(
    receiver,
    items,
    bank,
    targets,
    baseline,
    games,
    donors,
    source,
    sl,
    rl,
    report,
    output,
):
    parts = components(source, sl, bank, targets[rl])
    results = {}
    metadata = dict(seed=report["seed"], source=source, sender_block=sl, receiver_block=rl)
    for regime in sorted({key[0] for key in games}, reverse=True):
        pool = defaultdict(list)
        all_rows, selections = [], []
        swap_strata = defaultdict(list)
        for (name, f), (train, inner, outer) in games.items():
            if name != regime:
                continue
            selection = select_game_lambda(receiver, parts, rl, inner)
            vectors, penalties = fit_predict(parts, train, selection["game"]["alpha"])
            selections.append(dict(fold=f, penalties=penalties, **selection))
            ids = outer.ids.tolist()
            for condition, mapping in donors.items():
                donor_ids = [mapping[i] for i in ids]
                logits = score(receiver, outer, rl, vectors[donor_ids])
                pool[condition].append(logits)
                write_rows(
                    output,
                    dict(**metadata, regime=regime, fold=f),
                    condition,
                    logits,
                    outer.rows,
                    [i for i in donor_ids for _ in range(2)],
                    items,
                )
            pool["no_message"].append(baseline[[2 * i + o for i in ids for o in range(2)]])
            if regime == "held_out_pairs":
                status = "out_of_sample" if f == 3 else "in_sample"
                swap_strata[status].extend(range(len(all_rows), len(all_rows) + len(outer.rows)))
            all_rows.extend(outer.rows)
        pool = {k: torch.cat(v) for k, v in pool.items()}
        conditions = {k: summary(v, all_rows, pool["no_message"]) for k, v in pool.items()}
        for condition in CONDITIONS[1:]:
            donor_follow(
                conditions[condition],
                pool[condition],
                all_rows,
                donors[condition],
                items,
                swapped=condition == "swapped",
            )
            if condition.startswith("single_change") and regime == "held_out_pairs":
                conditions[condition]["donor_fit_status"] = "in_sample"
        if regime == "held_out_pairs":
            strata = {}
            for status, idx in swap_strata.items():
                rows = [all_rows[i] for i in idx]
                report_swaps = summary(pool["swapped"][idx], rows, pool["no_message"][idx])
                donor_follow(
                    report_swaps, pool["swapped"][idx], rows, donors["swapped"], items, swapped=True
                )
                report_swaps["n_pairs"] = len({r.profile.colours for r in rows})
                strata[status] = report_swaps
            conditions["swapped"]["by_donor_fit_status"] = strata
        results[regime] = dict(
            conditions=conditions,
            selections=selections,
            paired={
                "intact_minus_" + k: paired_summary(pool["intact"], pool[k], all_rows)
                for k in ("deranged", "no_message")
            },
        )
    return dict(**metadata, regimes=results)


def output_paths(config):
    return [
        Path(config.out),
        Path(config.rows_out),
        *(Path(f"{config.out}.seed-{s}.partial") for s in config.seeds),
    ]


def require_new_outputs(config):
    paths = output_paths(config)
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Result, row and per-seed partial paths must be distinct")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def receiver_control(receiver, targets, train, outer, baseline, output, seed):
    slots = targets.chunk(2, dim=1)
    vectors, _ = fit_predict([(slot, slot) for slot in slots], train, min(ridge.GAME_ALPHAS))
    logits = score(receiver, outer, 0, vectors[outer.ids])
    write_rows(
        output,
        dict(seed=seed, receiver_block=0, regime="seen_pairs"),
        "receiver_to_receiver",
        logits,
        outer.rows,
    )
    idx = [2 * row.profile.id + row.object_index for row in outer.rows]
    report = summary(logits, outer.rows, baseline[idx])
    report["alpha"] = min(ridge.GAME_ALPHAS)
    return report


def checkpoint(config, report):
    write_partial(f"{config.out}.seed-{report['seed']}", report)


@torch.no_grad()
def run_compose_bridge(config, receiver, sender):
    config.validate()
    require_new_outputs(config)
    plan = planned_forwards(config)
    result = dict(
        complete=False,
        config=asdict(config),
        planned_forwards=plan,
        site_definitions=SITE_DEFINITIONS,
        reading_notes=READING_NOTES,
        outcome_guide=OUTCOME_GUIDE,
        code_sha256=twoobj.code_sha256(),
        colours=COLOURS,
        ordered_pair_index=[[COLOURS[a], COLOURS[b]] for a, b in PAIRS],
        sender_blocks=config.sender_layers,
        receiver_blocks=config.target_layers,
        control_thresholds=dict(
            native_and_text_min=twoobj.CONTROL_THRESHOLD,
            carrier_accuracy_center=0.25,
            carrier_accuracy_tolerance=0.05,
            recorded_carrier_label_A_min=0.75,
            recorded_seen_pairs_min=SEEN_MIN,
            receiver_to_receiver_min=SELF_MIN,
        ),
        per_seed=[],
    )
    items = profiles(config.contexts)
    tokens = token_ids(sender), token_ids(receiver)
    count = 0

    def counted(*_args):
        nonlocal count
        count += 1

    def verify(actual, expected):
        if actual != expected:
            raise RuntimeError(f"Batched forward count {actual}, expected {expected}")

    with ExitStack() as stack:
        with Path(config.out).open("x", encoding="utf-8") as out:
            out.write(json.dumps(result) + "\n")
        output = stack.enter_context(gzip.open(config.rows_out, "xt", encoding="utf-8"))
        for path in output_paths(config)[2:]:
            path.touch(exist_ok=False)
        for backend in (sender, receiver):
            stack.callback(backend.model.register_forward_pre_hook(counted).remove)
        states = {}
        # Complete every seed's text and native preflight before fitting.
        for seed in config.seeds:
            rows = queries(items, seed)
            report = dict(
                seed=seed,
                complete=False,
                cells=[],
                splits=[
                    dict(regime=k, fold=f, **asdict(s))
                    for (k, f), s in splits(config, seed).items()
                ],
            )
            result["per_seed"].append(report)
            start = count
            try:
                states[seed] = preflight(config, receiver, sender, rows, tokens, output, report)
                verify(count - start, plan["preflight"])
            except Exception as exc:
                report["abort_reason"] = str(exc)
                raise
            finally:
                report["batched_forwards"] = count - start
                checkpoint(config, report)
        # Gate all seeds on the receiver fit, then record cross-model transfer for
        # all seeds before spending forwards on the held-out matrix.
        for phase in ("receiver", "seen", "matrix"):
            for report in result["per_seed"]:
                seed = report["seed"]
                bank, targets, baseline = states[seed]
                start, previous = count, report["batched_forwards"]
                try:
                    regimes = (
                        ("seen_pairs",) if phase != "matrix" else ("seen_pairs", "held_out_pairs")
                    )
                    games = prepare_games(
                        config, receiver, queries(items, seed), seed, tokens[1], regimes
                    )
                    if phase == "receiver":
                        train, _, outer = games["seen_pairs", 0]
                        control = receiver_control(
                            receiver, targets[0], train, outer, baseline, output, seed
                        )
                        report["controls"]["receiver_to_receiver"] = control
                        verify(count - start, plan["receiver_to_receiver"])
                        if any(q["accuracy"] < SELF_MIN for q in control["per_query"]):
                            raise RuntimeError("Blocking receiver_to_receiver known-good failed")
                        continue
                    donors = donor_maps(config, seed)
                    cells = product(SOURCES, config.sender_layers, config.target_layers)
                    for source, sl, rl in cells:
                        first = (source, sl, rl) == ("two_slot", 11, 0)
                        if phase == "seen" and not first:
                            continue
                        selected = games
                        if first and phase == "matrix":
                            selected = {k: v for k, v in games.items() if k[0] == "held_out_pairs"}
                        cell = measure_cell(
                            receiver,
                            items,
                            bank,
                            targets,
                            baseline,
                            selected,
                            donors,
                            source,
                            sl,
                            rl,
                            report,
                            output,
                        )
                        if first and phase == "matrix":
                            report["cells"][0]["regimes"].update(cell["regimes"])
                        else:
                            report["cells"].append(cell)
                        if phase == "seen":
                            intact = cell["regimes"]["seen_pairs"]["conditions"]["intact"]
                            report["seen_pairs_two_slot_at_least_0_80"] = [
                                q["accuracy"] >= SEEN_MIN for q in intact["per_query"]
                            ]
                            verify(count - start, plan["seen_fold"])
                        output.flush()
                        report["batched_forwards"] = previous + count - start
                        checkpoint(config, report)
                    if phase == "matrix":
                        verify(previous + count - start, plan["per_seed"])
                        report["complete"] = True
                        del states[seed]
                except Exception as exc:
                    report["abort_reason"] = str(exc)
                    raise
                finally:
                    report["batched_forwards"] = previous + count - start
                    checkpoint(config, report)
        verify(count, plan["total"])
        output.close()
        result.update(complete=True, batched_forwards=count)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=Path(config.out).parent, delete=False
        ) as pending:
            path = Path(pending.name)
            stack.callback(path.unlink, missing_ok=True)
            json.dump(result, pending, allow_nan=False, indent=2)
            pending.write("\n")
        path.replace(config.out)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sender", "sender-rev", "receiver", "receiver-rev", "out", "rows-out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--batch-size", type=int, default=88)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args(argv))
    args["seeds"] = tuple(args["seeds"] or ((0,) if args["smoke"] else range(5)))
    config = Config(**args)
    config.validate()
    return config


def main(argv=None):
    config = parse_args(argv)
    require_new_outputs(config)
    receiver = twoobj.TwoObjBackend(config.receiver, config.receiver_rev, config.device)
    sender = twoobj.TwoObjBackend(config.sender, config.sender_rev, config.device)
    run_compose_bridge(config, receiver, sender)


if __name__ == "__main__":
    main()
