"""Cross-model ridge transmission of described concepts and exemplar categories."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import concept_data as data
from . import episodes
from . import ridge_bridge as ridge
from . import vocab_bridge as vocab
from .hf_backend import HFBackend

PRESCREEN_FRAMES = (0, 1, 2, 3)
LEXICAL_REGIMES = ("lexical_clean", "lexical_matched")
KEYWORD_REGIMES = ("held_out_concepts", "lexical_clean")

WORDS = ("last", "penultimate", "antepenultimate", "bag", "target")
COVERING = (
    ((5, 8, 9, 10), (2, 3, 4, 6), (0, 1, 7, 11)),
    ((0, 2, 6, 8), (1, 4, 10, 11), (3, 5, 7, 9)),
    ((1, 6, 9, 10), (0, 3, 4, 8), (2, 5, 7, 11)),
    ((0, 2, 9, 10), (1, 3, 8, 11), (4, 5, 6, 7)),
    ((0, 1, 2, 5), (4, 6, 9, 11), (3, 7, 8, 10)),
)

GUIDE = {
    "described": [
        "Compare held-out intact with deranged, no_message and the unselected keyword_last "
        "reference. Gains persisting at zero training overlap and across paraphrases support "
        "linear transmission of the absent word from a token state at the end of the description. "
        "The sender may already have named it internally.",
        "Gains confined to high overlap or matched by keyword_last are consistent with "
        "transmission of salient words. keyword_text is optimistic by construction.",
        "A null with adequate ceilings and a passing seen control limits linear transmission "
        "at the tested sites, blocks and targets. Low sender_text makes a null uninformative.",
    ],
    "category": [
        "Compare intact with literal_exemplar to measure the gain over reading the exemplar. "
        "A same_category_donor near intact indicates that substituting another exemplar of "
        "the category preserves performance.",
        "Category map > identity_bridge is expected without any category-specific information. "
        "Category targets recur in training even when the identity target is held out.",
    ],
}
NOTES = (
    "0.25 is the floor imposed by label rotation and the receiver's strong preference for A. "
    "Compare intact with deranged and no_message in accuracy and correct-label mean log "
    "probability conditional on A-D. Seeds reuse the same source states and are not "
    "independent replications. Intervals resample whole items within seed. Category is a "
    "secondary clustering for T2. Paired bootstrap means weight clusters equally. "
    "Overlap counts distinct source content stems matched in training using the validator's "
    "stem and five-letter prefix rules after the fixed stop list. Colon frames "
    "quote the slot verbatim. Articles belong to descriptions. Keyword maxima select one "
    "eligible word per item and variant by mean accuracy, breaking ties by mean logp then "
    "description order. The last content word is also scored even if split into subwords. "
    "keyword_text is optimistic by construction because the reported rows select the word. "
    "description_text is a selected ceiling: the receiver screens items on that very score "
    "using the first four framings, which overlap the test framings. "
    "No multiple-comparison correction is applied over cells. See the per-seed "
    "zero_overlap_fraction for the observed size of the held-out stratum. "
    "Within a seed the held-out and seen splits alternate variants over both framing axes. "
    "The grid and folds are declared before any bridge score. Reconstruction CV is diagnostic. "
    "The known-bad literal supplies the next, incorrect candidate cyclically. Above 0.05 "
    "recipient accuracy blocks fitting. Text and native block 0 require at least 0.95. "
    "Sender text below 0.90 warns. The T1 seen S11/embed 0.90 control is recorded per seed. "
    "T1 smoke screens the first two types and needs 16 survivors each. The default needs 96 total "
    "and 16 per declared type. T2 uses up to 12 x 12 (minimum 10 x 10). Smoke uses 4 x 8. "
    "Each map selects its own alpha by inner game logp. T2 repeats the inner game for each "
    "alpha using the identity-map predictions and the same category-choice criterion. "
    "Lens ranks use the best complete single-token target spelling (case variants with or "
    "without a leading space). Ties receive best rank."
)
HELD_OUT_CATEGORY_GUIDE = (
    "Compare intact with span_oracle, mean_only, no_message, identity_bridge and literal_exemplar. "
    "span_oracle near no_message: the map class cannot express an unseen category and a null says "
    "nothing about the sender. span_oracle high, intact low: the failure lies in the sender state "
    "or the linear read-out. Deranged donors are always among the candidates and are expected "
    "below 0.25 under transmission."
    " Read span_oracle together with span_rank: when the rank is a large share of the target "
    "width, a high span_oracle does not show that a ridge map can express the unseen category; "
    "the embed target has rank at most the number of training categories minus one."
)


@dataclass(frozen=True)
class Config:
    task: str
    receiver: str
    sender: str
    receiver_rev: str
    sender_rev: str
    out: str
    rows_out: str
    seeds: tuple = (0, 1, 2, 3, 4)
    batch_size: int = 64
    device: str = "cuda"
    smoke: bool = False
    sender_layers: tuple = (11, 17, 21)
    target_layers: tuple = (0, "embed")
    prescreen: float = 0.75
    game_alphas: tuple[float, ...] = ridge.GAME_ALPHAS
    category_holdout: bool = False
    lexical_folds: int = 0
    keyword_baseline: bool = False
    lexical_seed_count: int | None = None

    keyword_alphas: tuple | None = None
    keyword_words: tuple = ("last",)
    lexical_paraphrase: bool = False
    regimes: tuple | None = None
    sites: tuple | None = None
    category_folds: str = "random"
    lexicon_size: int = 0

    def validate(self):
        if self.keyword_alphas is not None:
            ridge.validate_game_alphas(self.keyword_alphas)
        if (
            "last" not in self.keyword_words
            or set(self.keyword_words) - set(WORDS)
            or len(set(self.keyword_words)) != len(self.keyword_words)
            or (self.keyword_words != ("last",) and not self.keyword_baseline)
        ):
            raise ValueError("Invalid keyword words or missing keyword baseline")
        if self.keyword_alphas is not None and not self.keyword_baseline:
            raise ValueError("Keyword alphas require the keyword baseline")
        if self.lexical_paraphrase and not self.lexical_folds:
            raise ValueError("Lexical paraphrase requires lexical folds")
        if (
            self.category_folds not in ("random", "covering")
            or self.lexicon_size < 0
            or (
                (self.category_folds == "covering" or self.lexicon_size)
                and not self.category_holdout
            )
        ):
            raise ValueError("Invalid category fold or lexicon configuration")
        if self.regimes is not None:
            if self.task == "described" and "seen_descriptions" not in self.regimes:
                raise ValueError("Missing seen_descriptions")
            if "lexical_matched" in self.regimes and "lexical_clean" not in self.regimes:
                raise ValueError("lexical_matched requires lexical_clean")
        ridge.validate_game_alphas(self.game_alphas)
        if self.task not in GUIDE or not 0 <= self.prescreen <= 1 or self.batch_size < 4:
            raise ValueError("Invalid task, batch size or threshold")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if self.lexical_folds < 0:
            raise ValueError("Expected nonnegative lexical folds")
        if self.lexical_seed_count is not None and self.lexical_seed_count <= 0:
            raise ValueError("Expected positive lexical seed count")
        if self.category_holdout and self.task != "category":
            raise ValueError("Category holdout requires the category task")
        if (
            self.lexical_folds or self.keyword_baseline or self.lexical_seed_count is not None
        ) and self.task != "described":
            raise ValueError("Lexical options require the described task")
        for layers, allowed in (
            (self.sender_layers, (11, 17, 21)),
            (self.target_layers, (0, "embed")),
        ):
            if not layers or len(set(layers)) != len(layers) or set(layers) - set(allowed):
                raise ValueError(f"Invalid layers {layers}")
        if not all(
            re.fullmatch(r"[a-fA-F0-9]{40}", r) for r in (self.receiver_rev, self.sender_rev)
        ):
            raise ValueError("Expected 40-hex revisions")
        paths = output_paths(self)
        if len(set(p.resolve() for p in paths)) != len(paths):
            raise ValueError("Output paths must differ")


def output_paths(c):
    return [
        Path(p)
        for p in (
            c.out,
            c.rows_out,
            c.out + ".partial",
            *(f"{c.out}.seed-{s}.partial" for s in c.seeds),
        )
    ]


def require_new(c):
    for p in output_paths(c):
        if p.exists() or p.is_symlink():
            raise FileExistsError(p)


@dataclass(frozen=True)
class Item:
    key: str
    kind: str
    target: str
    sources: tuple


@dataclass(frozen=True)
class Dataset:
    task: str
    items: tuple
    frames: tuple

    @property
    def described(self):
        return self.task == "described"

    @property
    def cluster(self):
        return "concept" if self.described else "exemplar"

    @property
    def sites(self):
        if self.described:
            return {
                "description_last_token": "Block output at the last description-span token.",
                "final_token": "Block output at the last rendered generation-prompt token.",
            }
        return {"exemplar_token": "Post-block hidden at the single leading-space exemplar token."}

    @property
    def variants(self):
        return 2 if self.described else 1

    @property
    def width(self):
        return len(self.frames) * self.variants

    def source(self, n, t):
        return self.items[n].sources[t % self.variants]

    def distractors(self, n, pool):
        own = self.items[n]
        return sorted(
            {
                self.items[i].target
                for i in pool
                if self.items[i].target != own.target
                and (not self.described or self.items[i].kind == own.kind)
            }
        )

    def donor_maps(self, pool, rng):
        # Contiguous target groups and shifts at least as large as the largest
        # group yield bijections with no same-answer donor.
        groups = defaultdict(list)
        for i in rng.permutation(pool).tolist():
            groups[self.items[i].target].append(i)
        order = np.array([i for k in rng.permutation(list(groups)) for i in groups[k]])
        size = max(map(len, groups.values()))
        shifts = np.arange(size, len(order) - size + 1)
        if not len(shifts):
            raise ValueError("No category derangement exists")
        return [
            dict(zip(order.tolist(), np.roll(order, s).tolist(), strict=True))
            for s in rng.choice(shifts, 4, replace=len(shifts) < 4)
        ]


def receiver_sites(ds):
    sites = {
        "receiver_target_token": "Leading-space answer token: embedding or post-block output.",
        "receiver_carrier_token": "Filler slot replaced at embedding or block output.",
        "shifted_token": "Real token immediately before the carrier token (negative control).",
    }
    if not ds.described:
        sites["receiver_exemplar_token"] = "Leading-space exemplar in the identity-map target."
    return sites


def dataset(c):
    if c.task == "described":
        items = [Item(w, k, w, (a, b)) for k, w, a, b in data.CONCEPTS]
    else:
        items = [Item(w, k, k, (w,)) for k, ws in data.CATEGORIES.items() for w in ws]
    return Dataset(c.task, tuple(items), data.TEMPLATES[:8] if c.smoke else data.TEMPLATES)


def spelling_sequences(tok, word):
    return {
        tuple(tok.encode(prefix + form, add_special_tokens=False))
        for form in {word, word.lower(), word.title(), word.upper()}
        for prefix in ("", " ")
    }


def description_leaks(tok, item):
    forbidden = spelling_sequences(tok, item.target)
    for src in item.sources:
        for prefix in ("", " "):
            ids = tuple(tok.encode(prefix + src, add_special_tokens=False))
            if any(seq == ids[i : i + len(seq)] for seq in forbidden for i in range(len(ids))):
                return True
    return False


def spellings(tok, word):
    ids = set()
    for form in {word, word.lower(), word.title(), word.upper()}:
        for prefix in ("", " "):
            s = prefix + form
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1 and tok.decode(enc) == s:
                ids.add(enc[0])
    return sorted(ids)


def minima(c, ds):
    if ds.described:
        return (32, 16) if c.smoke else (96, 16)
    if c.category_holdout:
        return (12, 4) if c.smoke else (12, 10)
    return (4, 8) if c.smoke else (10, 10)


def check_size(c, ds, kinds):
    counts = Counter(i.kind for i in ds.items)
    n, m = minima(c, ds)
    enough = (
        len(ds.items) >= n
        and all(counts[k] >= m for k in kinds)
        and (not c.smoke or len(counts) >= 2)
        if ds.described
        else len(counts) >= n and min(counts.values()) >= m
    )
    if not enough:
        raise RuntimeError(f"Below declared minima {(n, m)}: {dict(counts)}")


def token_filter(c, ds, receiver, sender, audit):
    if receiver.tokenizer.get_vocab() != sender.tokenizer.get_vocab():
        raise ValueError("Tokenizer vocabularies differ")
    tokens = [b.tokenizer for b in (sender, receiver)]
    targets = list(dict.fromkeys(i.target for i in ds.items))
    sources = [i.key for i in ds.items]
    kept = set.intersection(*(set(ridge.filter_names(t, targets, 0)) for t in tokens))
    eligible = set.intersection(*(set(ridge.filter_names(t, sources, 0)) for t in tokens))
    groups = defaultdict(list)
    rejected = []
    for item in ds.items:
        valid = item.target in kept and item.key in eligible
        if valid and ds.described:
            valid = not any(description_leaks(t, item) for t in tokens)
        if valid:
            groups[item.kind].append(item)
        else:
            rejected.append(item.key)
    kinds = list(dict.fromkeys(i.kind for i in ds.items))
    audit.update(
        raw=len(ds.items),
        eligible_by_type={k: len(v) for k, v in groups.items()},
        token_rejected=rejected,
        minima=minima(c, ds),
    )
    if ds.described:
        # Screen both complete types so cross-type donors are possible in smoke.
        kinds = kinds[:2] if c.smoke else kinds
        selected = [i for k in kinds for i in groups[k]]
    else:
        _, m = minima(c, ds)
        width = m if c.smoke else 12
        eligible_kinds = [k for k in kinds if len(groups[k]) >= m]
        limit = 4 if c.smoke and not c.category_holdout else 12
        kinds = sorted(eligible_kinds, key=lambda k: len(groups[k]) < width)[:limit]
        selected = [i for k in kinds for i in groups[k][:width]]
    ds = replace(ds, items=tuple(selected))
    audit["before_screen"] = len(selected)
    check_size(c, ds, kinds)
    return ds


@dataclass(frozen=True)
class Row(episodes.Episode):
    item: int
    category_game: bool
    source_text: str

    @property
    def source(self):
        return self.source_text

    @property
    def question(self):
        q = super().question
        return (
            q.replace("is the target?", "is the category of the target?")
            if self.category_game
            else q
        )


def game_rows(ds, names, templates, rng, offset=0, pool=None):
    rows = []
    for n in names:
        options = ds.distractors(n, names if pool is None else pool)
        for j, t in enumerate(templates):
            opts = rng.choice(options, 3, replace=False).tolist()
            opts.insert((n + j + offset) % 4, ds.items[n].target)
            source = ds.frames[t // ds.variants].format(slot=ds.source(n, t))
            rows.append(Row(ds.items[n].target, tuple(opts), t, n, not ds.described, source))
    return rows


def prompt(ds, backend, row, word, question=True, single=False):
    frame = ds.frames[row.template // ds.variants]
    source = frame.format(slot=word)
    content = source + "\n" + row.question if question else source
    located = vocab.locate_prompt(backend, content, word, frame.index("{slot}"))
    if single and (
        located.first != located.last
        or [located.ids[located.last]]
        != backend.tokenizer.encode(" " + word, add_special_tokens=False)
    ):
        raise ValueError(f"Invalid single-token slot: {word}")
    return located


def token_groups(c, ds, backend, rows, words, *, single=False, question=True):
    return [
        vocab.token_batch(
            backend, [prompt(ds, backend, row, word, question, single) for row, word in group]
        )
        for group in ridge.batches(list(zip(rows, words, strict=True)), c.batch_size)
    ]


def text_score(c, ds, backend, rows, words):
    return torch.cat(
        [
            vocab.receiver_forward(backend, b).label_logits
            for b in token_groups(c, ds, backend, rows, words)
        ]
    )


def prescreen(c, ds, receiver, audit):
    rng = np.random.default_rng(8149)
    templates = [frame * ds.variants + variant for frame in PRESCREEN_FRAMES for variant in (0, 1)]
    rows = game_rows(ds, range(len(ds.items)), templates, rng)
    # Rotate each variant independently across all four correct labels.
    for j, r in enumerate(rows):
        opts = [w for w in r.candidates if w != r.target]
        opts.insert((r.item + r.template // 2) % 4, r.target)
        rows[j] = replace(r, candidates=tuple(opts))
    logits = text_score(c, ds, receiver, rows, [ds.source(r.item, r.template) for r in rows])
    hits = (
        ridge.row_metrics(logits, rows)[1]
        .reshape(len(ds.items), len(PRESCREEN_FRAMES), 2)
        .mean(1)
        .tolist()
    )
    audit["prescreen_scores"] = {
        i.key: dict(zip("ab", scores, strict=True))
        for i, scores in zip(ds.items, hits, strict=True)
    }
    audit["dropped"] = {
        k: v for k, v in audit["prescreen_scores"].items() if min(v.values()) < c.prescreen
    }
    kept = replace(ds, items=tuple(i for i in ds.items if i.key not in audit["dropped"]))
    check_size(c, kept, {i.kind for i in ds.items})
    return kept


def stratify(ds, pool, rng, count):
    groups = defaultdict(list)
    for i in pool:
        groups[ds.items[i].kind].append(i)
    folds = [[] for _ in range(count)]
    for group in groups.values():
        for f, part in zip(folds, ridge.name_folds(group, rng, count), strict=True):
            f.extend(part)
    return tuple(tuple(f) for f in folds)


def category_splits(ds, seed, a, b, partition=None):
    kinds = list(dict.fromkeys(i.kind for i in ds.items))
    if len(kinds) != 12:
        raise ValueError("Held-out categories require 12 eligible categories")
    rng = np.random.default_rng([seed, 4021])
    groups = [
        tuple(n for n, item in enumerate(ds.items) if item.kind in group)
        for group in (
            np.array_split(rng.permutation(kinds), 3)
            if partition is None
            else [[kinds[i] for i in g] for g in partition]
        )
    ]
    return [
        ridge.Split(
            tuple(n for n in range(len(ds.items)) if n not in group),
            group,
            a,
            b,
            tuple(other for other in groups if other != group),
        )
        for group in groups
    ]


def lexical_groups(ds):
    rng = np.random.default_rng(5077)
    by_type = defaultdict(list)
    for n, item in enumerate(ds.items):
        by_type[item.kind].append(n)
    groups = []
    for names in by_type.values():
        order = rng.permutation(names).tolist()
        groups.extend(tuple(order[i : i + 4]) for i in range(0, len(order) - 3, 4))
    return [groups[i] for i in rng.permutation(len(groups))]


def lexical_group_indices(c, seed, total):
    count = c.lexical_seed_count
    start = c.seeds.index(seed) if count is None else seed % count
    if c.lexical_folds and (
        start >= total or (count and len({s % count for s in c.seeds}) != len(c.seeds))
    ):
        raise ValueError("Empty or duplicated lexical seed allocation")
    return list(range(start, total, len(c.seeds) if count is None else count))[: c.lexical_folds]


def lexical_splits(c, ds, seed, a, b):
    all_groups = lexical_groups(ds)
    groups = [all_groups[i] for i in lexical_group_indices(c, seed, len(all_groups))]
    clean, matched = [], []
    indices = [
        data.word_index(w for src in item.sources for w in data.content(src)) for item in ds.items
    ]
    for fi, group in enumerate(groups):
        test_sources = [src for n in group for src in ds.items[n].sources]
        test_index = data.word_index(w for src in test_sources for w in data.content(src))
        pool = [n for n in range(len(ds.items)) if n not in group]
        train = tuple(
            n
            for n in pool
            if not any(data.content_overlap(src, test_index) for src in ds.items[n].sources)
            and not any(data.content_overlap(src, indices[n]) for src in test_sources)
        )
        minimum = 8 if c.smoke else 40
        if len(train) < minimum:
            raise ValueError(
                f"Lexical fold {fi} leaves {len(train)} training items; need {minimum}"
            )
        rng = np.random.default_rng([5077, seed, fi])
        counts = Counter(ds.items[n].kind for n in train)
        sampled = tuple(
            sorted(
                n
                for kind, count in counts.items()
                for n in rng.choice(
                    [n for n in pool if ds.items[n].kind == kind], count, replace=False
                ).tolist()
            )
        )
        for folds, names in ((clean, train), (matched, sampled)):
            inner = stratify(ds, names, np.random.default_rng([seed, 5077, fi, 1]), 3)
            folds.append(ridge.Split(names, group, a, b, inner))
    return dict(zip(LEXICAL_REGIMES, (clean, matched), strict=True)) if groups else {}


def splits(ds, seed, c=None):
    rng = np.random.default_rng(seed)
    names = tuple(range(len(ds.items)))
    frames = rng.permutation(len(ds.frames)).tolist()
    train, test = frames[4:], frames[:4]

    def axis(frames, variant=None):
        return tuple(
            t * ds.variants + (i % ds.variants if variant is None else variant)
            for i, t in enumerate(frames)
        )

    a, b = axis(train), axis(test)
    held = []
    for fold in stratify(ds, names, rng, 4):
        rest = tuple(n for n in names if n not in fold)
        held.append(ridge.Split(rest, fold, a, b, stratify(ds, rest, rng, 3)))

    def seen(a, b):
        return ridge.Split(names, names, a, b, (), ridge.name_folds(a, rng, 3))

    if not ds.described:
        stages = {"seen_exemplars": [seen(a, b)], "held_out_exemplars": held}
        if c is not None and c.category_holdout:
            stages["held_out_categories"] = category_splits(
                ds,
                seed,
                a,
                b,
                COVERING[c.seeds.index(seed) % 5] if c.category_folds == "covering" else None,
            )
        return stages
    stages = {
        "seen_descriptions": [seen(a, b)],
        "held_out_concepts": held,
        "paraphrase": [
            seen(axis(train, v), axis(test[2 * v : 2 * v + 2], 1 - v)) for v in range(2)
        ],
    }
    if c is not None and c.lexical_folds:
        stages.update(lexical_splits(c, ds, seed, a, b))
        if c.lexical_paraphrase:
            folds = []
            for fi, clean in enumerate(stages["lexical_clean"]):
                for v in range(2):
                    templates = axis(train, v)
                    folds.append(
                        ridge.Split(
                            clean.train_names + clean.test_names,
                            clean.test_names,
                            templates,
                            tuple(t for t in b if t % 2 == 1 - v),
                            (),
                            ridge.name_folds(
                                templates, np.random.default_rng([seed, 6203, fi, v]), 3
                            ),
                        )
                    )
            stages["lexical_paraphrase"] = folds
    return stages


def select_lexicon(tok, size, ds):
    excluded = set(data.CATEGORIES) | {w for ws in data.CATEGORIES.values() for w in ws}
    excluded.update(i.key for i in ds.items)
    excluded.update(i.target for i in ds.items)
    index = data.word_index(w.lower() for w in excluded)
    eligible = []
    for token in sorted(set(tok.get_vocab().values())):
        spelling = tok.decode([token])
        if re.fullmatch(" [a-z]{4,12}", spelling):
            word = spelling[1:]
            if (
                word not in data.STOP
                and not data.related_words(word, index)
                and tok.encode(spelling, add_special_tokens=False) == [token]
            ):
                eligible.append((word, token))
    if len(eligible) < size:
        raise ValueError(f"Only {len(eligible)} eligible lexicon words for {size}")
    entries = [eligible[i] for i in np.random.default_rng(6011).permutation(len(eligible))[:size]]
    return {
        "entries": entries,
        "eligible": len(eligible),
        "sha256": hashlib.sha256(json.dumps(entries).encode()).hexdigest(),
    }


def capture_lexicon(c, ds, receiver, sender, entries, identities):
    rows = game_rows(ds, range(len(ds.items)), range(ds.width), np.random.default_rng(6011))
    inputs = [(rows[t], w) for w, _ in entries for t in range(ds.width)]
    xs, ys = defaultdict(list), defaultdict(list)
    for start in range(0, len(inputs), c.batch_size):
        batch = inputs[start : start + c.batch_size]
        prompts = [prompt(ds, sender, r, w, False, True) for r, w in batch]
        for (_, k), v in ridge.capture(
            sender, vocab.token_batch(sender, prompts), c.sender_layers, both=False
        ).items():
            xs[k].append(v)
        prompts = [prompt(ds, receiver, r, w, single=True) for r, w in batch]
        if start == 0:
            prompts.append(prompt(ds, receiver, rows[0], ds.items[0].key, single=True))
        tokens = vocab.token_batch(receiver, prompts)
        states = {k: v for (_, k), v in ridge.capture(receiver, tokens, [0], both=False).items()}
        states["embed"] = receiver.model.get_input_embeddings()(
            tokens.ids[tokens.rows, tokens.slots]
        )
        for k, v in states.items():
            if start == 0 and ridge.compare_rows(v[-1:], identities[k][:1]) > ridge.RELATIVE_ATOL:
                raise RuntimeError("Lexicon exemplar capture mismatch")
            ys[k].append(v[: len(batch)])
    return ({k: torch.cat(v) for k, v in xs.items()}, {k: torch.cat(v) for k, v in ys.items()})


def capture_states(c, ds, receiver, sender, audit, inventory=None):
    rows = game_rows(ds, range(len(ds.items)), range(ds.width), np.random.default_rng(712))
    xs, ys, identities, ranks = (defaultdict(list) for _ in range(4))
    audit["site_tokens"] = []
    # Sample distinct types first, then fill if fewer than five types survived.
    first_by_type = {}
    for i, item in enumerate(ds.items):
        first_by_type.setdefault(item.kind, i)
    samples = list(dict.fromkeys([*first_by_type.values(), *range(len(ds.items))]))[:5]
    if ds.described:
        audit["last_content_word_site"] = {item.key: {} for item in ds.items}
    layers = tuple(dict.fromkeys((*c.sender_layers, 11)))
    targets = tuple(dict.fromkeys((0, *c.target_layers, "embed")))
    spell = (
        {i.target: spellings(sender.tokenizer, i.target) for i in ds.items} if ds.described else {}
    )
    for batch in ridge.batches(rows, c.batch_size):
        prompts = [
            prompt(ds, sender, r, ds.source(r.item, r.template), False, not ds.described)
            for r in batch
        ]
        for r, p in zip(batch, prompts, strict=True):
            span = sender.tokenizer.decode(list(p.ids[p.first : p.last + 1]))
            if ds.described:
                source = ds.source(r.item, r.template)
                start = p.rendered.index(r.source) + ds.frames[r.template // ds.variants].index(
                    "{slot}"
                )
                last_char = (
                    start
                    + max(
                        m.end()
                        for m in re.finditer("[a-z]+", source.lower())
                        if m[0] not in data.STOP
                    )
                    - 1
                )
                offsets = sender.tokenizer(
                    p.rendered, add_special_tokens=False, return_offsets_mapping=True
                )["offset_mapping"]
                left, right = offsets[p.last]
                audit["last_content_word_site"][ds.items[r.item].key][str(r.template)] = (
                    left <= last_char < right
                )
            if r.item in samples and r.template // ds.variants < 3:
                audit["site_tokens"].append(
                    {
                        "item": ds.items[r.item].key,
                        "type": ds.items[r.item].kind,
                        "template": r.template,
                        "decoded_span": span,
                        "sites": {
                            s: {"index": idx, "decoded": sender.tokenizer.decode([p.ids[idx]])}
                            for s in ds.sites
                            for idx in [len(p.ids) - 1 if s == "final_token" else p.last]
                        },
                    }
                )
                receiver_words = {
                    "receiver_target_token": r.target,
                    "receiver_carrier_token": vocab.FILLER,
                    "shifted_token": vocab.FILLER,
                }
                if not ds.described:
                    receiver_words["receiver_exemplar_token"] = ds.items[r.item].key
                for site, word in receiver_words.items():
                    rp = prompt(ds, receiver, r, word, single=True)
                    idx = rp.last - int(site == "shifted_token")
                    audit["site_tokens"][-1]["sites"][site] = {
                        "index": idx,
                        "decoded": receiver.tokenizer.decode([rp.ids[idx]]),
                    }
        x = ridge.capture(sender, vocab.token_batch(sender, prompts), layers, both=ds.described)
        for (site, layer), values in x.items():
            key = (next(iter(ds.sites)) if site == "name_last_token" else site, layer)
            xs[key].append(values)
            if ds.described:
                logits = vocab.logit_lens(
                    sender.model.model.norm, sender.model.get_output_embeddings(), values
                )
                # Evaluate complete spelling ranks in columns, keeping only one
                # vocabulary-width comparison per row in memory at a time.
                ids = [spell[r.target] for r in batch]
                width = max(map(len, ids))
                padded = torch.tensor(
                    [v + [v[0]] * (width - len(v)) for v in ids], device=logits.device
                )
                thresholds = logits.gather(1, padded)
                by_spelling = torch.stack(
                    [1 + (logits > thresholds[:, i : i + 1]).sum(1) for i in range(width)], dim=1
                ).tolist()
                for tokens, positions in zip(ids, by_spelling, strict=True):
                    ranks[key].append(
                        {
                            sender.tokenizer.decode([token]): positions[j]
                            for j, token in enumerate(tokens)
                        }
                    )

        def receiver_states(group, words):
            (tokens,) = token_groups(c, ds, receiver, group, words, single=True)
            states = ridge.capture(
                receiver, tokens, [t for t in targets if t != "embed"], both=False
            )
            result = {k: v for (_, k), v in states.items()}
            result["embed"] = receiver.model.get_input_embeddings()(
                tokens.ids[tokens.rows, tokens.slots]
            )
            return result

        words = [r.target for r in batch]
        native = receiver_states(batch, words)
        changed = [replace(r, candidates=r.candidates[1:] + r.candidates[:1]) for r in batch]
        other = receiver_states(changed, words)
        for k, v in native.items():
            if ridge.compare_rows(v, other[k]) > ridge.RELATIVE_ATOL:
                raise RuntimeError("Question invariance failed")
            ys[k].append(v)
        if not ds.described:
            for k, v in receiver_states(batch, [ds.items[r.item].key for r in batch]).items():
                identities[k].append(v)
    x_kw = defaultdict(list)
    if c.keyword_baseline and ds.described:
        if inventory is None:
            inventory = keyword_list(ds, receiver.tokenizer)
        for kind in c.keyword_words:
            for batch in ridge.batches(rows, c.batch_size):
                prompts = [
                    prompt(
                        ds,
                        sender,
                        r,
                        keyword_word(
                            kind, ds.source(r.item, r.template), ds.items[r.item], inventory
                        ),
                        False,
                        False,
                    )
                    for r in batch
                ]
                for row, located in zip(batch, prompts, strict=True):
                    if row.item in samples and row.template // ds.variants < 3:
                        audit["site_tokens"].append(
                            {
                                "item": ds.items[row.item].key,
                                "type": ds.items[row.item].kind,
                                "template": row.template,
                                "keyword_kind": kind,
                                "decoded_span": sender.tokenizer.decode(
                                    list(located.ids[located.first : located.last + 1])
                                ),
                                "sites": {
                                    s: {
                                        "index": pos,
                                        "decoded": sender.tokenizer.decode([located.ids[pos]]),
                                    }
                                    for s in ds.sites
                                    for pos in [
                                        len(located.ids) - 1 if s == "final_token" else located.last
                                    ]
                                },
                            }
                        )
                for (site, layer), values in ridge.capture(
                    sender, vocab.token_batch(sender, prompts), layers, both=True
                ).items():
                    key = (next(iter(ds.sites)) if site == "name_last_token" else site, layer)
                    x_kw[key if kind == "last" else (kind, *key)].append(values)
    return (
        *({k: torch.cat(v) for k, v in cache.items()} for cache in (xs, ys, identities)),
        ranks,
        {k: torch.cat(v) for k, v in x_kw.items()},
    )


def cells(c, ds, regime):
    site = next(iter(ds.sites))
    if regime == "seen_descriptions":
        return [(site, 11, "embed")]
    grid = [
        (s, k, t) for s in (c.sites or ds.sites) for k in c.sender_layers for t in c.target_layers
    ]
    if regime == "seen_exemplars" and (site, 11, "embed") not in grid:
        grid.append((site, 11, "embed"))
    return grid


def keyword_word(kind, src, item, inventory):
    if kind == "last":
        return inventory[src][1]
    if kind == "target":
        return item.target
    words = data.content(src)
    if kind == "bag":
        return " ".join(words)
    index = 2 if kind == "penultimate" else 3
    if len(words) < index:
        raise ValueError(f"Too few content words for {kind}: {src}")
    return words[-index]


def keywords(tok, description):
    words = data.content(description)
    eligible = [
        w for w in dict.fromkeys(words) if len(tok.encode(" " + w, add_special_tokens=False)) == 1
    ]
    return eligible, words[-1]


def keyword_list(ds, tok):
    return {src: keywords(tok, src) for i in ds.items for src in i.sources} if ds.described else {}


def planned_forwards(c, ds, keyword_map, before_screen):
    """Plan from frozen eligibility, seed splits and tokenized keyword inventory, before fitting."""

    def batches(n):
        return math.ceil(n / c.batch_size)

    screen = batches(len(PRESCREEN_FRAMES) * ds.variants * before_screen) if ds.described else 0
    capture = (3 if ds.described else 4) * batches(len(ds.items) * ds.width)
    if c.keyword_baseline and ds.described:
        for item in ds.items:
            for src in item.sources:
                for kind in c.keyword_words:
                    keyword_word(kind, src, item, keyword_map)
        capture += len(c.keyword_words) * batches(len(ds.items) * ds.width)
    if c.sites and (set(c.sites) - set(ds.sites) or len(set(c.sites)) != len(c.sites)):
        raise ValueError("Unknown task site")
    capture += 2 * batches(c.lexicon_size * ds.width)
    plan = {"prescreen": screen, "capture": capture, "seeds": {}, "total": screen + capture}
    for seed in c.seeds:
        stages = {}
        all_stages = splits(ds, seed, c)
        if c.regimes and set(c.regimes) - set(all_stages):
            raise ValueError("Unknown or disabled regime")
        for regime, folds in all_stages.items():
            if c.regimes and regime not in c.regimes:
                continue
            parts = []
            for split in folds:
                b = batches(len(split.test_names) * len(split.test_templates))
                inner = sum(
                    batches(len(n) * len(t)) for _, _, n, t in ridge.inner_partitions(split)
                )
                control_layers = set((0, *c.target_layers, "embed"))
                # Six shared interventions, plus sender text on T1.
                controls = b * (6 + int(ds.described) + 2 * len(control_layers))
                if regime == "held_out_categories":
                    controls += b * len(control_layers)
                if ds.described:
                    controls += batches(
                        sum(
                            len(set(ws) | {last})
                            for n in split.test_names
                            for t in split.test_templates
                            for ws, last in [keyword_map[ds.source(n, t)]]
                        )
                    )
                # Both tasks score intact, shuffled and six donors. T2 adds identity.
                identity_selection = 0 if ds.described else len(c.game_alphas) * inner
                cell = (
                    len(c.game_alphas) * inner + identity_selection + b * (8 if ds.described else 9)
                )
                if c.keyword_baseline and regime in KEYWORD_REGIMES:
                    cell += (
                        len(c.keyword_words)
                        * (len(c.keyword_alphas or c.game_alphas) * inner + 2 * b)
                        + b
                    )
                if regime == "lexical_paraphrase":
                    cell += b
                if c.lexicon_size and regime == "held_out_categories":
                    controls += 2 * b * len(control_layers)
                    cell += len(c.game_alphas) * inner + 2 * b
                parts.append(
                    {"controls": controls, "identity_selection": identity_selection, "cell": cell}
                )
            stages[regime] = parts
        count = sum(
            p["controls"] + len(cells(c, ds, r)) * p["cell"]
            for r, parts in stages.items()
            for p in parts
        )
        plan["seeds"][str(seed)] = {"total": count, "folds": stages}
        plan["total"] += count
    return plan


def inner_games(c, ds, split, receiver, rng, regime=None):
    games = []
    for tn, tt, vn, vt in ridge.inner_partitions(split):
        if regime in LEXICAL_REGIMES:
            pool = tuple(
                n for n in range(len(ds.items)) if n not in tn and n not in split.test_names
            )
            rows = game_rows(ds, vn, vt, rng, 0, pool)
            allowed = {ds.items[n].target for n in pool}
            if any(not set(row.candidates) <= allowed for row in rows):
                raise RuntimeError("Inner candidate escaped lexical pool")
        else:
            rows = game_rows(ds, vn, vt, rng)
        carriers = token_groups(c, ds, receiver, rows, [vocab.FILLER] * len(rows), single=True)
        games.append(
            ridge.InnerGame(
                ridge.pair_indices(tn, tt, ds.width, receiver.device),
                ridge.pair_indices(vn, vt, ds.width, receiver.device),
                rows,
                carriers,
            )
        )
    return games


def fit(c, ds, receiver, split, games, x, y, layer, shuffle):
    """Fit on the outer training product, with the criterion evaluated strictly inside it."""
    train = ridge.pair_indices(split.train_names, split.train_templates, ds.width, x.device)
    shuffled = ridge.pair_indices(
        [shuffle[n] for n in split.train_names], split.train_templates, ds.width, x.device
    )
    selection = ridge.select_game_lambda(
        receiver, x, {layer: y}, split, ds.width, games, c.game_alphas
    )[layer]
    diagnostic = ridge.select_lambda(x, {layer: y}, split, ds.width, ridge.ALPHAS)[layer]
    outcomes = [y[train], y[shuffled]]
    model = ridge.ridge_fit(x[train], torch.cat(outcomes, 1), selection["lambda"])
    return model, {"game": selection, "reconstruction_only": diagnostic}


def metrics(logits, rows):
    pred, correct, logp = ridge.row_metrics(logits, rows)
    return torch.stack((pred, correct, logp), dim=1).cpu().numpy()


def keyword_scores(c, ds, receiver, rows, inventory):
    requests = []
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        src = ds.source(row.item, row.template)
        words, last = inventory[src]
        for word in dict.fromkeys([*words, last]):
            groups[row.item, src, word].append((index, len(requests)))
            requests.append((row, word))
    kw_rows, kw_words = zip(*requests, strict=True)
    scores = metrics(text_score(c, ds, receiver, kw_rows, kw_words), kw_rows)
    best = np.full((len(rows), 3), np.nan)
    last_scores = np.empty_like(best)
    best_words = [None] * len(rows)
    choices = {}
    for (n, src, word), pairs in groups.items():
        dest, indices = zip(*pairs, strict=True)
        vals = scores[list(indices)]
        eligible, last = inventory[src]
        if word == last:
            last_scores[list(dest)] = vals
        key = (n, src)
        criterion = tuple(vals[:, 1:].mean(0))
        if word in eligible and (key not in choices or criterion > choices[key]):
            choices[key] = criterion
            best[list(dest)] = vals
            for i in dest:
                best_words[i] = word
    return best, last_scores, best_words


@dataclass
class Game:
    rows: list
    carriers: list
    shared: dict
    metadata: list
    donors: dict
    shuffle: dict
    source_donors: dict = field(default_factory=dict)
    span_diagnostics: dict = field(default_factory=dict)


def span_oracle(train, test):
    """Project onto the training affine span and measure its rank and test energy."""
    train, test = train.double(), test.double()
    mean = train.mean(0)
    _, singular, vh = torch.linalg.svd(train - mean, full_matrices=False)
    basis = vh[singular > 1e-6 * singular.max()].T
    centred = test - mean
    coordinates = centred @ basis
    energy = centred.square().sum(dim=1)
    diagnostics = {
        "span_rank": basis.shape[1],
        "span_dimension": train.shape[1],
        "span_train_rows": train.shape[0],
        "span_energy_fraction": (
            None
            if (energy == 0).any()
            else float((coordinates.square().sum(dim=1) / energy).mean())
        ),
    }
    return mean + coordinates @ basis.T, diagnostics


def prepare(c, ds, receiver, sender, split, y, ranks, rng, offset, inventory, checks, regime=None):
    # Four-exemplar smoke folds have only one test exemplar per category.
    # Use another exemplar at the held-out template in that case.
    external_same = (
        not ds.described and min(Counter(ds.items[n].kind for n in split.test_names).values()) == 1
    )
    if external_same and not c.smoke:
        raise RuntimeError("Same-category donor from training requires smoke mode")
    rows = game_rows(ds, split.test_names, split.test_templates, rng, offset)
    carrier = token_groups(c, ds, receiver, rows, [vocab.FILLER] * len(rows), single=True)
    text = token_groups(c, ds, receiver, rows, [r.target for r in rows], single=True)
    idx = ridge.pair_indices(split.test_names, split.test_templates, ds.width, receiver.device)
    train = ridge.pair_indices(split.train_names, split.train_templates, ds.width, receiver.device)
    raw = defaultdict(list)
    for a, b, group in zip(carrier, text, ridge.batches(rows, c.batch_size), strict=True):
        ids = b.ids[b.rows, b.slots]
        vocab.check_text_tokens(
            a, b, vocab.leading_space_token(receiver.tokenizer, vocab.FILLER)["token_ids"][0], ids
        )
        vectors = receiver.model.get_input_embeddings()(ids)
        plain = vocab.receiver_forward(receiver, b).label_logits
        literal = vocab.receiver_forward(receiver, a, vectors).label_logits
        shifted = vocab.receiver_forward(
            receiver, replace(a, slots=a.slots - 1), vectors
        ).label_logits
        vocab.check_identity(literal, plain, "literal vs text")
        vocab.check_shifted(shifted, plain)
        wrong_words = [r.candidates[(r.correct_label + 1) % 4] for r in group]
        wrong_ids = torch.tensor(
            [receiver.tokenizer.encode(" " + w, add_special_tokens=False)[0] for w in wrong_words],
            device=receiver.device,
        )
        wrong = receiver.model.get_input_embeddings()(wrong_ids)
        raw["wrong_literal"].append(vocab.receiver_forward(receiver, a, wrong).label_logits)
        raw["text"].append(plain)
        raw["literal"].append(literal)
        raw["no_message"].append(vocab.receiver_forward(receiver, a).label_logits)
    shared = {k: metrics(torch.cat(v), rows) for k, v in raw.items()}
    span_diagnostics = {}
    for k, values in y.items():
        native = ridge.score_vectors(receiver, carrier, values[idx], k)
        shared[f"native/{k}"] = metrics(native, rows)
        mean = values[train].double().mean(0).expand(len(idx), -1)
        shared[f"mean_only/{k}"] = metrics(ridge.score_vectors(receiver, carrier, mean, k), rows)
        if regime == "held_out_categories":
            projected, span_diagnostics[f"span_oracle/{k}"] = span_oracle(
                values[train], values[idx]
            )
            shared[f"span_oracle/{k}"] = metrics(
                ridge.score_vectors(receiver, carrier, projected, k), rows
            )
    checks.update(
        shifted_differs_on_every_row=True,
        text=shared["text"][:, 1].mean(),
        native_block_0=shared["native/0"][:, 1].mean(),
    )
    # Thresholds are applied to the entire preregistered regime, after all folds.
    sources = [ds.source(r.item, r.template) for r in rows]
    key = "description_text" if ds.described else "literal_exemplar"
    shared[key] = metrics(text_score(c, ds, receiver, rows, sources), rows)
    chosen = [None] * len(rows)
    if ds.described:
        shared["sender_text"] = metrics(text_score(c, ds, sender, rows, sources), rows)
        shared["keyword_text"], shared["keyword_last"], chosen = keyword_scores(
            c, ds, receiver, rows, inventory
        )
    training_index = (
        data.word_index(
            w
            for i in split.train_names
            for t in split.train_templates
            for w in data.content(ds.source(i, t))
        )
        if ds.described
        else None
    )
    metadata = []
    donors = defaultdict(list)
    source_donors = defaultdict(list)
    permutations = ds.donor_maps(split.test_names, rng)
    within_type = {}
    if ds.described:
        groups = defaultdict(list)
        for i in split.test_names:
            groups[ds.items[i].kind].append(i)
        for group in groups.values():
            within_type.update(ds.donor_maps(group, rng)[0])
    positions = {(row.item, row.template): j for j, row in enumerate(rows)}
    for j, (row, src, index) in enumerate(zip(rows, sources, idx.tolist(), strict=True)):
        n, t = row.item, row.template
        item = ds.items[n]
        metadata.append(
            {
                ds.cluster: item.key,
                "type": item.kind,
                "target": item.target,
                "variant": "ab"[t % 2] if ds.described else None,
                "frame": t // ds.variants,
                "source": src,
                "candidates": row.candidates,
                "correct_label": episodes.LABELS[row.correct_label],
            }
        )
        if ds.described:
            metadata[-1].update(
                keyword_words={k: keyword_word(k, src, item, inventory) for k in c.keyword_words},
                same_final_word=src.split()[-1].strip(".,;:!?") == inventory[src][1],
                content_overlap=data.content_overlap(src, training_index),
                keyword_max_word=chosen[j],
                keyword_last_word=inventory[src][1],
                lens_rank={f"{s}/{k}": min(v[index].values()) for (s, k), v in ranks.items()},
                lens_rank_by_spelling={f"{s}/{k}": v[index] for (s, k), v in ranks.items()},
            )
            if regime == "lexical_clean" and metadata[-1]["content_overlap"] != 0:
                raise RuntimeError("Lexical clean test row overlaps training content")
        for d, mapping in enumerate(permutations):
            donors[f"deranged/{d}"].append(positions[mapping[n], t])
        options = [
            i
            for i in split.test_names
            if ds.items[i].target in row.candidates and ds.items[i].target != item.target
        ]
        donors["deranged_in_candidates"].append(positions[int(rng.choice(options)), t])
        if ds.described:
            donors["same_type_deranged"].append(positions[within_type[n], t])
        else:
            same = [i for i in split.test_names if i != n and ds.items[i].kind == item.kind]
            if external_same:
                same = same or [
                    i for i in split.train_names if i != n and ds.items[i].kind == item.kind
                ]
                source_donors["same_category_donor"].append(int(rng.choice(same)) * ds.width + t)
            else:
                donors["same_category_donor"].append(positions[int(rng.choice(same)), t])
    return Game(
        rows,
        carrier,
        shared,
        metadata,
        donors,
        ds.donor_maps(split.train_names, rng)[0],
        source_donors,
        span_diagnostics,
    )


def gates(games, checks):
    for key in ("text", "native/0"):
        accuracy = float(np.concatenate([g.shared[key] for g in games])[:, 1].mean())
        checks[key] = accuracy
        if accuracy < 0.95:
            raise RuntimeError(f"Blocking {key} accuracy {accuracy} below 0.95")
    wrong = float(np.concatenate([g.shared["wrong_literal"] for g in games])[:, 1].mean())
    checks["wrong_literal"] = wrong
    if wrong > 0.05:
        raise RuntimeError(f"Blocking wrong-literal accuracy {wrong} above 0.05")
    if "sender_text" in games[0].shared:
        acc = float(np.concatenate([g.shared["sender_text"] for g in games])[:, 1].mean())
        checks.update(sender_text_accuracy=acc, sender_text_warning=acc < 0.9)


def lexicon_game(c, ds, receiver, x, identity, split, games, layer, idx, lexicon):
    """Fit on lexicon words and select the penalty on inner exemplar games."""
    lx, ly = [
        v.reshape(c.lexicon_size, ds.width, -1)[:, split.train_templates] for v in lexicon[:2]
    ]
    predictions_by_alpha = lexicon[2]
    a, b = lx.flatten(0, 1), ly.flatten(0, 1)
    scale = ridge.lambda_scale(a)
    curve = []
    for alpha in c.game_alphas:
        if alpha not in predictions_by_alpha:
            candidate = ridge.ridge_fit(a, b, alpha * scale)
            predictions_by_alpha[alpha] = candidate.predict(x)
        predicted = predictions_by_alpha[alpha]
        total = 0.0
        for ig in games:
            logits = ridge.score_vectors(receiver, ig.carriers, predicted[ig.valid], layer)
            total += float(ridge.row_metrics(logits, ig.rows)[2].sum())
        curve.append(total / sum(len(ig.rows) for ig in games))
    best = c.game_alphas[int(np.argmax(curve))]
    predicted = predictions_by_alpha[best][idx]
    report = {
        "alpha": best,
        "lambda": best * scale,
        "lambda_scale": scale,
        "lambda_at_grid_edge": best in (min(c.game_alphas), max(c.game_alphas)),
        **ridge.criterion_report(c.game_alphas, curve, maximize=True),
    }
    order = np.random.default_rng(6012).permutation(c.lexicon_size)
    valid, train = np.split(order, [max(1, len(order) // 10)])
    if len(train):
        a, targets = lx[train].flatten(0, 1), ly[valid].flatten(0, 1)
        diagnostic = ridge.ridge_fit(a, ly[train].flatten(0, 1), best * ridge.lambda_scale(a))
        residual = diagnostic.predict(lx[valid].flatten(0, 1)) - targets
        report["relative_reconstruction_error"] = (
            float(residual.norm() / targets.norm()) if targets.norm() else None
        )
    report["span"] = span_oracle(b, identity[idx])[1]
    return predicted, report


def score_cell(
    c,
    ds,
    receiver,
    x,
    y,
    identity,
    split,
    game,
    games,
    layer,
    x_kw=None,
    *,
    fitted_variant=False,
    lexicon=None,
):
    model, selection = fit(c, ds, receiver, split, games, x, y, layer, game.shuffle)
    idx = ridge.pair_indices(split.test_names, split.test_templates, ds.width, receiver.device)
    predictions = model.predict(x[idx]).split(y.shape[1], dim=1)
    vectors = {"intact": predictions[0], "shuffled_fit": predictions[1]}
    if fitted_variant:
        vectors["fitted_variant"] = model.predict(x[idx ^ 1])[:, : y.shape[1]]
    if identity is not None:
        criterion = ridge.select_game_lambda(
            receiver, x, {layer: identity}, split, ds.width, games, c.game_alphas
        )[layer]
        train = ridge.pair_indices(split.train_names, split.train_templates, ds.width, x.device)
        identity_model = ridge.ridge_fit(x[train], identity[train], criterion["lambda"])
        vectors["identity_bridge"] = identity_model.predict(x[idx])
        selection["identity_game"] = criterion
    vectors.update({key: predictions[0][order] for key, order in game.donors.items()})
    for key, order in game.source_donors.items():
        vectors[key] = model.predict(x[order])[:, : y.shape[1]]
    if lexicon is not None:
        predicted, selection["lexicon_game"] = lexicon_game(
            c, ds, receiver, x, identity, split, games, layer, idx, lexicon
        )
        vectors["lexicon_bridge"] = predicted
        vectors["lexicon_bridge_deranged"] = predicted[game.donors["deranged/0"]]
    word_scores = {}
    if x_kw is not None:
        states = x_kw if isinstance(x_kw, dict) else {"last": x_kw}
        for kind, state in states.items():
            suffix = "" if kind == "last" else "/" + kind
            criterion = ridge.select_game_lambda(
                receiver,
                state,
                {layer: y},
                split,
                ds.width,
                games,
                c.keyword_alphas or c.game_alphas,
            )[layer]
            train = ridge.pair_indices(split.train_names, split.train_templates, ds.width, x.device)
            keyword_model = ridge.ridge_fit(state[train], y[train], criterion["lambda"])
            predicted = keyword_model.predict(state[idx])
            vectors["keyword_map" + suffix] = predicted
            if kind == "last":
                vectors["keyword_state"] = model.predict(state[idx])[:, : y.shape[1]]
            vectors["keyword_map_deranged" + suffix] = predicted[game.donors["deranged/0"]]
            selection["keyword_game" + suffix] = criterion
            if kind in WORDS[:3]:
                word_scores[kind] = criterion["inner_criterion_by_alpha"][str(criterion["alpha"])]
    scores = {
        k: metrics(ridge.score_vectors(receiver, game.carriers, v, layer), game.rows)
        for k, v in vectors.items()
    }
    for criterion in selection.values():
        if "lambda_at_grid_edge" in criterion:
            annotate_edge(criterion)
    if len(word_scores) == 3:
        best = max(word_scores, key=word_scores.get)
        selection["keyword_inner_best"] = best
        arrays = {k: scores["keyword_map" + ("" if k == "last" else "/" + k)] for k in word_scores}
        scores["keyword_inner_best"] = arrays[best]
        stack = np.stack(list(arrays.values()))
        chosen = np.argmax(stack[:, :, 1], axis=0)
        optimistic = stack[chosen, np.arange(len(idx))].copy()
        optimistic[:, 2] = stack[:, :, 2].max(axis=0)
        scores["keyword_test_max"] = optimistic
    return scores, selection


def annotate_edge(criterion):
    curve = criterion["inner_criterion_by_alpha"]
    values = sorted(curve, key=float)
    edge = str(criterion["alpha"])
    criterion["edge_saturated"] = bool(
        criterion["lambda_at_grid_edge"]
        and len(values) > 1
        and abs(curve[edge] - curve[values[1] if edge == values[0] else values[-2]]) < 0.01
    )


def cluster_contrast(delta, keys, unit):
    grouped = defaultdict(list)
    for k, v in zip(keys, delta, strict=True):
        grouped[k].append(v)
    means = np.array([np.mean(v, axis=0) for v in grouped.values()])
    rng = np.random.default_rng(1974)
    draws = means[rng.integers(len(means), size=(2000, len(means)))].mean(axis=1)
    return {
        "unit": unit,
        "n_clusters": len(means),
        **{
            metric: {
                "delta": means[:, i].mean(),
                "ci95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
            }
            for i, metric in enumerate(("accuracy", "logp_correct"))
        },
    }


def summary(conditions, metadata):
    labels = np.array([r["correct_label"] for r in metadata])
    report = {}
    for k, v in conditions.items():
        use = np.isfinite(v[:, 1])
        report[k] = {
            "n": int(use.sum()),
            "correct": int(v[use, 1].sum()),
            "accuracy": float(v[use, 1].mean()) if use.any() else None,
            "logp_correct": float(v[use, 2].mean()) if use.any() else None,
            "accuracy_by_correct_label": {
                label: float(v[subset, 1].mean()) if subset.any() else None
                for label in episodes.LABELS
                for subset in [(labels == label) & use]
            },
        }
    return report


def write_rows(stream, context, ds, game, conditions):
    for j, meta in enumerate(game.metadata):
        record = dict(context, **meta)
        record["scores"] = {
            k: {
                "predicted_label": episodes.LABELS[int(v[j, 0])],
                "correct": bool(v[j, 1]),
                "logp_correct": float(v[j, 2]),
            }
            if np.isfinite(v[j, 0])
            else None
            for k, v in conditions.items()
        }
        record["donors"] = {
            k: game.metadata[order[j]][ds.cluster]
            for k, order in game.donors.items()
            if k in conditions
        }
        record["donor_types"] = {
            k: game.metadata[game.donors[k][j]]["type"] for k in record["donors"]
        }
        for k, order in game.source_donors.items():
            if k in conditions:
                item = ds.items[order[j] // ds.width]
                record["donors"][k] = item.key
                record["donor_types"][k] = item.kind
        for name in conditions:
            if name.startswith("keyword_map_deranged/") or name == "lexicon_bridge_deranged":
                donor = game.metadata[game.donors["deranged/0"][j]]
                record["donors"][name] = donor[ds.cluster]
                record["donor_types"][name] = donor["type"]
        if "keyword_map_deranged" in conditions:
            donor = game.metadata[game.donors["deranged/0"][j]]
            record["donors"]["keyword_map_deranged"] = donor[ds.cluster]
            record["donor_types"]["keyword_map_deranged"] = donor["type"]
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def check_count(actual, expected, stage):
    if actual != expected:
        raise RuntimeError(f"{stage} batched forward count: {actual} != {expected}")


def save(path, result, mode="w"):
    # Publish only a fully serialized snapshot. The final and initial files use
    # a no-clobber hard link, including when two launchers race.
    with NamedTemporaryFile(
        mode="w", dir=Path(path).parent, delete=False, encoding="utf-8"
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(result, stream, allow_nan=False)
            stream.flush()
            if mode == "x":
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


@torch.no_grad()
def run_concept_bridge(c, receiver, sender, stimuli=None):
    c.validate()
    require_new(c)
    data.validate()
    result = {
        "complete": False,
        "config": asdict(c),
        "game_alpha_grid": c.game_alphas,
        "reading_notes": NOTES,
        "outcome_guide": GUIDE[c.task],
        "code_sha256": ridge.code_sha256(),
        "seed_dependence": {
            "shared": "Sender and receiver states and lexicon are shared across seeds.",
            "all_regimes": "Frame partitions, candidate order, donors and inner games use seed "
            "streams. Held-out concept and exemplar splits also vary by seed.",
            "lexical": "Test groups are disjoint by seed allocation. Frames, candidates, donors "
            "and inner folds vary. Training sets may overlap.",
            "category": "Frames, candidates, donors and exemplar inner folds vary. Covering "
            "partitions follow seed position; random partitions follow seed value.",
        },
        "checks": {},
        "per_seed": [],
    }
    if c.lexical_folds:
        result["reading_notes"] += (
            " Lexical deranged donors occur among the candidates and do not estimate a floor."
            " Inner folds for keyword and intact maps do not enforce lexical separation."
        )
    if c.lexicon_size:
        result["reading_notes"] += (
            " The receiver categorises a transmitted exemplar identity. Root exclusion allows"
            " semantic neighbours. Lexicon and category fits differ in sample size."
        )
    if c.category_holdout:
        result["outcome_guide_held_out_categories"] = HELD_OUT_CATEGORY_GUIDE
        if c.smoke:
            result["reading_notes"] += (
                " Category-holdout smoke uses 12 x 4. In held-out-exemplar folds with a single "
                "test exemplar per category, the same-category donor uses a different training "
                "exemplar at the held-out template."
            )
    audit = result["checks"]
    count = 0

    def counted(*_args):
        nonlocal count
        count += 1

    partial = c.out + ".partial"
    save(partial, result, "x")
    try:
        hashes = {k: ridge.fingerprint(getattr(c, k)) for k in ("receiver", "sender")}
        result["tokenizer_sha256"] = hashes
        if len(set(hashes.values())) != 1:
            raise RuntimeError("Tokenizer fingerprints differ")
        ds = token_filter(c, stimuli or dataset(c), receiver, sender, audit)
        before_screen = len(ds.items)
        result["models"] = {
            name: vocab.model_metadata(model)
            for name, model in (("sender", sender), ("receiver", receiver))
        }
        with ExitStack() as stack:
            for backend in (receiver, sender):
                stack.callback(backend.model.register_forward_pre_hook(counted).remove)
            if ds.described:
                ds = prescreen(c, ds, receiver, audit)
            inventory = keyword_list(ds, receiver.tokenizer)
            if c.lexicon_size:
                result["lexicon"] = select_lexicon(receiver.tokenizer, c.lexicon_size, ds)
            plan = planned_forwards(c, ds, inventory, before_screen)
            result.update(
                planned_batched_forwards=plan,
                cluster_unit=ds.cluster,
                site_definitions={**ds.sites, **receiver_sites(ds)},
                frames=ds.frames,
                items=[asdict(i) for i in ds.items],
            )
            if c.lexical_folds:
                total_groups = len(lexical_groups(ds))
                tested = {
                    g for seed in c.seeds for g in lexical_group_indices(c, seed, total_groups)
                }
                result["untested_lexical_group_indices"] = sorted(set(range(total_groups)) - tested)
            save(partial, result)
            check_count(count, plan["prescreen"], "prescreen")
            x, y, identities, ranks, x_kw = capture_states(
                c, ds, receiver, sender, audit, inventory
            )
            if c.lexicon_size:
                lx, ly = capture_lexicon(
                    c, ds, receiver, sender, result["lexicon"]["entries"], identities
                )
            check_count(count, plan["prescreen"] + plan["capture"], "shared")
            stream = stack.enter_context(gzip.open(c.rows_out, "xt", encoding="utf-8"))
            prepared = {}
            jobs = []
            # Prepare every seed's blocking controls before calling either selector or ridge_fit.
            for seed in c.seeds:
                start = count
                stages = splits(ds, seed, c)
                report = {
                    "seed": seed,
                    "complete": False,
                    "regimes": {},
                    "planned_batched_forwards": plan["seeds"][str(seed)]["total"],
                }
                if c.lexical_folds:
                    total = len(lexical_groups(ds))
                    report.update(
                        lexical_group_indices=lexical_group_indices(c, seed, total),
                        lexical_groups_total=total,
                    )
                if c.category_folds == "covering":
                    partition = COVERING[c.seeds.index(seed) % 5]
                    kinds = list(dict.fromkeys(i.kind for i in ds.items))
                    report["category_partition"] = [[kinds[i] for i in g] for g in partition]
                    pairs = result.setdefault("category_pair_counts", {})
                    for i, first in enumerate(kinds):
                        for j in range(i + 1, len(kinds)):
                            pair = first + "/" + kinds[j]
                            pairs[pair] = pairs.get(pair, 0) + int(
                                any(i in group and j in group for group in partition)
                            )
                path = f"{c.out}.seed-{seed}.partial"
                save(path, report, "x")
                result["per_seed"].append(report)
                prepared[seed] = {}
                for ri, (regime, folds) in enumerate(stages.items()):
                    if c.regimes and regime not in c.regimes:
                        continue
                    stream_id = ri
                    if regime in LEXICAL_REGIMES:
                        stream_id = 5077
                    elif regime == "lexical_paraphrase":
                        stream_id = 6203
                    jobs.append((report, stream_id, regime))
                    games = []
                    section = {"folds": [], "checks": {}, "cells": []}
                    report["regimes"][regime] = section
                    for fi, split in enumerate(folds):
                        fold_start = count
                        checks = {}
                        fold_report = {"split": asdict(split), "checks": checks}
                        section["folds"].append(fold_report)
                        offset = 0
                        if regime == "paraphrase":
                            offset = 2 * fi
                        elif regime == "lexical_paraphrase":
                            offset = 2 * (fi % 2)
                        game = prepare(
                            c,
                            ds,
                            receiver,
                            sender,
                            split,
                            y,
                            ranks,
                            np.random.default_rng([seed, stream_id, fi]),
                            offset,
                            inventory,
                            checks,
                            regime,
                        )
                        if c.lexicon_size and regime == "held_out_categories":
                            idx = ridge.pair_indices(
                                split.test_names, split.test_templates, ds.width, receiver.device
                            )
                            for k, values in ly.items():
                                mean = (
                                    values.reshape(c.lexicon_size, ds.width, -1)[
                                        :, split.train_templates
                                    ]
                                    .double()
                                    .mean((0, 1))
                                )
                                for key, vec in (
                                    (f"lexicon_mean/{k}", mean.expand(len(idx), -1)),
                                    (f"identity_oracle/{k}", identities[k][idx]),
                                ):
                                    game.shared[key] = metrics(
                                        ridge.score_vectors(receiver, game.carriers, vec, k),
                                        game.rows,
                                    )
                        if not ds.described:
                            fold_report["same_category_donor_from_training"] = (
                                "same_category_donor" in game.source_donors
                            )
                        if game.span_diagnostics:
                            fold_report["controls"] = {
                                key: {
                                    **summary({key: game.shared[key]}, game.metadata)[key],
                                    **diagnostics,
                                }
                                for key, diagnostics in game.span_diagnostics.items()
                            }
                        if regime == "lexical_paraphrase":
                            fold_report.update(
                                train_count_by_type=dict(
                                    Counter(ds.items[n].kind for n in split.train_names)
                                ),
                                excluded_count=len(ds.items) - len(split.train_names),
                                content_overlap_histogram=dict(
                                    Counter(r["content_overlap"] for r in game.metadata)
                                ),
                            )
                        if regime in LEXICAL_REGIMES:
                            counts = Counter(ds.items[n].kind for n in split.train_names)
                            overlaps = Counter(r["content_overlap"] for r in game.metadata)
                            fold_report.update(
                                train_count_by_type={
                                    kind: counts[kind]
                                    for kind in dict.fromkeys(i.kind for i in ds.items)
                                },
                                zero_overlap_fraction=overlaps[0] / len(game.metadata),
                            )
                            count_key = (
                                "excluded_count" if regime == "lexical_clean" else "not_drawn_count"
                            )
                            fold_report[count_key] = (
                                len(ds.items) - len(split.test_names) - len(split.train_names)
                            )
                            if regime == "lexical_matched":
                                fold_report["content_overlap_histogram"] = dict(overlaps)
                                clean_game = prepared[seed]["lexical_clean"][1][fi]
                                if game.rows != clean_game.rows or game.donors != clean_game.donors:
                                    raise RuntimeError("Lexical paired test draws differ")
                        expected = plan["seeds"][str(seed)]["folds"][regime][fi]["controls"]
                        check_count(count - fold_start, expected, "prefit controls")
                        games.append(game)
                        write_rows(
                            stream,
                            {"seed": seed, "regime": regime, "fold": fi},
                            ds,
                            game,
                            game.shared,
                        )
                    gates(games, section["checks"])
                    meta = [r for g in games for r in g.metadata]
                    section["controls"] = summary(
                        {k: np.concatenate([g.shared[k] for g in games]) for k in games[0].shared},
                        meta,
                    )
                    if regime == "lexical_paraphrase":
                        zero = [i for i, row in enumerate(meta) if not row["content_overlap"]]
                        section["zero_overlap_only"] = summary(
                            {
                                k: np.concatenate([g.shared[k] for g in games])[zero]
                                for k in games[0].shared
                            },
                            [meta[i] for i in zero],
                        )
                    if ds.described:
                        description = np.concatenate([g.shared["description_text"] for g in games])
                        unused = [
                            i for i, row in enumerate(meta) if row["frame"] not in PRESCREEN_FRAMES
                        ]
                        ceiling = section["controls"]["description_text"]
                        ceiling["interpretation"] = "selected ceiling"
                        ceiling["outside_prescreen_frame_indices"] = sorted(
                            {meta[i]["frame"] for i in unused}
                        )
                        ceiling["outside_prescreen_frames"] = (
                            summary({"text": description[unused]}, [meta[i] for i in unused])[
                                "text"
                            ]
                            if unused
                            else "none exist among this regime's test framings"
                        )
                        section["controls"]["keyword_text"]["interpretation"] = (
                            "optimistic by construction"
                        )
                        if regime == "held_out_concepts" or regime in LEXICAL_REGIMES:
                            section["zero_overlap_fraction"] = sum(
                                r["content_overlap"] == 0 for r in meta
                            ) / len(meta)
                    prepared[seed][regime] = (folds, games)
                report["control_forwards"] = count - start
                save(path, report)
            # Run every seed's seen-description control immediately after the pre-fit gates.
            jobs.sort(key=lambda job: job[2] != "seen_descriptions")
            clean_scores = {}
            clean_concepts = {}
            for report, rng_regime, regime in jobs:
                seed = report["seed"]
                start = count
                folds, games = prepared[seed].pop(regime)
                section = report["regimes"][regime]
                inner = [
                    inner_games(
                        c,
                        ds,
                        split,
                        receiver,
                        np.random.default_rng([seed, rng_regime, fi, 1]),
                        regime,
                    )
                    for fi, split in enumerate(folds)
                ]
                meta = [r for g in games for r in g.metadata]
                keyword = c.keyword_baseline and regime in KEYWORD_REGIMES
                for site, layer, target in cells(c, ds, regime):
                    first = count
                    context = {"site": site, "sender_layer": layer, "target_layer": target}
                    fits = []
                    parts = defaultdict(list)
                    lexicon_predictions = {}
                    options = {}
                    if keyword:
                        options["x_kw"] = {
                            k: x_kw[(site, layer) if k == "last" else (k, site, layer)]
                            for k in c.keyword_words
                        }
                    if c.lexicon_size and regime == "held_out_categories":
                        options["lexicon"] = (lx[layer], ly[target], lexicon_predictions)
                    if regime == "lexical_paraphrase":
                        options["fitted_variant"] = True
                    for fi, (split, game, ig) in enumerate(zip(folds, games, inner, strict=True)):
                        scores, record = score_cell(
                            c,
                            ds,
                            receiver,
                            x[site, layer],
                            y[target],
                            identities.get(target),
                            split,
                            game,
                            ig,
                            target,
                            **options,
                        )
                        fits.append(record)
                        write_rows(
                            stream,
                            {"seed": seed, "regime": regime, "fold": fi, **context},
                            ds,
                            game,
                            scores,
                        )
                        for k, v in scores.items():
                            parts[k].append(v)
                    expected = sum(f["cell"] for f in plan["seeds"][str(seed)]["folds"][regime])
                    check_count(count - first, expected, "cell")
                    full = {k: np.concatenate(v) for k, v in parts.items()}
                    deranged = [full[f"deranged/{d}"] for d in range(4)]
                    full["deranged"] = np.mean(deranged, axis=0)
                    full["no_message"] = np.concatenate([g.shared["no_message"] for g in games])
                    cell = {
                        **context,
                        "rank": "full",
                        "fits": fits,
                        "conditions": summary(full, meta),
                        "paired": {},
                    }
                    # Preserve the published row-level mean and count the individual draws.
                    conditions = cell["conditions"]
                    aggregate = conditions["deranged"]
                    del aggregate["correct"]
                    aggregate.update(
                        n_draws=sum(conditions[f"deranged/{d}"]["n"] for d in range(4)),
                        correct_draws=sum(conditions[f"deranged/{d}"]["correct"] for d in range(4)),
                    )
                    baselines = ["deranged", "no_message"]
                    if "keyword_map" in full:
                        baselines.extend(("keyword_map", "keyword_state"))
                        baselines.extend(
                            k
                            for k in full
                            if k.startswith("keyword_map/")
                            or k in ("keyword_test_max", "keyword_inner_best")
                        )
                    if regime == "lexical_paraphrase":
                        mean_key = f"mean_only/{target}"
                        full[mean_key] = np.concatenate([g.shared[mean_key] for g in games])
                        baselines.extend(("shuffled_fit", mean_key))
                    for baseline in baselines:
                        delta = full["intact"][:, 1:] - full[baseline][:, 1:]
                        cell["paired"][baseline] = {
                            unit: cluster_contrast(delta, [r[key] for r in meta], unit)
                            for unit, key in [(ds.cluster, ds.cluster)]
                            + ([] if ds.described else [("category", "type")])
                        }
                    if "keyword_map/bag" in full:
                        cell["paired"]["bag_minus_last"] = cluster_contrast(
                            full["keyword_map/bag"][:, 1:] - full["keyword_map"][:, 1:],
                            [r["concept"] for r in meta],
                            "concept",
                        )
                    if "keyword_test_max" in conditions:
                        conditions["keyword_test_max"]["interpretation"] = (
                            "optimistic, selected on test rows"
                        )
                    key = (seed, site, layer, target)
                    if regime == "lexical_clean":
                        if c.lexical_paraphrase:
                            names = np.array([r["concept"] for r in meta])
                            clean_concepts[key] = {
                                n: full["intact"][names == n, 1:].mean(0) for n in set(names)
                            }
                        clean_scores[key] = (full["intact"][:, 1:], cell)
                    elif regime == "lexical_matched":
                        clean, clean_cell = clean_scores.pop(key)
                        clean_cell["paired"]["clean_minus_matched"] = {
                            "concept": cluster_contrast(
                                clean - full["intact"][:, 1:],
                                [r["concept"] for r in meta],
                                "concept",
                            )
                        }
                    if regime == "lexical_paraphrase":
                        zero = [i for i, row in enumerate(meta) if not row["content_overlap"]]
                        cell["zero_overlap_only"] = summary(
                            {k: v[zero] for k, v in full.items()}, [meta[i] for i in zero]
                        )
                        if key in clean_concepts:
                            names = np.array([r["concept"] for r in meta])
                            concepts = sorted(set(names))
                            delta = np.stack(
                                [
                                    full["intact"][names == n, 1:].mean(0) - clean_concepts[key][n]
                                    for n in concepts
                                ]
                            )
                            cell["paired"]["paraphrase_minus_clean"] = cluster_contrast(
                                delta, concepts, "concept"
                            )
                        cell["zero_overlap_paired"] = {
                            baseline: cluster_contrast(
                                full["intact"][zero, 1:] - full[baseline][zero, 1:],
                                [meta[i]["concept"] for i in zero],
                                "concept",
                            )
                            for baseline in baselines
                            if zero
                        }
                        cell["fitted_variant_threshold"] = 0.90
                    section["cells"].append(cell)
                    if regime == "seen_descriptions":
                        report["seen_positive_control_passed"] = (
                            cell["conditions"]["intact"]["accuracy"] >= 0.9
                        )
                actual = report.get("batched_forwards", report["control_forwards"]) + count - start
                report["batched_forwards"] = actual
                if prepared[seed]:
                    save(f"{c.out}.seed-{seed}.partial", report)
                    continue
                check_count(actual, plan["seeds"][str(seed)]["total"], "seed")
                report.update(complete=True, batched_forwards=actual)
                stream.write(json.dumps({"seed_complete": seed}) + "\n")
                stream.flush()
                save(f"{c.out}.seed-{seed}.partial", report)
                save(partial, result)
        check_count(count, plan["total"], "total")
        result.update(complete=True, batched_forwards=count)
        save(c.out, result, "x")
        return result
    except (Exception, KeyboardInterrupt) as exc:
        result.update(complete=False, error=str(exc), batched_forwards=count)
        save(partial, result)
        for report in result["per_seed"]:
            if not report["complete"]:
                save(f"{c.out}.seed-{report['seed']}.partial", report)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=GUIDE, required=True)
    for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out", "rows-out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--prescreen", type=float, default=0.75)
    parser.add_argument("--sender-layers", nargs="+")
    parser.add_argument("--target-layers", nargs="+", default=["0", "embed"])
    parser.add_argument("--game-alphas", type=float, nargs="+", default=ridge.GAME_ALPHAS)
    parser.add_argument("--category-holdout", action="store_true")
    parser.add_argument("--lexical-folds", type=int, default=0)
    parser.add_argument("--lexical-seed-count", type=int)
    parser.add_argument("--keyword-baseline", action="store_true")
    parser.add_argument("--keyword-words", nargs="+", choices=WORDS)
    parser.add_argument("--keyword-alphas", type=float, nargs="+")
    parser.add_argument("--sites", nargs="+")
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--lexical-paraphrase", action="store_true")
    parser.add_argument("--category-folds", choices=("random", "covering"), default="random")
    parser.add_argument("--lexicon-size", type=int, default=0)
    args = vars(parser.parse_args(argv))
    if args["keyword_words"] and not args["keyword_baseline"]:
        parser.error("--keyword-words requires --keyword-baseline")
    args["keyword_words"] = tuple(args["keyword_words"] or ("last",))
    for key in ("keyword_alphas", "regimes", "sites"):
        if args[key]:
            args[key] = tuple(args[key])
    args["seeds"] = tuple(args["seeds"] or (range(1) if args["smoke"] else range(5)))
    args["game_alphas"] = tuple(sorted(args["game_alphas"]))
    args["sender_layers"] = args["sender_layers"] or (
        ["11"] if args["smoke"] else ["11", "17", "21"]
    )
    for key in ("sender_layers", "target_layers"):
        args[key] = tuple(
            int(v) if v.isdecimal() else v for group in args[key] for v in group.split(",")
        )
    config = Config(**args)
    config.validate()
    return config


def main(argv=None):
    c = parse_args(argv)
    require_new(c)
    run_concept_bridge(
        c,
        HFBackend(c.receiver, c.receiver_rev, c.device),
        HFBackend(c.sender, c.sender_rev, c.device),
    )


if __name__ == "__main__":
    main()
