"""Offline checks for the concept and category protocols, including intercepted fits."""

import gzip
import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.latent_bridge_zo import concept_bridge as cb
from experiments.latent_bridge_zo import concept_data as data
from tests import test_latent_bridge_zo_ridge as toy


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fixture(tmp_path, task, *, new_regimes=False):
    c = toy.config(tmp_path, rows=True)
    config = cb.Config(
        task,
        c.receiver,
        c.sender,
        c.receiver_rev,
        c.sender_rev,
        c.out,
        c.rows_out,
        seeds=(0,),
        device="cpu",
        smoke=True,
        sender_layers=(11,),
    )
    names = list(cb.ridge.filter_names(toy.ToyTokenizer()))
    if task == "described" and new_regimes:
        # Select two distinct lexical cues per concept, with no related words
        # across concepts according to the actual overlap validator.
        cues = []
        for name in names[32:]:
            if not data.content_overlap(name, data.word_index(w.lower() for w in cues)):
                cues.append(name)
        assert len(cues) >= 64
        items = [
            cb.Item(w, f"type{i // 16}", w, ("the " + cues[2 * i], "a " + cues[2 * i + 1]))
            for i, w in enumerate(names[:32])
        ]
    elif task == "described":
        items = [
            cb.Item(
                w,
                f"type{i // 16}",
                w,
                ("carves the clue " + names[32 + i], "carving a hint " + names[64 + i]),
            )
            for i, w in enumerate(names[:32])
        ]
    elif new_regimes:
        items = [
            cb.Item(w, names[i // 4], names[i // 4], (w,))
            for i, w in enumerate(names[16:64])
        ]
    else:
        items = [cb.Item(w, names[i // 8], names[i // 8], (w,)) for i, w in enumerate(names[16:48])]
    ds = cb.Dataset(task, tuple(items), data.TEMPLATES[:8])

    def backend(is_sender):
        b = toy.ToyBackend(is_sender)
        tok = b.tokenizer
        words = re.findall(r"\w+|[^\w\s]", " ".join(ds.frames) + " a hint the clue category of")
        words += [s for item in items for s in (item.key, item.target, *item.sources)]
        for word in re.findall(r"\w+|[^\w\s]", " ".join(words)):
            for form in (word, word.lower(), word.upper(), word.title()):
                for token in (form, " " + form):
                    if token not in tok.vocab:
                        tok.vocab[token] = len(tok.tokens)
                        tok.tokens.append(token)
        b.model = toy.ToyModel(tok, is_sender).eval().requires_grad_(False)
        b.blocks = list(b.model.blocks)
        b.model.model = SimpleNamespace(norm=torch.nn.Identity())
        with torch.no_grad():
            for item in items:
                if not is_sender and not ds.described:
                    continue
                for word in item.sources:
                    src = tok.vocab[" " + word.split()[-1]]
                    dst = tok.vocab[" " + item.target]
                    b.model.embedding.weight[src].copy_(b.model.embedding.weight[dst])
                    if ds.described and new_regimes:
                        lower = tok.vocab[" " + word.split()[-1].lower()]
                        b.model.embedding.weight[lower].copy_(b.model.embedding.weight[dst])
        return b

    return config, ds, backend(False), backend(True)


def test_lists_and_invalid_mutations():
    data.validate()
    assert len(data.CONCEPTS) == 200 and len(data.CATEGORIES) >= 14
    assert {len(v) for v in data.CATEGORIES.values()} == {20}


@pytest.mark.parametrize(
    ("category", "first_twelve"),
    [
        ("bird", "duck eagle pigeon crow goose chicken turkey hawk dove robin owl hen"),
        (
            "fruit",
            "apple banana strawberry grape lemon peach pear cherry mango plum pineapple coconut",
        ),
        (
            "garment",
            "coat jacket dress skirt sweater jeans trousers scarf vest blouse gown cloak",
        ),
        (
            "sport",
            "football soccer tennis basketball hockey baseball golf rugby "
            "volleyball boxing swimming skiing",
        ),
        (
            "metal",
            "gold silver copper iron aluminum steel zinc nickel brass platinum manganese titanium",
        ),
        (
            "emotion",
            "joy fear anger sadness love grief shame pride disgust envy delight jealousy",
        ),
        ("beverage", "coffee tea beer wine soda espresso cider vodka rum whiskey gin cola"),
    ],
)
def test_reference_exemplar_order(category, first_twelve):
    assert data.CATEGORIES[category][:12] == tuple(first_twelve.split())


def alter_target(target, *, first=None, second=None, rename=None):
    return [
        (k, rename or w, a if first is None else first, b if second is None else second)
        if w == target
        else (k, w, a, b)
        for k, w, a, b in data.CONCEPTS
    ]


@pytest.mark.parametrize(
    ("cue", "family"),
    [
        ("mechanized", "mechanic"),
        ("baked", "baker"),
        ("cash", "cashier"),
        ("apples", "apple"),
        ("robes", "robe"),
        ("trumpets", "trumpet"),
        ("birds", "bird"),
        ("curds", "curd"),
        ("domesticated", "domestic"),
        ("woolly", "wool"),
        ("sweeten", "sweet"),
        ("librarians", "library"),
        ("farmers", "farm"),
        ("armies", "armed"),
        ("surgical", "surgeon"),
        ("Greeks", "Greece"),
        ("winery", "vineyard"),
        ("knives", "knife"),
        ("wolves", "wolf"),
        ("wives", "wife"),
        ("shelves", "shelf"),
        ("geese", "goose"),
        ("mice", "mouse"),
    ],
)
def test_reviewed_stems(cue, family):
    assert data.stem(cue) == data.stem(family)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"first": "mechanized movement"}, "Vocabulary leak"),
        ({"first": "baked fresh goods"}, "Vocabulary leak"),
        ({"first": "sorts fallen apples"}, "Vocabulary leak"),
        ({"first": "moves like birds"}, "Vocabulary leak"),
        ({"first": "among blackbirds"}, "Vocabulary leak"),
        ({"first": "domestic duties", "second": "domesticated creatures"}, "Shared content"),
        ({"first": "someone behind machinery"}, "receiver filler"),
        ({"first": "of the"}, "Empty content"),
        ({"first": data.CONCEPTS[1][2]}, "Duplicate description"),
        ({"first": "a skilled hand"}, "Article imbalance"),
        ({"first": "underneath " * 80}, "Length imbalance"),
        ({"rename": "baked"}, "Shared vocabulary stem"),
        ({"rename": "Mechanic"}, "lowercase"),
        ({"rename": "pliers"}, "plural target"),
        ({"rename": "ham"}, "prefix conflict"),
        ({"first": "binds surgical wounds"}, "Vocabulary leak"),
        ({"first": "tests photographic exposure"}, "Vocabulary leak"),
        ({"first": "runs thick", "second": "starts thickening"}, "Shared content"),
        ({"first": "scans fingerprints", "second": "covers fingers"}, "Shared content"),
    ],
)
def test_description_validator_mutations(changes, error):
    with pytest.raises(ValueError, match=error):
        data.validate(alter_target("mechanic", **changes))


@pytest.mark.parametrize(
    ("word", "unrelated"), [("corner", "corn"), ("copper", "cop"), ("matter", "mat")]
)
def test_false_agent_suffix(word, unrelated):
    assert data.stem(word) == data.stem(word + "s") != data.stem(unrelated)


def test_overlap_counts_distinct_stems_and_respects_prefix_exceptions():
    index = data.word_index(["carved", "fingerprints", "million", "compass"])
    assert data.content_overlap("carves while carving with fingers", index) == 2
    assert data.content_overlap("milling with companions", index) == 0


def test_opening_mutations():
    for variants, error in [
        ((0, 0, 0), "Variant opening imbalance"),
        ((0, 1, 0), "Type-specific opening"),
    ]:
        rows = list(data.CONCEPTS)
        for i, variant in enumerate(variants):
            kind, target, *phrases = rows[i]
            phrases[variant] = "usually " + phrases[variant]
            rows[i] = (kind, target, *phrases)
        with pytest.raises(ValueError, match=error):
            data.validate(rows)


@pytest.mark.parametrize(
    ("target", "token"),
    [
        ("mop", "pail"),
        ("almond", "biscuits"),
        ("carrot", "coleslaw"),
        ("sugar", "cane"),
        ("yogurt", "cucumber"),
        ("cream", "cane"),
    ],
)
def test_other_target_associate(target, token):
    with pytest.raises(ValueError, match=f"Forbidden associate: {target}: {token}"):
        data.validate(alter_target(target, second=f"pairs with {token}"))


def test_inventory_and_associate_mutations():
    with pytest.raises(ValueError, match="Forbidden associate"):
        data.validate(alter_target("llama", first="resembles an alpaca from a distance"))
    with pytest.raises(ValueError, match="Unbalanced concept types"):
        data.validate(data.CONCEPTS[1:])
    with pytest.raises(ValueError, match="Concentrated opening"):
        data.validate(
            [
                (k, w, "usually " + a if i < 11 else a, b)
                for i, (k, w, a, b) in enumerate(data.CONCEPTS)
            ]
        )
    for key, word, error in [
        ("fruit", "bakers", "Shared vocabulary stem"),
        ("fruit", "Apple", "lowercase"),
        ("fruit", "oranges", "Shared vocabulary stem"),
        ("fruit", "disks", "Shared vocabulary stem"),
        ("fruit", "blackbird", "Embedded vocabulary"),
        ("fruit", "starfruit", "Category substring"),
        ("fruit", "magnetite", "Shared vocabulary stem"),
        ("fruit", "two words", "Expected a single lowercase word"),
    ]:
        cats = dict(data.CATEGORIES)
        cats[key] = (word, *cats[key][1:])
        with pytest.raises(ValueError, match=error):
            data.validate(categories=cats)
    caps = dict(data.CATEGORIES)
    caps["Fruit"] = caps.pop("fruit")
    with pytest.raises(ValueError, match="lowercase"):
        data.validate(categories=caps)
    for cats in [dict(list(data.CATEGORIES.items())[:13]), {**data.CATEGORIES, "fruit": ()}]:
        with pytest.raises(ValueError, match="Category inventory size"):
            data.validate(categories=cats)


@pytest.mark.parametrize("task", ["described", "category"])
def test_complete(tmp_path, task, monkeypatch):
    c, ds, r, s = fixture(tmp_path, task)
    draws = []
    prepare = cb.prepare
    inner = cb.inner_games
    game_rows = cb.game_rows

    def record_rows(*args):
        rows = game_rows(*args)
        draws.append(rows.copy())
        return rows

    def record_game(*args):
        game = prepare(*args)
        draws.append((args[4], game.rows, game.donors, game.shuffle))
        return game

    def record_inner(*args):
        games = inner(*args)
        draws.append([(g.train.tolist(), g.valid.tolist(), g.rows) for g in games])
        return games

    monkeypatch.setattr(cb, "game_rows", record_rows)
    monkeypatch.setattr(cb, "prepare", record_game)
    monkeypatch.setattr(cb, "inner_games", record_inner)
    result = cb.run_concept_bridge(c, r, s, ds)
    assert result["complete"] and json.loads(Path(c.out).read_text())["complete"]
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
    assert result["batched_forwards"] == r.model.calls + s.model.calls
    assert result["batched_forwards"] == (644 if ds.described else 424)
    assert result["game_alpha_grid"] == result["config"]["game_alphas"] == cb.ridge.GAME_ALPHAS
    samples = result["checks"]["site_tokens"]
    assert len({r["item"] for r in samples}) == 5
    assert {r["template"] // ds.variants for r in samples} == {0, 1, 2}
    assert all(r["decoded_span"].strip() for r in samples)
    if ds.described:
        sites = result["checks"]["last_content_word_site"]
        assert set(sites) == {i.key for i in ds.items}
        assert all(len(flags) == ds.width and all(flags.values()) for flags in sites.values())
    assert "seed_ranges" not in result
    report = result["per_seed"][0]
    for regime, v in report["regimes"].items():
        if ds.described:
            ceiling = v["controls"]["description_text"]
            assert ceiling["interpretation"] == "selected ceiling"
            assert all(i >= 4 for i in ceiling["outside_prescreen_frame_indices"])
            assert v["controls"]["keyword_text"]["interpretation"] == "optimistic by construction"
        if regime == "seen_descriptions":
            assert len(v["cells"]) == 1
        for cell in v["cells"]:
            conditions = cell["conditions"]
            aggregate = conditions["deranged"]
            assert aggregate["n"] == conditions["intact"]["n"]
            assert aggregate["n_draws"] == 4 * conditions["intact"]["n"]
            assert "correct" not in aggregate
            for d in range(4):
                draw = conditions[f"deranged/{d}"]
                assert type(draw["n"]) is int and draw["n"] == aggregate["n"]
                assert type(draw["correct"]) is int
            assert aggregate["correct_draws"] == sum(
                conditions[f"deranged/{d}"]["correct"] for d in range(4)
            )
            assert aggregate["accuracy"] == aggregate["correct_draws"] / aggregate["n_draws"]
            assert "keyword_map" not in cell["conditions"]
            assert "keyword_state" not in cell["conditions"]
            for key in ("no_message", "deranged"):
                p = cell["paired"][key]
                assert p[ds.cluster]["n_clusters"] == len(ds.items)
                if task == "category":
                    assert p["category"]["n_clusters"] == 4
                    if regime == "seen_exemplars":
                        assert (
                            cell["conditions"]["intact"]["accuracy"]
                            > (cell["conditions"]["identity_bridge"]["accuracy"])
                        )
                assert set(cell["conditions"][key]["accuracy_by_correct_label"]) == set("ABCD")
    with gzip.open(c.rows_out, "rt") as stream:
        lines = list(map(json.loads, stream))
    assert lines[-1] == {"seed_complete": 0}
    assert all(ds.cluster in line for line in lines[:-1])
    if task == "described":
        assert isinstance(report["seen_positive_control_passed"], bool)
        types = {item.key: item.kind for item in ds.items}
        assert len(set(types.values())) == 2
        held = [line for line in lines[:-1] if line["regime"] == "held_out_concepts"]
        fraction = sum(line["content_overlap"] == 0 for line in held) / len(held)
        assert report["regimes"]["held_out_concepts"]["zero_overlap_fraction"] == fraction
        scored = [line for line in lines[:-1] if "intact" in line["scores"]]
        assert any(
            types[donor] != types[line["concept"]]
            for line in scored
            for condition, donor in line["donors"].items()
            if condition.startswith("deranged/")
        )
        for line in scored:
            assert types[line["donors"]["same_type_deranged"]] == types[line["concept"]]
            assert line["donor_types"]["same_type_deranged"] == line["type"]
            assert line["donors"]["same_type_deranged"] != line["concept"]
        assert all(line["lens_rank"] and line["variant"] in "ab" for line in lines[:-1])
    else:
        for line in lines[:-1]:
            if "intact" in line["scores"]:
                types = {i.key: i.kind for i in ds.items}
                assert types[line["donors"]["same_category_donor"]] == line["type"]
                assert all(
                    types[d] != line["type"]
                    for k, d in line["donors"].items()
                    if k.startswith("deranged")
                )
    with pytest.raises(FileExistsError):
        cb.run_concept_bridge(c, r, s, ds)

    original_draws = draws.copy()
    draws.clear()
    extended_path = tmp_path / "extended"
    extended_path.mkdir()
    extended, extended_ds, r, s = fixture(extended_path, task)
    extended = replace(extended, game_alphas=toy.EXTENDED_GAME_ALPHAS)
    expanded = cb.run_concept_bridge(extended, r, s, extended_ds)
    assert expanded["complete"]
    assert draws == original_draws
    assert expanded["game_alpha_grid"] == expanded["config"]["game_alphas"] == extended.game_alphas
    # Three inner batches per fold; T1 has 1 seen, 4 x 4 held and 2 x 4 paraphrase cells.
    # T2 has 2 seen and 4 x 2 held cells, each with a separate identity selection.
    extra = 2 * (3 * (1 + 4 * 4 + 2 * 4) if ds.described else 3 * (2 + 4 * 2) * 2)
    assert expanded["batched_forwards"] == r.model.calls + s.model.calls
    assert expanded["batched_forwards"] == expanded["planned_batched_forwards"]["total"]
    assert expanded["batched_forwards"] == result["batched_forwards"] + extra
    old_plan = result["planned_batched_forwards"]
    new_plan = expanded["planned_batched_forwards"]
    assert new_plan["prescreen"] == old_plan["prescreen"]
    assert new_plan["capture"] == old_plan["capture"]
    assert new_plan["seeds"]["0"]["total"] == old_plan["seeds"]["0"]["total"] + extra
    for section in expanded["per_seed"][0]["regimes"].values():
        for cell in section["cells"]:
            for fit in cell["fits"]:
                for key in ("game",) if ds.described else ("game", "identity_game"):
                    criterion = fit[key]
                    assert set(criterion["inner_criterion_by_alpha"]) == set(
                        map(str, extended.game_alphas)
                    )
                    assert criterion["lambda_at_grid_edge"] == (
                        criterion["alpha"] in (0.001, 100.0)
                    )


def test_receiver_only_screen(tmp_path):
    c, ds, r, s = fixture(tmp_path, "described")
    audit = {}
    assert cb.prescreen(c, ds, r, audit) == ds
    assert r.model.calls == 4 and s.model.calls == 0
    assert all(scores == {"a": 1, "b": 1} for scores in audit["prescreen_scores"].values())
    with torch.no_grad():
        r.model.embedding.weight[
            r.tokenizer.vocab[" " + ds.items[0].sources[0].split()[-1]]
        ].zero_()
    with pytest.raises(RuntimeError, match="minima"):
        cb.prescreen(c, ds, r, audit)
    assert list(audit["dropped"]) == [ds.items[0].key]


@pytest.mark.parametrize("failure", ["good", "bad"])
def test_blocking_before_fit(tmp_path, monkeypatch, failure):
    c, ds, r, s = fixture(tmp_path, "category")
    c = replace(c, seeds=(0, 1))
    monkeypatch.setattr(cb.ridge, "select_game_lambda", lambda *args: pytest.fail("early fit"))
    if failure == "bad":
        actual = cb.vocab.receiver_forward

        def wrong_position(backend, batch, vector=None):
            if (
                vector is not None
                and (
                    batch.ids[batch.rows, batch.slots] != backend.tokenizer.vocab[" someone"]
                ).all()
            ):
                batch = replace(batch, slots=batch.slots + 1)
            return actual(backend, batch, vector)

        monkeypatch.setattr(cb.vocab, "receiver_forward", wrong_position)
        error = "Shifted name"
    else:
        original = cb.gates
        calls = []

        def broken(games, checks):
            calls.append(None)
            if len(calls) == 3:  # First regime of the second seed.
                for g in games:
                    g.shared["native/0"][:, 1] = 0
            return original(games, checks)

        monkeypatch.setattr(cb, "gates", broken)
        error = "Blocking native"
    with pytest.raises(RuntimeError, match=error):
        cb.run_concept_bridge(c, r, s, ds)
    assert not json.loads(Path(c.out + ".partial").read_text())["complete"]
    assert not Path(c.out).exists()


@pytest.mark.parametrize(
    ("task", "regime"),
    [
        ("category", "held_out_exemplars"),
        ("described", "held_out_concepts"),
        ("described", "paraphrase"),
    ],
)
def test_fit_and_game_ignore_excluded_states(tmp_path, monkeypatch, task, regime):
    c, ds, r, _ = fixture(tmp_path, task)
    split = cb.splits(ds, 4)[regime][0]
    rng = np.random.default_rng(42)
    games = cb.inner_games(c, ds, split, r, rng)
    smooth = torch.tensor([1.0, 0.3, -0.7, 0.5])
    monkeypatch.setattr(
        cb.ridge,
        "score_vectors",
        lambda b, carriers, v, k: v.double().sum(1, keepdim=True).tanh() * smooth,
    )
    n = len(ds.items) * ds.width
    x = torch.tensor(rng.normal(size=(n, 4)))
    y = torch.tensor(rng.normal(size=(n, 3)))
    perm = ds.donor_maps(split.train_names, rng)[0]
    if regime == "paraphrase":
        excluded = {i for i in range(n) if i % 2 == split.test_templates[0] % 2}
    else:
        excluded = {i for i in range(n) if i // ds.width in split.test_names}
    for g in games:
        assert excluded.isdisjoint(g.valid.tolist() + g.train.tolist())
        assert [row.item * ds.width + row.template for row in g.rows] == g.valid.tolist()
        if regime != "paraphrase":
            assert all(
                set(row.candidates) <= {ds.items[i].target for i in split.train_names}
                for row in g.rows
            )

    def run(x, y):
        return cb.fit(c, ds, r, split, games, x, y, "embed", perm)

    model, report = run(x, y)
    assert np.ptp(list(report["game"]["inner_criterion_by_alpha"].values())) > 1e-8
    changed_x, changed_y = x.clone(), y.clone()
    changed_x[list(excluded)] += 42
    changed_y[list(excluded)] -= 75
    changed, selected = run(changed_x, changed_y)
    assert report == selected
    for attr in ("weight", "b", "x_mean"):
        assert torch.equal(getattr(model, attr), getattr(changed, attr))
    poisoned = games[0].valid.clone()
    poisoned[0] = min(excluded)
    games[0] = replace(games[0], valid=poisoned)
    with pytest.raises(RuntimeError, match="escaped"):
        run(x, y)


def test_token_failure_precedes_forward(tmp_path):
    c, ds, r, s = fixture(tmp_path, "described")
    item = ds.items[0]
    # The unspaced target spelling at the start of the clue is also forbidden.
    bad = replace(item, sources=(item.target + " clue", item.sources[1]))
    with pytest.raises(RuntimeError, match="minima"):
        cb.run_concept_bridge(c, r, s, replace(ds, items=(bad, *ds.items[1:])))
    assert r.model.calls == s.model.calls == 0
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert partial["checks"]["token_rejected"] == [item.key]


def test_seen_accuracy_recorded_before_other_fits(tmp_path, monkeypatch):
    c, ds, r, s = fixture(tmp_path, "described")
    c = replace(c, seeds=(2, 1))
    original = cb.score_cell
    seen = []

    def damaged(*args):
        split = args[-4]
        scores, fits = original(*args)
        if len(seen) < 2:
            assert split.train_names == split.test_names
            assert len(split.test_templates) == 4 and args[-1] == "embed"
            scores["intact"][:, 1] = len(seen)
            seen.append(True)
        return scores, fits

    monkeypatch.setattr(cb, "score_cell", damaged)
    result = cb.run_concept_bridge(c, r, s, ds)
    assert [r["seen_positive_control_passed"] for r in result["per_seed"]] == [False, True]


def test_cell_count_still_blocks(tmp_path, monkeypatch):
    c, ds, r, s = fixture(tmp_path, "described")
    original = cb.score_cell

    def miscounted(*args):
        cb.vocab.receiver_forward(r, args[-3].carriers[0])
        return original(*args)

    monkeypatch.setattr(cb, "score_cell", miscounted)
    with pytest.raises(RuntimeError, match="cell batched forward count"):
        cb.run_concept_bridge(c, r, s, ds)
    assert not Path(c.out).exists()


@pytest.mark.parametrize("regime", ["held_out_concepts", "paraphrase"])
def test_prepare_uses_outer_training_product(tmp_path, monkeypatch, regime):
    c, ds, receiver, sender = fixture(tmp_path, "described")
    split = cb.splits(ds, 4)[regime][0]
    # Give every source row an identifiable value. Poison every excluded row.
    n = len(ds.items) * ds.width
    train = cb.ridge.pair_indices(split.train_names, split.train_templates, ds.width, "cpu")
    values = torch.arange(n, dtype=torch.float64).reshape(-1, 1)
    outside = torch.ones(n, dtype=torch.bool)
    outside[train] = False
    values[outside] += n
    scored = []

    def inspect_vectors(backend, carriers, vectors, layer):
        scored.append(vectors.clone())
        return torch.zeros(len(vectors), 4)

    monkeypatch.setattr(cb.ridge, "score_vectors", inspect_vectors)
    with torch.no_grad():
        game = cb.prepare(
            c,
            ds,
            receiver,
            sender,
            split,
            {0: values},
            {},
            np.random.default_rng(42),
            0,
            cb.keyword_list(ds, receiver.tokenizer),
            {},
        )
    native, mean = scored
    assert (native >= n).all()
    assert torch.equal(mean, values[train].mean(0).expand_as(mean))
    assert set(game.shuffle) == set(game.shuffle.values()) == set(split.train_names)
    assert all(i != donor for i, donor in game.shuffle.items())

    training_words = {
        w
        for i in split.train_names
        for t in split.train_templates
        for w in data.content(ds.source(i, t))
    }
    training_stems = set(map(data.stem, training_words))
    training_prefixes = {w[:5] for w in training_words if len(w) >= 5}
    for row in game.metadata:
        words = data.content(row["source"])
        assert set(words) - training_words
        matched = {
            data.stem(w)
            for w in words
            if data.stem(w) in training_stems or w[:5] in training_prefixes
        }
        assert row["content_overlap"] == len(matched)
        if regime == "paraphrase":
            assert "carv" in matched and not {"carving", "carves"} <= training_words

    # Intercept the shuffled targets of the actual outer fit using prepare's mapping.
    fitted = []
    original = cb.ridge.ridge_fit

    def inspect_fit(x, y, penalty):
        fitted.append(y.clone())
        return original(x, y, penalty)

    monkeypatch.setattr(cb.ridge, "ridge_fit", inspect_fit)
    inner = cb.inner_games(c, ds, split, receiver, np.random.default_rng(123))
    cb.fit(c, ds, receiver, split, inner, values, values, "embed", game.shuffle)
    shuffled = [
        game.shuffle[i] * ds.width + t for i in split.train_names for t in split.train_templates
    ]
    assert torch.equal(fitted[-1][:, 1:], values[shuffled])
    assert (fitted[-1] < n).all()


def test_site_audit_split_word_trailing_filler_and_five_types(tmp_path, monkeypatch):
    c, category, receiver, sender = fixture(tmp_path, "category")
    items = tuple(
        cb.Item(item.key, str(i // 4), item.key, ("the hintclue", "a hint the"))
        for i, item in enumerate(category.items[:20])
    )
    ds = cb.Dataset("described", items, data.TEMPLATES[:3])
    tok = sender.tokenizer
    # Make the single word hintclue span the existing tokens " hint" and "clue".
    # Register only a lookup placeholder; the model sees the split IDs.
    tok.vocab[" hintclue"] = len(tok.tokens)
    tok.tokens.append(" hintclue")
    original = type(tok).__call__

    def tokenize(self, text, **kwargs):
        result = original(self, text, **kwargs)
        if self is tok and "hintclue" in text:
            j = result["input_ids"].index(tok.vocab[" hintclue"])
            left, right = result["offset_mapping"][j]
            result["input_ids"][j : j + 1] = [tok.vocab[" hint"], tok.vocab["clue"]]
            result["offset_mapping"][j : j + 1] = [(left, right - 4), (right - 4, right)]
        return result

    monkeypatch.setattr(type(tok), "__call__", tokenize)
    audit = {}
    cb.capture_states(c, ds, receiver, sender, audit)
    samples = audit["site_tokens"]
    assert {(r["type"], r["template"] // 2) for r in samples} == {
        (str(k), frame) for k in range(5) for frame in range(3)
    }
    for row in samples:
        a = row["template"] % 2 == 0
        assert row["decoded_span"].strip() == ("the hintclue" if a else "a hint the")
        assert row["sites"]["description_last_token"]["decoded"].strip() == ("clue" if a else "the")
    assert all(
        flags == {str(j): j % 2 == 0 for j in range(ds.width)}
        for flags in audit["last_content_word_site"].values()
    )


def test_identity_bridge_applies_its_own_game_penalty(tmp_path, monkeypatch):
    c, ds, r, _ = fixture(tmp_path, "category")
    c = replace(c, game_alphas=toy.EXTENDED_GAME_ALPHAS)
    split = cb.splits(ds, 0)["held_out_exemplars"][0]
    rng = np.random.default_rng(42)
    inner = cb.inner_games(c, ds, split, r, rng)
    rows = cb.game_rows(ds, split.test_names, split.test_templates, rng)
    game = cb.Game(rows, [], {}, [], {}, ds.donor_maps(split.train_names, rng)[0])
    x, y, identity = (
        torch.tensor(rng.normal(size=(len(ds.items) * ds.width, 3))) for _ in range(3)
    )
    fitted = []
    fit = cb.ridge.ridge_fit

    def select(backend, states, targets, outer, width, games, game_alphas):
        assert outer is split and games is inner
        assert game_alphas == c.game_alphas
        assert targets["embed"] is (identity if fitted else y)
        return {"embed": {"lambda": 37.0 if fitted else 2.0}}

    def record_fit(states, targets, penalty):
        fitted.append((targets, penalty))
        return fit(states, targets, penalty)

    monkeypatch.setattr(cb.ridge, "select_game_lambda", select)
    monkeypatch.setattr(cb.ridge, "select_lambda", lambda *args: {"embed": {}})
    monkeypatch.setattr(cb.ridge, "ridge_fit", record_fit)
    monkeypatch.setattr(cb.ridge, "score_vectors", lambda *args: torch.zeros(len(rows), 4))
    _, record = cb.score_cell(c, ds, r, x, y, identity, split, game, inner, "embed")
    train = cb.ridge.pair_indices(split.train_names, split.train_templates, ds.width, "cpu")
    assert torch.equal(fitted[1][0], identity[train])
    assert [penalty for _, penalty in fitted] == [2.0, 37.0]
    assert record["identity_game"]["lambda"] == 37.0


class PlanningTokenizer:
    """Assign one ID per complete word spelling to pin an offline planning scenario."""

    def __init__(self):
        self.vocab = {}
        self.tokens = []

    def get_vocab(self):
        return self.vocab

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        words = re.findall(r" ?\w+|[^\w\s]", text)
        for word in words:
            if word not in self.vocab:
                self.vocab[word] = len(self.tokens)
                self.tokens.append(word)
        return [self.vocab[word] for word in words]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)


def planning_digest(module, task, smoke):
    c = module.Config(
        task, "r", "s", "0" * 40, "1" * 40, "result", "rows", smoke=smoke,
        seeds=tuple(range(5)), sender_layers=(11,) if smoke else (11, 17, 21),
    )
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    ds = module.token_filter(c, module.dataset(c), backend, backend, {})
    payload = {
        "dataset": asdict(ds),
        "splits": [
            [(regime, [asdict(split) for split in folds])
             for regime, folds in module.splits(ds, seed).items()]
            for seed in c.seeds
        ],
        "plan": module.planned_forwards(c, ds, module.keyword_list(ds, backend.tokenizer),
                                        len(ds.items)),
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


# Computed by importing the 51aa5e1 package extracted with git show in a
# temporary directory, using the PlanningTokenizer above and seeds 0 through 4.
@pytest.mark.parametrize(
    ("task", "smoke", "expected"),
    [
        ("category", False, "75a455f9a4eea3297755b90b2d4e57c133a25827862f0378efd5d74e6fa35cb0"),
        ("category", True, "b377173c5ee7adf65ba02321a9d80908fa784f17c06f06221175364b74568493"),
        ("described", False, "0a9dee6fcb48269bce9d7a65c9462f5a5364e1e49f7bb88ceb673cb617581716"),
        ("described", True, "8c76918c34f823221947f2700e460aeb717ba0fde27290929a373095520e59d8"),
    ],
)
def test_default_planning_golden(task, smoke, expected):
    assert planning_digest(cb, task, smoke) == expected


@pytest.mark.parametrize(
    ("task", "smoke", "n", "per_seed", "total", "extended_total"),
    [
        ("described", False, 200, [10398, 10399, 10399, 10399, 10398], 52243, 69073),
        ("described", True, 80, [1416], 1486, 1804),
        ("category", False, 144, [5136] * 5, 25788, 35268),
        ("category", True, 32, [408], 424, 544),
    ],
)
def test_reference_forward_budgets(task, smoke, n, per_seed, total, extended_total):
    args = [
        "--task",
        task,
        "--receiver",
        "r",
        "--sender",
        "s",
        "--out",
        "result",
        "--rows-out",
        "rows",
        "--receiver-rev",
        "0" * 40,
        "--sender-rev",
        "1" * 40,
    ]
    c = cb.parse_args(args + (["--smoke"] if smoke else []))
    assert c.game_alphas == cb.ridge.GAME_ALPHAS
    assert cb.parse_args(args + ["--game-alphas", "10", "0.01", "1"]).game_alphas == (
        0.01, 1.0, 10.0,
    )
    for grid, error in (
        (["0"], "positive"), (["-1"], "positive"), (["nan"], "finite"),
        (["inf"], "finite"), (["1", "1.0"], "Duplicate"),
    ):
        with pytest.raises(ValueError, match=error):
            cb.parse_args(args + ["--game-alphas", *grid])
    with pytest.raises(SystemExit):
        cb.parse_args(args + ["--game-alphas"])
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    ds = cb.token_filter(c, cb.dataset(c), backend, backend, {})
    assert len(ds.items) == n
    plan = cb.planned_forwards(c, ds, cb.keyword_list(ds, backend.tokenizer), n)
    assert [s["total"] for s in plan["seeds"].values()] == per_seed
    assert plan["total"] == total
    if task == "category":
        added = sum(
            len(cb.cells(c, ds, regime)) * sum(f["identity_selection"] for f in folds)
            for seed in plan["seeds"].values()
            for regime, folds in seed["folds"].items()
        )
        assert added == (120 if smoke else 9480)
    elif smoke:
        assert len({item.kind for item in ds.items}) == 2
    extended = replace(c, game_alphas=toy.EXTENDED_GAME_ALPHAS)
    expanded = cb.planned_forwards(extended, ds, cb.keyword_list(ds, backend.tokenizer), n)
    assert expanded["total"] == extended_total
    assert expanded["prescreen"] == plan["prescreen"]
    assert expanded["capture"] == plan["capture"]
    for seed in c.seeds:
        extra = 0
        for regime, folds in cb.splits(ds, seed).items():
            old_folds = plan["seeds"][str(seed)]["folds"][regime]
            new_folds = expanded["seeds"][str(seed)]["folds"][regime]
            for split, old, new in zip(folds, old_folds, new_folds, strict=True):
                inner = sum(
                    (len(names) * len(templates) + c.batch_size - 1) // c.batch_size
                    for _, _, names, templates in cb.ridge.inner_partitions(split)
                )
                identity_extra = 0 if ds.described else 2 * inner
                assert new == {
                    **old,
                    "cell": old["cell"] + 2 * inner + identity_extra,
                    "identity_selection": old["identity_selection"] + identity_extra,
                }
                extra += len(cb.cells(c, ds, regime)) * (2 * inner + identity_extra)
        assert expanded["seeds"][str(seed)]["total"] == plan["seeds"][str(seed)]["total"] + extra


@pytest.mark.parametrize("task", ["category", "described"])
def test_default_draws_unchanged(tmp_path, task):
    c, ds, r, s = fixture(tmp_path, task, new_regimes=True)
    options = dict(category_holdout=True) if task == "category" else dict(
        lexical_folds=9, keyword_baseline=True
    )
    full = replace(c, smoke=False, seeds=tuple(range(5)))
    enabled = replace(full, **options)
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    inventory_ds = cb.token_filter(full, cb.dataset(full), backend, backend, {})
    for seed in full.seeds:
        original = cb.splits(inventory_ds, seed, full)
        extended = cb.splits(inventory_ds, seed, enabled)
        assert list(extended)[:len(original)] == list(original)
        assert {k: extended[k] for k in original} == original

    inventory = cb.keyword_list(ds, r.tokenizer)
    with torch.no_grad():
        _, y, _, ranks, _ = cb.capture_states(c, ds, r, s, {}, inventory)

        def draws(config):
            records = []
            original = cb.splits(ds, 0)
            for ri, (regime, folds) in enumerate(cb.splits(ds, 0, config).items()):
                if regime not in original:
                    continue
                for fi, split in enumerate(folds):
                    game = cb.prepare(
                        config, ds, r, s, split, y, ranks,
                        np.random.default_rng([0, ri, fi]),
                        2 * fi if regime == "paraphrase" else 0, inventory, {}, regime,
                    )
                    inner = cb.inner_games(
                        config, ds, split, r, np.random.default_rng([0, ri, fi, 1]), regime
                    )
                    records.append((
                        split, game.rows, game.donors, game.shuffle, game.source_donors,
                        [(g.train.tolist(), g.valid.tolist(), g.rows) for g in inner],
                    ))
            return records

        assert draws(c) == draws(replace(c, **options))


def test_span_oracle():
    train = torch.tensor([[2., 1., 0.], [2., 3., 0.], [2., 2., 0.]])
    inside = train[:2]
    projected, diagnostics = cb.span_oracle(train, inside)
    assert torch.allclose(projected, inside.double())
    assert diagnostics == pytest.approx({
        "span_rank": 1, "span_dimension": 3, "span_train_rows": 3, "span_energy_fraction": 1.0,
    })
    test = torch.tensor([[4., 2., 3.], [-1., 2., 9.]])
    expected = train.double().mean(0).expand_as(test)
    projected, diagnostics = cb.span_oracle(train, test)
    assert torch.allclose(projected, expected)
    assert diagnostics["span_energy_fraction"] == 0.0
    _, diagnostics = cb.span_oracle(train, train)
    assert diagnostics["span_energy_fraction"] is None
    projected, diagnostics = cb.span_oracle(train[:1], test)
    assert torch.equal(projected, train[:1].double().expand_as(test))
    assert diagnostics["span_rank"] == 0
    assert diagnostics["span_energy_fraction"] == 0.0


def test_category_holdout_complete(tmp_path):
    c, ds, r, s = fixture(tmp_path, "category", new_regimes=True)
    c = replace(c, category_holdout=True, game_alphas=toy.EXTENDED_GAME_ALPHAS)
    assert cb.token_filter(c, ds, r, s, {}).items == ds.items
    folds = cb.splits(ds, 0, c)["held_out_categories"]
    assert len(folds) == 3
    assert sorted(n for split in folds for n in split.test_names) == list(range(len(ds.items)))

    def kinds(names):
        return {ds.items[n].kind for n in names}

    for split in folds:
        assert len(kinds(split.test_names)) == 4
        assert len(kinds(split.train_names)) == 8
        assert kinds(split.test_names).isdisjoint(kinds(split.train_names))
        assert len(split.inner_validation_names) == 2
        assert all(len(kinds(names)) == 4 for names in split.inner_validation_names)
    result = cb.run_concept_bridge(c, r, s, ds)
    assert result["complete"]
    assert result["outcome_guide_held_out_categories"] == (
    "Compare intact with span_oracle, mean_only, no_message, identity_bridge and literal_exemplar. "
    "span_oracle near no_message: the map class cannot express an unseen category and a null says "
    "nothing about the sender. span_oracle high, intact low: the failure lies in the sender state "
    "or the linear read-out. Deranged donors are always among the candidates and are expected "
    "below 0.25 under transmission."
    " Read span_oracle together with span_rank: when the rank is a large share of the target "
    "width, a high span_oracle does not show that a ridge map can express the unseen category; "
    "the embed target has rank at most the number of training categories minus one."
    )
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"] == 838
    assert result["batched_forwards"] == r.model.calls + s.model.calls
    section = result["per_seed"][0]["regimes"]["held_out_categories"]
    for regime, record in result["per_seed"][0]["regimes"].items():
        for fold in record["folds"]:
            assert fold["same_category_donor_from_training"] is (regime == "held_out_exemplars")
    for split, fold in zip(folds, section["folds"], strict=True):
        for layer in (0, "embed"):
            control = fold["controls"][f"span_oracle/{layer}"]
            assert control["span_rank"] == 7
            assert control["span_dimension"] == r.model.embedding.embedding_dim
            assert control["span_train_rows"] == len(split.train_names) * len(split.train_templates)
            assert 0 <= control["span_energy_fraction"] <= 1
    singleton = cb.splits(ds, 0, c)["held_out_exemplars"][0]
    with pytest.raises(RuntimeError, match="requires smoke mode"):
        cb.prepare(
            replace(c, smoke=False), ds, r, s, singleton, {}, {}, np.random.default_rng(0),
            0, {}, {}, "held_out_exemplars",
        )
    for layer in (0, "embed"):
        assert section["controls"][f"span_oracle/{layer}"]["accuracy"] == (
            section["controls"][f"mean_only/{layer}"]["accuracy"]
        )
    with gzip.open(c.rows_out, "rt") as stream:
        for row in map(json.loads, stream):
            if row.get("regime") != "held_out_categories" or "intact" not in row["scores"]:
                continue
            assert set(row["candidates"]) == {
                ds.items[n].target for n in folds[row["fold"]].test_names
            }
            assert all(
                kind in row["candidates"] and kind != row["type"]
                for key, kind in row["donor_types"].items() if key.startswith("deranged")
            )


def test_lexical_exclusion_and_matching(tmp_path):
    c, ds, r, s = fixture(tmp_path, "described", new_regimes=True)
    c = replace(c, lexical_folds=1)
    group = cb.lexical_groups(ds)[0]
    other = next(n for n in range(len(ds.items)) if n not in group)
    items = list(ds.items)
    # An overlap in the second variant must exclude the item even when that
    # description is absent from some of the training or test templates.
    items[other] = replace(items[other], sources=(
        items[other].sources[0], items[other].sources[1] + " " + items[group[0]].sources[1]
    ))
    ds = replace(ds, items=tuple(items))
    stages = cb.splits(ds, 0, c)
    clean, matched = (stages[k][0] for k in cb.LEXICAL_REGIMES)
    assert clean.test_names == matched.test_names == group
    assert clean.train_templates == matched.train_templates
    assert clean.test_templates == matched.test_templates
    assert other not in clean.train_names
    assert other in matched.train_names
    assert len(clean.train_names) == len(ds.items) - 5
    assert sorted(ds.items[n].kind for n in clean.train_names) == sorted(
        ds.items[n].kind for n in matched.train_names
    )
    for n in group:
        index = data.word_index(
            word for m in clean.train_names for src in ds.items[m].sources
            for word in data.content(src)
        )
        assert all(data.content_overlap(src, index) == 0 for src in ds.items[n].sources)
    zeros = torch.zeros(len(ds.items) * ds.width, r.model.embedding.embedding_dim)
    with torch.no_grad(), pytest.raises(RuntimeError, match="overlaps training"):
        cb.prepare(
            c, ds, r, s, matched, {0: zeros}, {}, np.random.default_rng([0, 5077, 0]),
            0, cb.keyword_list(ds, r.tokenizer), {}, "lexical_clean",
        )
    shared = replace(ds, items=tuple(
        replace(item, sources=tuple("shared " + src for src in item.sources))
        for item in ds.items
    ))
    with pytest.raises(ValueError, match="need 8"):
        cb.planned_forwards(c, shared, {}, len(shared.items))

    # A scarce type can contribute only two training items. Neither inner fold
    # can supply three distractors from its validation items alone.
    scarce_kind = ds.items[group[0]].kind
    scarce = [n for n in clean.train_names if ds.items[n].kind == scarce_kind][:2]
    others = [n for n in clean.train_names if ds.items[n].kind != scarce_kind][:6]
    train = tuple(scarce + others)
    sparse = replace(
        clean, train_names=train,
        inner_validation_names=cb.stratify(ds, train, np.random.default_rng(42), 3),
    )
    games = cb.inner_games(c, ds, sparse, r, np.random.default_rng(42), "lexical_clean")
    for game, (tn, _, vn, _) in zip(games, cb.ridge.inner_partitions(sparse), strict=True):
        pool = {ds.items[n].target for n in range(len(ds.items))
                if n not in tn and n not in sparse.test_names}
        assert all(set(row.candidates) <= pool for row in game.rows)
        if any(n in scarce for n in vn):
            valid = {ds.items[n].target for n in vn}
            assert any(set(row.candidates) - valid for row in game.rows)


def test_lexical_seed_count():
    args = [
        "--task", "described", "--receiver", "r", "--sender", "s",
        "--receiver-rev", "0" * 40, "--sender-rev", "1" * 40,
        "--out", "result", "--rows-out", "rows", "--lexical-folds", "9",
    ]
    full = cb.parse_args(args)
    resumed = cb.parse_args(args + ["--seeds", "3", "--lexical-seed-count", "5"])
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    ds = cb.token_filter(full, cb.dataset(full), backend, backend, {})
    total = len(cb.lexical_groups(ds))
    expected = list(range(3, total, 5))[:9]
    assert cb.lexical_group_indices(full, 3, total) == expected
    assert cb.lexical_group_indices(resumed, 3, total) == expected
    assert cb.splits(ds, 3, full) == cb.splits(ds, 3, resumed)
    positional = cb.parse_args(args + ["--seeds", "3"])
    assert cb.lexical_group_indices(positional, 3, total) == list(range(9))
    with pytest.raises(ValueError, match="positive lexical seed count"):
        cb.parse_args(args + ["--lexical-seed-count", "0"])


def test_lexical_keyword_complete(tmp_path, monkeypatch):
    c, ds, r, s = fixture(tmp_path, "described", new_regimes=True)
    c = replace(c, lexical_folds=2, keyword_baseline=True, sender_layers=(21,),
                game_alphas=toy.EXTENDED_GAME_ALPHAS)
    first, second = cb.lexical_groups(ds)[:2]
    other = next(n for n in range(len(ds.items)) if n not in first and n not in second)
    items = list(ds.items)
    for n in (first[0], other):
        items[n] = replace(items[n], sources=tuple("clue " + src for src in items[n].sources))
    ds = replace(ds, items=tuple(items))
    stages = cb.splits(ds, 0, c)
    assert stages["lexical_clean"][0].train_names != stages["lexical_matched"][0].train_names
    # Encode concepts with shared features so a linear map can generalize to held-out
    # concepts. Each of the 32 codewords has the same norm and a unique bit pattern.
    # Give descriptions a distinct contribution via the accumulated article states.
    with torch.no_grad():
        for backend, scale in ((s, 1.0), (r, 2.0)):
            for n, item in enumerate(ds.items):
                vector = backend.model.embedding.weight.new_zeros(
                    backend.model.embedding.embedding_dim
                )
                vector[:5] = torch.tensor(
                    [1 if n & (1 << bit) else -1 for bit in range(5)]
                ) * (scale / np.sqrt(5))
                words = [item.target, *(src.split()[-1] for src in item.sources)]
                for word in words:
                    for form in {word, word.lower()}:
                        backend.model.embedding.weight[backend.tokenizer.vocab[" " + form]] = vector
        s.model.embedding.weight[s.tokenizer.vocab[" the"], 0] = 0.4
        s.model.embedding.weight[s.tokenizer.vocab[" a"], 1] = -0.3
    capture = cb.capture_states
    token_batch = cb.vocab.token_batch
    sender_prompts = []

    def record_tokens(backend, prompts):
        if backend is s:
            sender_prompts.extend(prompts)
        return token_batch(backend, prompts)

    def record_capture(*args):
        with monkeypatch.context() as patch:
            patch.setattr(cb.vocab, "token_batch", record_tokens)
            states = capture(*args)
        x, _, _, _, x_kw = states
        assert all(not torch.equal(x[key], x_kw[key]) for key in x_kw)
        rows = cb.game_rows(ds, range(len(ds.items)), range(ds.width), np.random.default_rng(712))
        assert len(sender_prompts) == 2 * len(rows)
        for row, prompt in zip(rows, sender_prompts[len(rows):], strict=True):
            word = data.content(ds.source(row.item, row.template))[-1]
            slot = list(prompt.ids[prompt.first:prompt.last + 1])
            assert s.tokenizer.decode(slot).strip() == word
            frame = ds.frames[row.template // ds.variants]
            assert prompt.rendered == s.render(frame.format(slot=word))
        return states

    monkeypatch.setattr(cb, "capture_states", record_capture)
    original = cb.prepare
    draws = {}

    def record(*args):
        game = original(*args)
        if args[-1] in cb.LEXICAL_REGIMES:
            draws.setdefault(args[-1], []).append((game.rows, game.donors))
        return game

    monkeypatch.setattr(cb, "prepare", record)
    result = cb.run_concept_bridge(c, r, s, ds)
    assert result["complete"]
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
    assert result["batched_forwards"] == r.model.calls + s.model.calls
    assert draws["lexical_clean"] == draws["lexical_matched"]
    report = result["per_seed"][0]
    assert report["lexical_group_indices"] == [0, 1]
    assert report["lexical_groups_total"] == len(cb.lexical_groups(ds))
    assert report["planned_batched_forwards"] == report["batched_forwards"]
    for regime, section in report["regimes"].items():
        for cell in section["cells"]:
            enabled = regime in cb.KEYWORD_REGIMES
            assert ("keyword_map" in cell["conditions"]) == enabled
            assert ("keyword_state" in cell["conditions"]) == enabled
            if enabled:
                for condition in ("keyword_map", "keyword_state"):
                    assert condition in cell["paired"]
                assert cell["conditions"]["keyword_map"]["accuracy"] == 1
                assert cell["conditions"]["keyword_map_deranged"]["accuracy"] < 1
                for fit in cell["fits"]:
                    assert set(fit["keyword_game"]["inner_criterion_by_alpha"]) == set(
                        map(str, c.game_alphas)
                    )
            for key, condition in cell["conditions"].items():
                if key != "deranged":
                    assert isinstance(condition["correct"], int)
                    assert condition["correct"] / condition["n"] == condition["accuracy"]
            if regime == "lexical_clean":
                assert cell["paired"]["clean_minus_matched"]["concept"]["n_clusters"] == 8
        if regime in cb.LEXICAL_REGIMES:
            assert section["zero_overlap_fraction"] == (
                1 if regime == "lexical_clean" else 0.875
            )
            for fi, fold in enumerate(section["folds"]):
                assert sum(fold["train_count_by_type"].values()) == 27 + fi
                count_key = "excluded_count" if regime == "lexical_clean" else "not_drawn_count"
                assert fold[count_key] == 1 - fi
                assert ("excluded_count" in fold) == (regime == "lexical_clean")
                assert ("not_drawn_count" in fold) == (regime == "lexical_matched")
                if regime == "lexical_matched":
                    assert fold["content_overlap_histogram"] == (
                        {0: 12, 1: 4} if fi == 0 else {0: 16}
                    )
    with gzip.open(c.rows_out, "rt") as stream:
        rows = [row["scores"] for row in map(json.loads, stream)
                if row.get("regime") in cb.KEYWORD_REGIMES and "intact" in row["scores"]]
    for condition in ("keyword_map", "keyword_state"):
        assert any(row[condition] != row["intact"] for row in rows)
    for regime in cb.LEXICAL_REGIMES:
        for split in cb.splits(ds, 0, c)[regime]:
            inner = cb.inner_games(c, ds, split, r, np.random.default_rng(42), regime)
            for game, (tn, _, _, _) in zip(inner, cb.ridge.inner_partitions(split), strict=True):
                pool = {ds.items[n].target for n in range(len(ds.items))
                        if n not in tn and n not in split.test_names}
                assert all(set(row.candidates) <= pool for row in game.rows)


@pytest.mark.parametrize(
    ("task", "smoke", "expected"),
    [("category", False, 51198), ("category", True, 838),
     ("described", False, 94546), ("described", True, 6510)],
)
def test_new_forward_budgets(task, smoke, expected):
    c = cb.Config(
        task, "r", "s", "0" * 40, "1" * 40, "result", "rows", smoke=smoke,
        seeds=(0,) if smoke else tuple(range(5)),
        sender_layers=(21,) if task == "described" else ((11,) if smoke else (11, 17, 21)),
        category_holdout=task == "category", lexical_folds=9 if task == "described" else 0,
        keyword_baseline=task == "described", game_alphas=toy.EXTENDED_GAME_ALPHAS,
    )
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    ds = cb.token_filter(c, cb.dataset(c), backend, backend, {})
    plan = cb.planned_forwards(c, ds, cb.keyword_list(ds, backend.tokenizer), len(ds.items))
    assert plan["total"] == expected
    if ds.described and not smoke:
        groups = [split.test_names for seed in c.seeds
                  for split in cb.splits(ds, seed, c)["lexical_clean"]]
        assert len(groups) == 45
        assert len({n for group in groups for n in group}) == 180


def test_covering_pair_histogram():
    counts = [sum(any(a in g and b in g for g in partition) for partition in cb.COVERING)
              for a in range(12) for b in range(a + 1, 12)]
    assert {n: counts.count(n) for n in set(counts)} == {1: 48, 2: 12, 3: 6}


def test_covering_lexicon_pipeline(tmp_path):
    c, ds, r, s = fixture(tmp_path, "category", new_regimes=True)
    c = replace(c, category_holdout=True, category_folds="covering", lexicon_size=4,
                regimes=("held_out_categories",), game_alphas=(0.01, 1.0))
    for i, (_, token) in enumerate(cb.select_lexicon(r.tokenizer, 4, ds)["entries"]):
        for backend in (s, r):
            backend.model.embedding.weight[token, i] = 1.0
    result = cb.run_concept_bridge(c, r, s, ds)
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
    section = result["per_seed"][0]["regimes"]["held_out_categories"]
    assert "identity_oracle/embed" in section["controls"]
    for cell in section["cells"]:
        assert "lexicon_bridge_deranged" in cell["conditions"]
        assert all("edge_saturated" in fit["lexicon_game"] for fit in cell["fits"])


def test_keyword_paraphrase_pipeline(tmp_path):
    c, ds, r, s = fixture(tmp_path, "described", new_regimes=True)
    c = replace(c, lexical_folds=1, lexical_paraphrase=True, keyword_baseline=True,
                regimes=("seen_descriptions", "lexical_clean", "lexical_paraphrase"),
                sites=("description_last_token",), keyword_words=cb.WORDS,
                game_alphas=(1.0,), keyword_alphas=(0.01, 1.0))
    # Repeated cues give three content tokens without changing the root exclusion.
    ds = replace(ds, items=tuple(replace(item, sources=tuple(
        " ".join([src.split()[-1]] * 3) for src in item.sources)) for item in ds.items))
    result = cb.run_concept_bridge(c, r, s, ds)
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
    regimes = result["per_seed"][0]["regimes"]
    assert "keyword_test_max" in regimes["lexical_clean"]["cells"][0]["conditions"]
    cell = regimes["lexical_paraphrase"]["cells"][0]
    assert cell["zero_overlap_only"]["fitted_variant"]["n"] == 16
    assert cell["paired"]["paraphrase_minus_clean"]["n_clusters"] == 4


@pytest.mark.parametrize(("task", "smoke", "expected"), [
    ("described", False, 115236), ("described", True, 16548),
    ("category", False, 59166), ("category", True, 4638),
])
def test_part_three_plans(task, smoke, expected):
    options = ["--task", task, "--receiver", "r", "--sender", "s", "--receiver-rev", "0"*40,
               "--sender-rev", "1"*40, "--out", "out", "--rows-out", "rows", "--seeds",
               "0", "1", "2", "3", "4", "--game-alphas", ".001", ".01", ".1", "1", "10", "100"]
    if task == "described":
        options += ["--sender-layers", "21", "--lexical-folds", "9", "--keyword-baseline",
                    "--keyword-alphas", *(str(10.0**i) for i in range(-6, 5)), "--keyword-words",
                    *cb.WORDS, "--lexical-paraphrase", "--regimes", "seen_descriptions",
                    "lexical_clean", "lexical_paraphrase", "--sites", "description_last_token"]
    else:
        options += ["--category-holdout", "--category-folds", "covering", "--lexicon-size",
                    "256" if smoke else "2048"]
    c = cb.parse_args(options + (["--smoke"] if smoke else []))
    backend = SimpleNamespace(tokenizer=PlanningTokenizer())
    ds = cb.token_filter(c, cb.dataset(c), backend, backend, {})
    assert cb.planned_forwards(c, ds, cb.keyword_list(ds, backend.tokenizer),
                               len(ds.items))["total"] == expected


def test_lexical_group_allocation_errors(tmp_path):
    c, _, _, _ = fixture(tmp_path, "described")
    c = replace(c, lexical_folds=1, lexical_seed_count=2, seeds=(0, 2))
    with pytest.raises(ValueError, match="duplicated"):
        cb.lexical_group_indices(c, 0, 4)
    with pytest.raises(ValueError, match="Empty"):
        cb.lexical_group_indices(replace(c, seeds=(0, 1)), 1, 1)


@pytest.mark.parametrize(("values", "saturated"), [
    ((0.0, -0.009, -2.0), True), ((0.0, -0.01, -2.0), False), ((0.0,), False),
])
def test_edge_saturation(values, saturated):
    record = {"alpha": 1, "lambda_at_grid_edge": True,
              "inner_criterion_by_alpha": {str(10**i): v for i, v in enumerate(values)}}
    cb.annotate_edge(record)
    assert record["edge_saturated"] is saturated
