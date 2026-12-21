"""Six-colour CPU decoder and end-to-end checks for the pair-holdout bridge."""

import gzip
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.latent_bridge_zo import compose_bridge as cb
from tests.test_latent_bridge_zo_twoobj import toy_receiver

EXTENDED_GAME_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def config(tmp_path, **kwargs):
    cfg = cb.Config(
        "receiver",
        "a" * 40,
        "sender",
        "b" * 40,
        str(tmp_path / "result.json"),
        str(tmp_path / "rows.jsonl.gz"),
        seeds=(0,),
        device="cpu",
        smoke=True,
    )
    return replace(cfg, **kwargs)


class Decoder(nn.Module):
    """Continuous colour scores; the sender uses a different colour basis."""

    def __init__(self, backend, sender):
        super().__init__()
        self.tokenizer = backend.tokenizer
        self.sender = sender
        self.layers = nn.ModuleList(nn.Identity() for _ in range(12 if sender else 3))
        self.calls = 0

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        state = torch.zeros((*input_ids.shape, 12))
        order, query_positions = [], []
        for i, sequence in enumerate(input_ids.tolist()):
            words = [self.tokenizer.pieces[t].strip() for t in sequence]
            end = words.index("End")
            positions = [j for j, w in enumerate(words[:end]) if w in (*cb.COLOURS, "unknown")]
            for obj, j in enumerate(positions):
                if words[j] in cb.COLOURS:
                    colour = (cb.COLOURS.index(words[j]) + int(self.sender)) % 6
                    state[i, j, colour] = 1
                    state[i, end, 6 * obj + colour] = 1
            if self.sender:
                assert "A" not in words[end:] and "?" not in words[end:]
            else:
                nouns = [w for w in words[:end] if w in sum(cb.twoobj.OBJECT_PAIRS, ())]
                query = words[end + 1 : words.index("A", end)]
                obj = next(i for i, noun in enumerate(nouns) if noun in query)
                query_positions.append(positions[obj])
                order.append(
                    [cb.COLOURS.index(words[words.index(label, end) + 2]) for label in cb.LABELS]
                )
        for block in self.layers:
            state = block(state)
        if self.sender:
            logits = state[:, -1:, :4]
        else:
            values = state[torch.arange(len(state)), query_positions, :6]
            logits = (8 * values.gather(1, torch.tensor(order)))[:, None, :]
        return SimpleNamespace(logits=logits)


def backend(sender):
    result = toy_receiver()
    result.model = Decoder(result, sender)
    result.blocks = list(result.model.layers)
    return result


def test_dataset_and_folds(tmp_path):
    cfg = config(tmp_path, smoke=False)
    items = cb.profiles(cfg.contexts)
    rows = cb.queries(items, 3)
    assert len({(p.template, p.nouns, p.colours) for p in items}) == 480
    assert len(rows) == 960
    assert Counter(row.correct_label for row in rows) == dict.fromkeys(range(4), 240)
    for row in rows:
        assert set(row.profile.colours) < set(row.candidates) <= set(cb.COLOURS)
        assert len(set(row.candidates)) == 4
    maps = cb.donor_maps(cfg, 3)
    for (regime, f), split in cb.splits(cfg, 3).items():
        if regime == "seen_pairs":
            assert not set(split.train_templates) & set(split.test_templates)
            continue
        assert set(split.train_names).isdisjoint(split.test_names)
        assert set(split.test_names) == {cb.PAIRS.index((i, (i + f) % 6)) for i in range(6)}
        for j in (0, 1):
            assert {cb.PAIRS[i][j] for i in split.train_names} == set(range(6))
        for ctx in range(cfg.contexts):
            ids = [i * cfg.contexts + ctx for i in split.test_names]
            assert {maps["deranged"][i] for i in ids} == set(ids)
            for i in ids:
                pair = items[i].colours
                for name, mapping in maps.items():
                    donor = items[mapping[i]]
                    assert donor.group == ctx
                    changes = [a != b for a, b in zip(pair, donor.colours, strict=True)]
                    if name == "deranged":
                        assert all(changes)
                    elif name == "swapped":
                        assert donor.colours == pair[::-1]
                        assert (mapping[i] in ids) == (f == 3)
                    elif name.startswith("single"):
                        assert changes == (
                            [True, False] if name.endswith("first") else [False, True]
                        )


def test_mutated_split_rejected(tmp_path):
    cfg = config(tmp_path)
    key = ("held_out_pairs", 2)
    s = cb.splits(cfg, 0)[key]
    leaked = s.test_names[0]
    with pytest.raises(RuntimeError, match="Outer"):
        cb.axes(cfg, key, replace(s, train_names=s.train_names + (leaked,)))
    invalid = ((leaked, *s.inner_validation_names[0][1:]), *s.inner_validation_names[1:])
    with pytest.raises(RuntimeError, match="partition"):
        cb.axes(cfg, key, replace(s, inner_validation_names=invalid))


def test_metrics_and_pair_clustering():
    items = cb.profiles(1)
    rows = cb.queries(items[:2], 0)
    # First row correct, next two follow reversed bindings, last chooses an absent colour.
    choices = [rows[0].correct_label]
    choices += [r.candidates.index(r.profile.colours[1 - r.object_index]) for r in rows[1:3]]
    choices.append(next(i for i, c in enumerate(rows[3].candidates) if c not in items[1].colours))
    logits = torch.nn.functional.one_hot(torch.tensor(choices), 4).float()
    m = cb.metrics(logits, rows)
    assert m["correct"] == 1 and m["total"] == 4
    assert m["presence"] == 0.75
    assert m["binding"] == pytest.approx(1 / 3)
    assert m["other_present_rate"] == 0.5
    p = cb.paired(logits, logits, rows)
    assert p["n_clusters"] == 2 and p["accuracy"]["bootstrap_ci95"] == [0, 0]


def test_counts_default_and_smoke(tmp_path):
    default = config(tmp_path, smoke=False, seeds=tuple(range(5)))
    assert default.sources == cb.SOURCES == ("two_slot", cb.END, cb.SECOND)
    assert default.target_layers == (0, 2)
    assert config(tmp_path).target_layers == (0,)
    assert cb.planned_forwards(default)["total"] == 33315
    assert cb.planned_forwards(config(tmp_path))["total"] == 388
    extended = replace(default, game_alphas=EXTENDED_GAME_ALPHAS)
    assert cb.planned_forwards(extended)["total"] == 45735
    assert cb.planned_forwards(replace(default, receiver_blocks=(0,)))["cells"] == 9
    both = replace(extended, noun_orders="both")
    assert both.sources == (*cb.SOURCES, "two_slot_positional")
    assert cb.planned_forwards(both)["total"] == 104415
    filtered = replace(both, receiver_blocks=(0,))
    assert cb.planned_forwards(filtered)["total"] == 52525
    assert cb.planned_forwards(filtered)["cells"] * 2 == cb.planned_forwards(both)["cells"]
    assert cb.planned_forwards(replace(filtered, smoke=True, seeds=(0,)))["total"] == 1358


@pytest.mark.parametrize(
    ("smoke", "digest"),
    [
        (False, "9369003901470530716acd1dc544f2c479a738931c9dff5f62a94aef8f999f9c"),
        (True, "62055427ce5f219dd75c1ce720938c46cf9d919c4065439d46f622f43a8285a0"),
    ],
)
def test_default_draws_unchanged(tmp_path, smoke, digest):
    cfg = config(tmp_path, smoke=smoke, seeds=(0,) if smoke else tuple(range(5)))
    items = cb.profiles(cfg.contexts, base_contexts=cfg.base_contexts)
    draws = []
    for seed in cfg.seeds:
        draws.append(
            [
                [asdict(p) for p in items],
                [
                    (q.profile.id, q.object_index, q.candidates, q.question_template)
                    for q in cb.queries(items, seed)
                ],
                cb.donor_maps(cfg, seed),
                {str(k): asdict(v) for k, v in cb.splits(cfg, seed).items()},
            ]
        )
    assert hashlib.sha256(json.dumps(draws).encode()).hexdigest() == digest


def test_cli_options(tmp_path):
    cfg = config(tmp_path)
    args = [
        arg
        for name in ("sender", "sender_rev", "receiver", "receiver_rev", "out", "rows_out")
        for arg in ("--" + name.replace("_", "-"), getattr(cfg, name))
    ]
    assert cb.parse_args(args).game_alphas == cb.ridge.GAME_ALPHAS
    parsed = cb.parse_args(
        args
        + ["--game-alphas", "10", "0.01", "1", "--noun-orders", "both", "--receiver-blocks", "0"]
    )
    assert parsed.game_alphas == (0.01, 1.0, 10.0)
    assert parsed.noun_orders == "both" and parsed.target_layers == (0,)
    for grid, error in (
        (["0"], "positive"),
        (["-1"], "positive"),
        (["nan"], "finite"),
        (["inf"], "finite"),
        (["1", "1.0"], "Duplicate"),
    ):
        with pytest.raises(ValueError, match=error):
            cb.parse_args(args + ["--game-alphas", *grid])
    with pytest.raises(SystemExit):
        cb.parse_args(args + ["--game-alphas"])
    with pytest.raises(ValueError, match="increasing"):
        replace(cfg, game_alphas=(10.0, 1.0)).validate()
    with pytest.raises(ValueError, match="block 0"):
        cb.parse_args(args + ["--receiver-blocks", "2"])
    with pytest.raises(ValueError, match="distinct"):
        cb.parse_args(args + ["--receiver-blocks", "0", "0"])


def test_full_pipeline(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    sender, receiver = backend(True), backend(False)
    # Audit the ids actually passed at the selection and final-fit boundaries.
    # The positive control is evaluated first, followed by offsets 1 through 5.
    items = cb.profiles(cfg.contexts)
    actual_fits = []
    fit = cb.fit_predict
    select = cb.select_game_lambda

    def allowed():
        fold = max(0, len(actual_fits) - 1) % 6
        if fold == 0:
            return {p.id for p in items if p.group < 2}
        return {
            p.id
            for p in items
            if (cb.COLOURS.index(p.colours[1]) - cb.COLOURS.index(p.colours[0])) % 6 != fold
        }

    def checked_selection(receiver, parts, layer, games, game_alphas):
        for train, validation in games:
            assert set(train.tolist()).isdisjoint(validation.ids.tolist())
            assert set(train.tolist()).union(validation.ids.tolist()) == allowed()
            assert {q.profile.id for q in validation.rows} == set(validation.ids.tolist())
        return select(receiver, parts, layer, games, game_alphas)

    def checked_fit(parts, train, alpha):
        assert set(train.tolist()) == allowed()
        actual_fits.append(alpha)
        return fit(parts, train, alpha)

    monkeypatch.setattr(cb, "select_game_lambda", checked_selection)
    monkeypatch.setattr(cb, "fit_predict", checked_fit)
    result = cb.run_compose_bridge(cfg, receiver, sender)
    assert len(actual_fits) == 19
    assert sender.model.calls + receiver.model.calls == result["batched_forwards"] == 388
    assert result["game_alpha_grid"] == cb.ridge.GAME_ALPHAS
    assert json.loads(cb.Path(cfg.out).read_text())["complete"]
    seed = result["per_seed"][0]
    assert seed["complete"] and json.loads(cb.output_paths(cfg)[2].read_text())["complete"]
    assert len({r["profile_id"] for r in seed["site_audit"]}) == 3
    assert seed["seen_pairs_two_slot_at_least_0_80"] == [True, True]
    assert [q["accuracy"] for q in seed["controls"]["receiver_to_receiver"]["per_query"]] == [1, 1]
    assert set(result["code_sha256"]) >= {
        "compose_bridge.py",
        "ridge_bridge.py",
        "hf_backend.py",
        "twoobj.py",
        "graft.py",
        "episodes.py",
        "namepos.py",
    }
    first = seed["site_audit"][0]
    assert first["sender"][cb.END]["decoded_token"] == "End"
    assert first["receiver_target"][cb.SECOND]["decoded_token"] == " blue"
    assert first["receiver_carrier"]["second_filler_token"]["decoded_token"] == " unknown"
    assert len(seed["cells"]) == 3
    for cell in seed["cells"]:
        held = cell["regimes"]["held_out_pairs"]
        assert len(held["selections"]) == 5
        assert held["paired"]["intact_minus_deranged"]["n_clusters"] == 30
        assert held["paired"]["intact_minus_no_message"]["n_clusters"] == 30
        for name in ("intact_minus_deranged", "intact_minus_no_message"):
            comparison = held["paired"][name]
            for q in comparison["per_query"]:
                assert q["n_clusters"] == 30
                assert {"presence", "binding"} <= q.keys()
        scores = [q["accuracy"] for q in held["conditions"]["intact"]["per_query"]]
        assert scores == ([0, 1] if cell["source"] == cb.SECOND else [1, 1])
        strata = held["conditions"]["swapped"]["by_donor_fit_status"]
        assert {k: v["n_pairs"] for k, v in strata.items()} == {"out_of_sample": 6, "in_sample": 24}
        for v in strata.values():
            assert all("swapped_follow_rate" in q for q in v["per_query"])
        if cell["source"] == "two_slot":
            assert held["conditions"]["intact"]["accuracy"] == 1
            assert held["conditions"]["swapped"]["swapped_follow_rate"] == 1
            assert held["conditions"]["no_message"]["accuracy"] == 0.25
        if cell["source"] == cb.SECOND:
            swap_queries = held["conditions"]["swapped"]["per_query"]
            assert swap_queries[1]["swapped_follow_rate"] == 1
            assert swap_queries[0]["swapped_follow_rate"] < 1
    with gzip.open(cfg.rows_out, "rt") as fp:
        records = [json.loads(line) for line in fp]
    assert len(records) == 120 + 240 * 5 + 3 * 5 * (240 + 120)
    assert all(len(r["ordered_pair"]) == 2 and len(r["candidates"]) == 4 for r in records)
    assert all(list(r["label_logits"]) == list(cb.LABELS) for r in records)
    for path in cb.output_paths(cfg):
        assert path.stat().st_size > 0
    with pytest.raises(FileExistsError):
        cb.run_compose_bridge(cfg, receiver, sender)


@pytest.mark.parametrize("name", ["native_R0", "no_message", "full_text"])
def test_failed_controls(name):
    q = dict(accuracy=0.5, predicted_labels={"A": 10}, total=10)
    report = dict(per_query=[q, q])
    with pytest.raises(RuntimeError, match="Blocking"):
        cb.block_preflight({name: report})


@pytest.mark.parametrize("query_index", [0, 1])
def test_sender_order_control_threshold(query_index):
    threshold = cb.twoobj.CONTROL_THRESHOLD
    forward = [dict(accuracy=1.0) for _ in range(2)]
    reversed_queries = [dict(accuracy=threshold) for _ in range(2)]
    reversed_queries[query_index]["accuracy"] -= 0.01
    report = dict(
        per_query=[dict(accuracy=(1 + q["accuracy"]) / 2) for q in reversed_queries],
        by_sender_order=dict(
            forward=dict(per_query=forward), reversed=dict(per_query=reversed_queries)
        ),
    )
    assert all(q["accuracy"] >= threshold for q in report["per_query"])
    with pytest.raises(RuntimeError, match="Blocking full_text_sender_order"):
        cb.block_preflight({"full_text_sender_order": report})
    reversed_queries[query_index]["accuracy"] = threshold
    report["per_query"][query_index]["accuracy"] = (1 + threshold) / 2
    cb.block_preflight({"full_text_sender_order": report})


def test_later_seed_blocks_before_fit(tmp_path, monkeypatch):
    cfg = config(tmp_path, seeds=(0, 1))
    original = cb.block_preflight
    checks = []

    def fail_second(controls):
        checks.append(controls)
        if len(checks) == 2:
            controls["native_R0"]["per_query"][1]["accuracy"] = 0.0
        original(controls)

    monkeypatch.setattr(cb, "block_preflight", fail_second)
    monkeypatch.setattr(cb, "ridge_path", lambda *args: pytest.fail("Fit before preflight"))
    with pytest.raises(RuntimeError, match="Blocking native"):
        cb.run_compose_bridge(cfg, backend(False), backend(True))
    assert len(checks) == 2
    assert not json.loads(cb.Path(cfg.out).read_text())["complete"]
    assert not json.loads(cb.output_paths(cfg)[-1].read_text())["complete"]


def test_held_out_state_mutation_cannot_change_fit_or_inner_scores(tmp_path):
    cfg = config(tmp_path)
    receiver = backend(False)
    items = cb.profiles(cfg.contexts)
    rows = cb.queries(items, 0)
    train, inner, outer = cb.prepare_games(cfg, receiver, rows, 0, cb.token_ids(receiver))[
        "held_out_pairs", 2
    ]
    # Compute the forbidden set from colours rather than trusting the split's indices.
    forbidden = {
        p.id
        for p in items
        if (cb.COLOURS.index(p.colours[1]) - cb.COLOURS.index(p.colours[0])) % 6 == 2
    }
    assert set(outer.ids.tolist()) == forbidden
    assert set(train.tolist()) == set(range(len(items))) - forbidden
    for inner_train, validation in inner:
        valid = set(validation.ids.tolist())
        assert valid == {q.profile.id for q in validation.rows}
        assert valid.isdisjoint(inner_train.tolist())
        assert valid.union(inner_train.tolist()) == set(train.tolist())
        for batch, group in zip(
            validation.carriers, cb.batches(validation.rows, cfg.batch_size), strict=True
        ):
            assert [e["rendered"] for e in batch.batch.examples] == [
                receiver.render(q.prompt((False, False)).content) for q in group
            ]

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(len(items), 7, generator=rng)
    y = torch.randn(len(items), 24, generator=rng)
    original = cb.select_game_lambda(receiver, [(x, y)], 0, inner)
    curve = original["game"]["inner_criterion_by_alpha"]
    assert max(curve.values()) - min(curve.values()) > 1e-4
    prediction, penalties = cb.fit_predict([(x, y)], train, original["game"]["alpha"])
    x2, y2 = x.clone(), y.clone()
    x2[outer.ids] += 150
    y2[outer.ids] -= 200
    assert cb.select_game_lambda(receiver, [(x2, y2)], 0, inner) == original
    after, new_penalties = cb.fit_predict([(x2, y2)], train, original["game"]["alpha"])
    assert torch.equal(after[train], prediction[train]) and new_penalties == penalties
    # Mutating a training target makes this a sensitive test of the actual selector.
    y2[train[0]] += 50
    assert cb.select_game_lambda(receiver, [(x2, y2)], 0, inner)["game"] != original["game"]


@pytest.mark.parametrize("index", [1, 2])
def test_existing_rows_or_partial_refused(tmp_path, index):
    cfg = config(tmp_path)
    reserved = cb.output_paths(cfg)[index]
    reserved.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        cb.run_compose_bridge(cfg, backend(False), backend(True))
    assert reserved.read_bytes() == b"keep"
    assert not cb.Path(cfg.out).exists()


def test_extra_colour_must_be_single_token():
    model = backend(True)
    model.tokenizer.split_words.add("black")
    with pytest.raises(ValueError, match="single token"):
        cb.token_ids(model)


@pytest.mark.parametrize("smoke", [True, False])
def test_inner_folds_match_outer_task(tmp_path, smoke):
    cfg = config(tmp_path, smoke=smoke)
    for seed in range(5):
        for key, split in cb.splits(cfg, seed).items():
            folds = cb.axes(cfg, key, split)
            for train, tc, valid, vc in folds:
                for slot in (0, 1):
                    assert {cb.PAIRS[i][slot] for i in train} == set(range(6))
                if key[0] == "seen_pairs":
                    assert train == valid == tuple(range(30))
                    assert set(tc).isdisjoint(vc)
                    assert set(tc).union(vc) == set(split.train_templates)
                else:
                    assert len(folds) == 4 and len(valid) == 6
                    assert len({(cb.PAIRS[i][1] - cb.PAIRS[i][0]) % 6 for i in valid}) == 1
                    assert tc == vc == tuple(range(cfg.contexts))


def test_swapped_follow_hand_count(tmp_path):
    cfg = config(tmp_path)
    items = cb.profiles(cfg.contexts)
    rows = cb.queries(items[:2], 0)
    # Only the first answer follows its swapped donor.
    colours = [rows[0].profile.colours[1], *(r.profile.colours[r.object_index] for r in rows[1:])]
    logits = torch.nn.functional.one_hot(
        torch.tensor([r.candidates.index(c) for r, c in zip(rows, colours, strict=True)]), 4
    ).float()
    report = cb.summary(logits, rows, logits)
    cb.donor_follow(report, logits, rows, cb.donor_maps(cfg, 0)["swapped"], items, swapped=True)
    assert report["swapped_follow_rate"] == 0.25
    assert [q["swapped_follow_rate"] for q in report["per_query"]] == [0.5, 0]


def test_receiver_fit_failure_aborts_immediately(tmp_path, monkeypatch):
    cfg = config(tmp_path, seeds=(0, 1))
    receiver, sender = backend(False), backend(True)
    fit = cb.fit_predict

    def corrupt_fit(*args):
        prediction, penalties = fit(*args)
        return torch.zeros_like(prediction), penalties

    monkeypatch.setattr(cb, "fit_predict", corrupt_fit)
    with pytest.raises(RuntimeError, match="Blocking receiver_to_receiver"):
        cb.run_compose_bridge(cfg, receiver, sender)
    plan = cb.planned_forwards(cfg)
    assert (
        receiver.model.calls + sender.model.calls
        == 2 * plan["preflight"] + plan["receiver_to_receiver"]
    )
    report = json.loads(cb.output_paths(cfg)[2].read_text())
    assert "receiver_to_receiver" in report["abort_reason"]
    assert report["cells"] == []


def test_seen_transfer_is_recorded_for_all_seeds_before_matrix(tmp_path, monkeypatch):
    cfg = config(tmp_path, seeds=(0, 1))
    measure = cb.measure_cell
    visits = []

    def record(*args):
        games, source, sl, rl, report = args[5], *args[7:11]
        visits.append((report["seed"], set(games)))
        if len(visits) == 3:
            raise RuntimeError("reached matrix")
        assert (source, sl, rl) == ("two_slot", 11, 0)
        cell = measure(*args)
        queries = cell["regimes"]["seen_pairs"]["conditions"]["intact"]["per_query"]
        queries[0]["accuracy"] = 0.79
        return cell

    monkeypatch.setattr(cb, "measure_cell", record)
    with pytest.raises(RuntimeError, match="reached matrix"):
        cb.run_compose_bridge(cfg, backend(False), backend(True))
    assert visits[:2] == [(0, {("seen_pairs", 0)}), (1, {("seen_pairs", 0)})]
    assert visits[2] == (0, {("held_out_pairs", f) for f in range(1, 6)})
    for path in cb.output_paths(cfg)[2:]:
        assert json.loads(path.read_text())["seen_pairs_two_slot_at_least_0_80"] == [False, True]


def test_label_a_share_is_recorded_only():
    q = dict(accuracy=0.25, predicted_labels={"A": 0}, total=10)
    cb.block_preflight({"no_message": {"per_query": [q]}})
    assert q["label_A_share_at_least_0_75"] is False


def test_modal_label():
    q = dict(accuracy=0.25, predicted_labels={"A": 1, "B": 6, "C": 1}, total=8)
    cb.block_preflight({"no_message": {"per_query": [q]}})
    assert q["modal_label"] == "B"
    assert q["modal_label_tied"] is False
    assert q["modal_label_share"] == 0.75
    assert q["label_A_share_at_least_0_75"] is False


def test_modal_label_tied():
    q = dict(accuracy=0.25, predicted_labels={"A": 1, "B": 4, "C": 4, "D": 1}, total=10)
    cb.block_preflight({"no_message": {"per_query": [q]}})
    assert q["modal_label"] == "B"
    assert q["modal_label_tied"] is True
    assert q["modal_label_share"] == 0.4


@pytest.mark.parametrize("smoke", [False, True])
def test_both_order_profiles_and_folds(tmp_path, smoke):
    cfg = config(tmp_path, smoke=smoke, noun_orders="both")
    base = cfg.base_contexts
    items = cb.profiles(cfg.contexts, base_contexts=base)
    assert cfg.contexts == 2 * base
    for pair in range(len(cb.PAIRS)):
        for ctx in range(base):
            forward = items[pair * cfg.contexts + ctx]
            reverse = items[forward.id + base]
            assert replace(reverse, id=forward.id, group=ctx) == forward
            assert cb.sender_view(forward, cfg) is forward
            view = cb.sender_view(reverse, cfg)
            assert view.nouns == forward.nouns[::-1]
            assert view.colours == forward.colours[::-1]
    sender = backend(True)
    forward, reverse = [cb.queries(items, 0)[2 * i] for i in (0, base)]
    views = [cb.sender_query(row, cfg) for row in (forward, reverse)]
    for row, view in zip((forward, reverse), views, strict=True):
        assert view.correct_label == row.correct_label
        assert view.candidates == row.candidates
        assert view.prompt((True, True)).content.split("\nEnd\n")[1] == (
            row.prompt((True, True)).content.split("\nEnd\n")[1]
        )
    tokens = cb.token_ids(sender)
    prepared = cb.prepared(sender, views, (True, True), tokens, prefix=True)
    for i, row in enumerate(views):
        ids = prepared.batch.input_ids[i].tolist()
        end = int(prepared.sites["delimiter"][i])
        keys = [tokens[" " + word] for word in (*row.profile.nouns, *row.profile.colours)]
        a, b, x, y = [ids.index(token) for token in keys]
        assert a < x < b < y < end
        assert int(prepared.sites["first"][i]) == x
        assert int(prepared.sites["second"][i]) == y
    for seed in range(5):
        rows = cb.queries(items, seed)
        assert Counter(q.correct_label for q in rows) == dict.fromkeys(range(4), len(rows) // 4)
        splits = cb.splits(cfg, seed)
        key = ("seen_pairs", 0)
        seen = splits[key]
        last = 2 if smoke else 4
        held = set(range(base - last, base))
        assert set(seen.test_templates) == held | {c + base for c in held}
        assert set(seen.train_templates) == set(range(2 * base)) - set(seen.test_templates)
        folds = cb.axes(cfg, key, seen)
        assert len(folds) == min(base - last, cb.ridge.INNER_FOLDS)
        for _, tc, _, vc in folds:
            assert {c % base for c in tc}.isdisjoint(c % base for c in vc)
            assert {c for c in vc if c < base} == {c - base for c in vc if c >= base}
        for fold in range(1, 6):
            held_key = ("held_out_pairs", fold)
            for _, tc, _, vc in cb.axes(cfg, held_key, splits[held_key]):
                assert tc == vc == tuple(range(cfg.contexts))
    partitions = [list(p) for p in seen.inner_validation_templates]
    i, j = (next(i for i, c in enumerate(p) if c >= base) for p in partitions[:2])
    partitions[0][i], partitions[1][j] = partitions[1][j], partitions[0][i]
    with pytest.raises(RuntimeError, match="both orders"):
        cb.axes(cfg, key, replace(seen, inner_validation_templates=tuple(map(tuple, partitions))))


def test_object_indexed_components(tmp_path):
    cfg = config(tmp_path, noun_orders="both")
    first = torch.arange(16).reshape(16, 1)
    second = first + 100
    targets = torch.zeros(16, 2)
    bank = {("first", 11): first, ("second", 11): second}
    positional = cb.components("two_slot_positional", 11, bank, targets, cfg)
    indexed = cb.components("two_slot", 11, bank, targets, cfg)
    fixed = cb.components("two_slot", 11, bank, targets, replace(cfg, noun_orders="fixed"))
    assert fixed[0][0] is positional[0][0] is first
    assert fixed[1][0] is positional[1][0] is second
    for i in range(len(first)):
        order = int(i % cfg.contexts >= cfg.base_contexts)
        for slot in range(2):
            assert torch.equal(indexed[slot][0][i], positional[slot ^ order][0][i])


def test_extended_game_grid_keeps_draws(tmp_path, monkeypatch):
    draws = []
    for name in ("queries", "donor_maps", "splits"):
        original = getattr(cb, name)

        def record(*args, original=original, name=name):
            result = original(*args)
            draws.append((name, result))
            return result

        monkeypatch.setattr(cb, name, record)

    def run(cfg):
        draws.clear()
        sender, receiver = backend(True), backend(False)
        result = cb.run_compose_bridge(cfg, receiver, sender)
        assert result["complete"]
        assert result["batched_forwards"] == sender.model.calls + receiver.model.calls
        assert result["batched_forwards"] == result["planned_forwards"]["total"]
        assert result["game_alpha_grid"] == result["config"]["game_alphas"] == cfg.game_alphas
        seed = result["per_seed"][0]
        assert seed["controls"]["receiver_to_receiver"]["alpha"] == 0.1
        for cell in seed["cells"]:
            for regime in cell["regimes"].values():
                for selection in regime["selections"]:
                    for kind in ("game", "reconstruction"):
                        criterion = selection[kind]
                        assert set(criterion["inner_criterion_by_alpha"]) == set(
                            map(str, cfg.game_alphas)
                        )
                        assert criterion["alpha"] in cfg.game_alphas
                        assert criterion["grid_edge"] == (
                            criterion["alpha"] in (cfg.game_alphas[0], cfg.game_alphas[-1])
                        )
        return draws.copy()

    original_draws = run(config(tmp_path))
    extended_path = tmp_path / "extended"
    extended_path.mkdir()
    assert run(config(extended_path, game_alphas=EXTENDED_GAME_ALPHAS)) == original_draws


def test_both_orders_pipeline(tmp_path):
    cfg = config(
        tmp_path, noun_orders="both", game_alphas=EXTENDED_GAME_ALPHAS, receiver_blocks=(0,)
    )
    receiver, sender = backend(False), backend(True)
    result = cb.run_compose_bridge(cfg, receiver, sender)
    assert result["noun_orders"] == "both"
    assert result["complete"]
    assert result["batched_forwards"] == receiver.model.calls + sender.model.calls == 1358
    assert result["batched_forwards"] == result["planned_forwards"]["total"]
    seed = result["per_seed"][0]
    assert seed["planned_forwards"] == seed["batched_forwards"] == 1358
    assert seed["controls"]["full_text_sender_order"]["accuracy"] == 1
    order_control = seed["controls"]["full_text_sender_order"]["by_sender_order"]
    assert order_control["reversed"]["accuracy"] == 1
    assert seed["controls"]["no_message"]["modal_label"] == "A"
    assert {q["modal_label"] for q in seed["controls"]["no_message"]["per_query"]} == {"A"}
    assert seed["controls"]["receiver_to_receiver"]["alpha"] == 0.1
    assert {row["sender_order"] for row in seed["site_audit"]} == {"forward", "reversed"}
    reversed_site = next(r for r in seed["site_audit"] if r["sender_order"] == "reversed")
    assert reversed_site["sender"][cb.FIRST]["decoded_token"] == " blue"
    assert reversed_site["receiver_target"][cb.FIRST]["decoded_token"] == " red"
    assert {cell["source"] for cell in seed["cells"]} == set(cfg.sources)
    for cell in seed["cells"]:
        for regime, report in cell["regimes"].items():
            per_order_total = 240 if regime == "held_out_pairs" else 120
            for condition, stats in report["conditions"].items():
                assert stats["total"] == 2 * per_order_total
                assert stats["correct"] == sum(q["correct"] for q in stats["per_query"])
                by_order = stats["by_sender_order"]
                assert set(by_order) == {"forward", "reversed"}
                assert stats["correct"] == sum(s["correct"] for s in by_order.values())
                for order_name, order in by_order.items():
                    assert order["total"] == per_order_total
                    assert [q["total"] for q in order["per_query"]] == [per_order_total // 2] * 2
                    for q in order["per_query"]:
                        assert {"correct", "presence", "binding", "other_present_rate"} <= q.keys()
                        if condition == "no_message":
                            assert q["donor_follow_rate"] is None
                        else:
                            assert 0 <= q["donor_follow_rate"] <= 1
                    if cell["source"] == "two_slot" and condition == "intact":
                        assert order["accuracy"] == 1
                        if order_name == "reversed":
                            assert all(q["accuracy"] == 1 for q in order["per_query"])
                    if (
                        cell["source"] == "two_slot_positional"
                        and condition == "intact"
                        and order_name == "reversed"
                    ):
                        for q in order["per_query"]:
                            assert q["accuracy"] == 0
                            assert q["other_present_rate"] == 1
            for order, comparisons in report["paired"]["by_sender_order"].items():
                assert order in ("forward", "reversed")
                assert set(comparisons) == {"intact_minus_deranged", "intact_minus_no_message"}
                assert all(len(s["per_query"]) == 2 for s in comparisons.values())
    reversed_conditions = set()
    with gzip.open(cfg.rows_out, "rt") as fp:
        for line in fp:
            row = json.loads(line)
            expected = row["nouns"] if row["context"] < cfg.base_contexts else row["nouns"][::-1]
            assert row["sender_nouns"] == expected
            assert row["sender_order"] == (
                "forward" if row["context"] < cfg.base_contexts else "reversed"
            )
            assert row["receiver_nouns"] == (
                expected if row["condition"] == "full_text_sender_order" else row["nouns"]
            )
            if row["sender_order"] == "reversed":
                reversed_conditions.add(row["condition"])
    assert {"full_text_sender_order", "intact"} <= reversed_conditions
