"""Six-colour CPU decoder and end-to-end checks for the pair-holdout bridge."""

import gzip
import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.latent_bridge_zo import compose_bridge as cb
from tests.test_latent_bridge_zo_twoobj import toy_receiver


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
    assert m["presence"] == 0.75
    assert m["binding"] == pytest.approx(1 / 3)
    assert m["other_present_rate"] == 0.5
    p = cb.paired(logits, logits, rows)
    assert p["n_clusters"] == 2 and p["accuracy"]["bootstrap_ci95"] == [0, 0]


def test_counts_default_and_smoke(tmp_path):
    default = config(tmp_path, smoke=False, seeds=tuple(range(5)))
    assert cb.planned_forwards(default)["total"] == 33315
    assert cb.planned_forwards(config(tmp_path))["total"] == 388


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

    def checked_selection(receiver, parts, layer, games):
        for train, validation in games:
            assert set(train.tolist()).isdisjoint(validation.ids.tolist())
            assert set(train.tolist()).union(validation.ids.tolist()) == allowed()
            assert {q.profile.id for q in validation.rows} == set(validation.ids.tolist())
        return select(receiver, parts, layer, games)

    def checked_fit(parts, train, alpha):
        assert set(train.tolist()) == allowed()
        actual_fits.append(alpha)
        return fit(parts, train, alpha)

    monkeypatch.setattr(cb, "select_game_lambda", checked_selection)
    monkeypatch.setattr(cb, "fit_predict", checked_fit)
    result = cb.run_compose_bridge(cfg, receiver, sender)
    assert len(actual_fits) == 19
    assert sender.model.calls + receiver.model.calls == result["batched_forwards"] == 388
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
        for comparison in held["paired"].values():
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


@pytest.mark.parametrize("name", ["native_R0", "no_message"])
def test_failed_controls(name):
    q = dict(accuracy=0.5, predicted_labels={"A": 10}, total=10)
    report = dict(per_query=[q, q])
    with pytest.raises(RuntimeError, match="Blocking"):
        cb.block_preflight({name: report})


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
