"""CPU-only ridge and game tests with causal, slot-reading model doubles."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import ridge_bridge as ridge
from experiments.latent_bridge_zo import vocab_bridge as vocab
from experiments.latent_bridge_zo.episodes import LABELS
from experiments.latent_bridge_zo.graft import PreparedBatch


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_ridge_primal_dual_and_planted_map():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(24, 5, generator=generator, dtype=torch.float64)
    w = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    bias = torch.tensor([1.0, -2, 3], dtype=torch.float64)
    y = x @ w + bias
    a = ridge.ridge_fit(x, y, 1e-8, dual=False)
    b = ridge.ridge_fit(x, y, 1e-8, dual=True)
    torch.testing.assert_close(a.weight, b.weight, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(a.weight, w, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(a.predict(x), y, rtol=1e-7, atol=1e-7)
    assert all(v < ridge.SOLVER_TOL for v in ridge.solver_check(torch.device("cpu")).values())
    wide = x.T
    wide_w = (wide - wide.mean(0)).T @ w
    wide_y = wide @ wide_w + bias
    dual = ridge.ridge_fit(wide, wide_y, 1e-8)
    torch.testing.assert_close(dual.weight, wide_w, rtol=1e-7, atol=1e-7)


def test_rank_truncation_and_mean():
    w = torch.diag(torch.arange(10, 0, -1, dtype=torch.float64))
    model = ridge.Ridge(
        w, torch.arange(10, dtype=torch.float64), torch.ones(10, dtype=torch.float64)
    )
    versions = ridge.rank_versions(model, [8, 16, "full"])
    assert torch.linalg.matrix_rank(versions[8].weight) == 8
    torch.testing.assert_close(versions[8].weight, torch.diag(w.diag() * (torch.arange(10) < 8)))
    torch.testing.assert_close(versions[16].weight, w)
    torch.testing.assert_close(versions[8].predict(model.x_mean[None]), model.b[None])
    assert versions["full"] is model


def test_reduced_rank_matches_best_fitted_value_approximation():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(24, 5, generator=generator, dtype=torch.float64) * torch.arange(1, 6)
    y = torch.randn(24, 4, generator=generator, dtype=torch.float64) + 10
    model = ridge.ridge_fit(x, y, 0.1)
    fitted = model.predict(x) - model.b
    u, s, vh = torch.linalg.svd(fitted, full_matrices=False)
    versions = ridge.reduced_rank_versions(model, x, [1, 2, "full"])
    for r in (1, 2):
        version = versions[r]
        torch.testing.assert_close(version.predict(x) - model.b, (u[:, :r] * s[:r]) @ vh[:r])
        torch.testing.assert_close(version.weight, model.weight @ vh[:r].T @ vh[:r])
        assert torch.linalg.matrix_rank(version.weight) == r
    assert versions["full"] is model
    assert not torch.allclose(versions[1].weight, ridge.rank_versions(model, [1])[1].weight)


def test_centred_reconstruction_mean_only():
    mean = torch.tensor([100.0, 100.0], dtype=torch.float64)
    y = mean + torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    metrics = ridge.reconstruction(mean.expand_as(y), y, mean)
    assert metrics["r2_centred"] == pytest.approx(0)
    assert metrics["cosine_centred"] == 0
    assert metrics["relative_error_uncentred"] < 0.02
    assert metrics["cosine_uncentred"] > 0.99
    assert ridge.reconstruction(y, y, mean)["r2_centred"] == 1
    assert ridge.reconstruction(y, y, mean)["cosine_centred"] == 1
    assert ridge.reconstruction(mean[None], mean[None], mean)["r2_centred"] is None


def test_scale_diagnostics():
    x = torch.tensor([[0.0, 0.0], [2.0, 4.0]], dtype=torch.float64)
    y = torch.tensor([[2.0, 1.0], [4.0, 1.0]], dtype=torch.float64)
    assert ridge.scale_diagnostics(x, y) == pytest.approx(
        {
            "x_dimension_std_mean": 1.5,
            "x_dimension_std_std": 0.5,
            "y_dimension_std_mean": 0.5,
            "y_dimension_std_std": 0.5,
            "y_mean_norm_over_mean_centred_norm": np.sqrt(10),
        }
    )


def test_outer_and_inner_folds_are_name_disjoint():
    splits = ridge.make_splits(64, 24, np.random.default_rng(42))
    outer = splits["held_out_names"]
    assert len(outer) == 4
    assert sorted(n for split in outer for n in split.test_names) == list(range(64))
    x = torch.randn(64 * 24, 6, dtype=torch.float64)
    y = {0: torch.randn(64 * 24, 3, dtype=torch.float64), "embed": x[:, :2].clone()}
    for split in outer:
        assert set(split.train_names).isdisjoint(split.test_names)
        assert set(split.train_templates).isdisjoint(split.test_templates)
        assert len(split.test_templates) == 4
        assert set().union(*map(set, split.inner_validation_names)) == set(split.train_names)
        assert len(set().union(*map(set, split.inner_validation_names))) == sum(
            map(len, split.inner_validation_names)
        )
        expected = ridge.select_lambda(x, y, split, 24, [0.01, 1, 100])
        held_out = ridge.pair_indices(split.test_names, split.test_templates, 24, x.device)
        mutated_x = x.clone()
        mutated_x[held_out] = 100000
        mutated_y = {k: v.clone() for k, v in y.items()}
        for v in mutated_y.values():
            v[held_out] = -100000
        assert ridge.select_lambda(mutated_x, mutated_y, split, 24, [0.01, 1, 100]) == expected
    seen = splits["seen_names"][0]
    assert set(seen.test_names) == set(seen.train_names)
    assert set(seen.train_templates).isdisjoint(seen.test_templates)
    assert len(seen.test_templates) == 4
    assert not seen.inner_validation_names
    assert sorted(t for fold in seen.inner_validation_templates for t in fold) == sorted(
        seen.train_templates
    )
    held_out = ridge.pair_indices(seen.test_names, seen.test_templates, 24, x.device)
    expected = ridge.select_lambda(x, y, seen, 24, [0.01, 1, 100])
    x[held_out] = 100000
    for v in y.values():
        v[held_out] = -100000
    assert ridge.select_lambda(x, y, seen, 24, [0.01, 1, 100]) == expected


@pytest.mark.parametrize("width", [3, 50])
@pytest.mark.parametrize("regime", ridge.REGIMES)
def test_lambda_path_agrees_with_direct_ridge(width, regime):
    split = ridge.make_splits(16, 8, np.random.default_rng(42))[regime][0]
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(128, width, generator=generator, dtype=torch.float64)
    targets = {0: torch.randn(128, 3, generator=generator, dtype=torch.float64)}
    alphas = [0.01, 1.0, 100.0]
    selected = ridge.select_lambda(x, targets, split, 8, alphas)[0]
    direct = []
    for alpha in alphas:
        square_errors = []
        by_template = regime == "seen_names"
        for fold in (
            split.inner_validation_templates if by_template else split.inner_validation_names
        ):
            train_names = (
                split.train_names
                if by_template
                else [n for n in split.train_names if n not in fold]
            )
            valid_names = split.train_names if by_template else fold
            train_templates = (
                [t for t in split.train_templates if t not in fold]
                if by_template
                else split.train_templates
            )
            valid_templates = fold if by_template else split.train_templates
            train = ridge.pair_indices(train_names, train_templates, 8, x.device)
            valid = ridge.pair_indices(valid_names, valid_templates, 8, x.device)
            y = targets[0]
            xc = x[train] - x[train].mean(0)
            penalty = alpha * float(xc.square().sum() / width)
            model = ridge.ridge_fit(x[train], y[train], penalty)
            error = ridge.reconstruction(model.predict(x[valid]), y[valid], model.b)[
                "relative_error_uncentred"
            ]
            square_errors.append(error**2)
        direct.append(float(np.sqrt(np.mean(square_errors))))
    assert selected["inner_relative_errors"] == pytest.approx(direct)
    best = int(np.argmin(direct))
    assert selected["alpha"] == alphas[best]
    train = ridge.pair_indices(split.train_names, split.train_templates, 8, x.device)
    xc = x[train] - x[train].mean(0)
    assert selected["lambda"] == pytest.approx(alphas[best] * float(xc.square().sum() / width))
    assert selected["lambda_at_grid_edge"] == (best in (0, 2))


def test_lambda_edge_and_scale_invariance():
    split = ridge.make_splits(16, 8, np.random.default_rng(4))["seen_names"][0]
    x = torch.randn(128, 4, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    alphas = ridge.ALPHAS
    assert alphas[0] == 1e-6 and alphas[-1] == 1000
    y = {0: x.clone()}
    original = ridge.select_lambda(x, y, split, 8, alphas)[0]
    scaled = ridge.select_lambda(x * 10, y, split, 8, alphas)[0]
    assert original["alpha"] == alphas[0] and original["lambda_at_grid_edge"] is True
    assert scaled["alpha"] == original["alpha"]
    assert scaled["lambda"] == pytest.approx(original["lambda"] * 100)
    assert scaled["inner_relative_errors"] == pytest.approx(original["inner_relative_errors"])
    limited = ridge.select_lambda(x, y, split, 8, [1e-8, 1e-6, 1e-4])[0]
    assert limited["lambda_at_grid_edge"] == (limited["alpha"] in (1e-8, 1e-4))


def test_source_has_exactly_one_name():
    assert len(ridge.TEMPLATES) >= 24
    for name in ridge.CANDIDATE_NAMES:
        for template in ridge.TEMPLATES:
            source = template.format(name=name)
            assert len(re.findall(rf"\b{re.escape(name)}\b", source, flags=re.IGNORECASE)) == 1
            assert template.index("{name}") > 0 and template.split("{name}")[0].endswith(" ")


class ToyTokenizer:
    pad_token_id = 0

    def __init__(self):
        words = set(
            re.findall(
                r"\w+|[^\w\s]",
                " ".join(ridge.TEMPLATES).format(name="placeholder")
                + " Which option is the target? Answer with one letter. user: assistant:",
            )
        )
        tokens = ["[PAD]", *LABELS, "someone", " someone"]
        tokens += [spelling for name in ridge.CANDIDATE_NAMES for spelling in (name, " " + name)]
        tokens += sorted(words - set(tokens))
        self.vocab = {token: i for i, token in enumerate(tokens)}
        self.tokens = tokens

    def get_vocab(self):
        return self.vocab.copy()

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        ids, offsets = [], []
        for match in re.finditer(r"\w+|[^\w\s]", text):
            token = match.group()
            start = match.start()
            if start and text[start - 1] == " " and " " + token in self.vocab:
                token = " " + token
                start -= 1
            ids.append(self.vocab[token])
            offsets.append((start, match.end()))
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text, *, add_special_tokens):
        return self(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)[
            "input_ids"
        ]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)


def test_name_filter():
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {
                " Ann": [1],
                " Anna": [2],
                " ANN": [3],
                " Bob": [4],
                " Carol": [5, 6],
                " Dave": [7],
                " Eve": [8],
                " David": [9],
            }[text]

        def decode(self, ids):
            return {1: " Ann", 2: " Anna", 3: " ANN", 4: " Bob", 7: "Dave", 8: " Eve", 9: " David"}[
                ids[0]
            ]

    candidates = ["Ann", "Anna", "ANN", "Bob", "Carol", "Dave", "Eve", "David"]
    assert ridge.filter_names(Tokenizer(), candidates, 4) == {
        "Ann": 1,
        "Bob": 4,
        "Eve": 8,
        "David": 9,
    }
    with pytest.raises(RuntimeError, match="Only 4 eligible names"):
        ridge.filter_names(Tokenizer(), candidates, 5)


@pytest.mark.parametrize("regime", ridge.REGIMES)
def test_derangements_and_balanced_candidates(regime):
    names = list(ridge.filter_names(ToyTokenizer()))[:64]
    rng = np.random.default_rng(4)
    splits = ridge.make_splits(len(names), 24, rng)[regime]
    rows, donors, candidate_donors = ridge.game_rows(names, splits, rng)
    assert len(donors) == 4
    for n, name in enumerate(names):
        own = rows[4 * n : 4 * n + 4]
        assert {e.correct_label for e in own} == set(range(4))
        fold = next(s for s in splits if n in s.test_names)
        assert len({e.source for e in own}) == 4
        assert tuple(e.template for e in own) == fold.test_templates
        assert set(fold.train_templates).isdisjoint(fold.test_templates)
        for j, e in enumerate(own):
            i = 4 * n + j
            assert e.target == name and e.correct_label == (n + j) % 4
            assert set(e.candidates) <= {names[k] for k in fold.test_names}
            assert len({d[i] for d in donors}) == 4
            assert all(
                d[i] // 4 != n and d[i] // 4 in fold.test_names and d[i] % 4 == j for d in donors
            )
            assert rows[candidate_donors[i]].target in set(e.candidates) - {name}
            assert rows[candidate_donors[i]].template == e.template
    assert all(sorted(d) == list(range(len(rows))) for d in donors)


def test_logp_delta_and_name_cluster_contrast():
    rows = [
        ridge.Episode("Alice", ("Alice", "Bob", "Carol", "David"), 0),
        ridge.Episode("Alice", ("Bob", "Alice", "Carol", "David"), 0),
        ridge.Episode("Bob", ("Alice", "Bob", "Carol", "David"), 0),
    ]
    baseline = torch.zeros(3, 4)
    intact = torch.tensor([[2.0, 0, 0, 0], [0, 2, 0, 0], [0, 2, 0, 0]])
    deranged = torch.tensor([[0.0, 2, 0, 0], [2, 0, 0, 0], [2, 0, 0, 0]])
    mixed = torch.stack((deranged, intact))
    summary = ridge.summarize(intact, baseline, rows)
    expected = float(torch.tensor([2.0, 0, 0, 0], dtype=torch.float64).log_softmax(0)[0])
    assert summary["accuracy"] == 1
    assert summary["predicted_labels"] == [1, 2, 0, 0]
    assert summary["logp_correct"] == pytest.approx(expected)
    assert summary["delta_logp_vs_no_message"] == pytest.approx(expected + np.log(4))
    assert summary["delta_accuracy_vs_no_message"] == pytest.approx(2 / 3)
    bad = ridge.summarize(deranged, baseline, rows, donor_names=[["Bob", "Bob", "Alice"]])
    assert bad["donor_follow_rate"] == 1
    contrast = ridge.paired(intact, mixed, rows)
    assert contrast["accuracy"] == 0.5
    assert contrast["logp_correct"] == pytest.approx(1.0)
    assert [v["name"] for v in contrast["per_name_means"]] == ["Alice", "Bob"]
    assert all(
        v["accuracy"] == 0.5 and v["logp_correct"] == pytest.approx(1)
        for v in contrast["per_name_means"]
    )


class Accumulate(nn.Module):
    def forward(self, hidden: Tensor):
        return hidden.cumsum(dim=1), "auxiliary"


class ReadSlot(nn.Module):
    """Use the first name/filler slot and candidates; output label scores at final position."""

    def forward(self, hidden, input_ids, vocab_ids, names):
        row = torch.arange(len(input_ids))
        slots = torch.isin(
            input_ids, torch.tensor([vocab_ids[" " + name] for name in (*names, "someone")])
        )
        slot = slots.long().argmax(dim=-1)
        message = hidden[row, slot, : len(names)]
        logits = []
        for label in LABELS:
            index = (input_ids == vocab_ids[label]).long().argmax(-1) + 2
            candidate = hidden[row, index, : len(names)]
            score = (message * candidate).sum(-1)
            logits.append(torch.where(score > 0.5, score * 10, 0.0))
        output = hidden.clone()
        output[:, -1] = 0
        output[:, -1, :4] = torch.stack(logits, dim=-1)
        return output


class ToyModel(nn.Module):
    def __init__(self, tokenizer, sender):
        super().__init__()
        self.sender = sender
        self.vocab = tokenizer.vocab
        self.names = tuple(ridge.CANDIDATE_NAMES)
        width = len(self.names) + (1 if sender else 2)
        self.embedding = nn.Embedding(len(self.vocab), width)
        self.head = nn.Linear(width, len(self.vocab), bias=False)
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(24 if sender else 28)])
        if sender:
            self.blocks[0] = Accumulate()
        else:
            self.blocks[5] = ReadSlot()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        with torch.no_grad():
            self.embedding.weight.zero_()
            for i, name in enumerate(self.names):
                self.embedding.weight[self.vocab[" " + name], i] = 1 if sender else 2
            self.embedding.weight[self.vocab["assistant"], -1] = 1
            self.head.weight.zero_()
            for i, label in enumerate(LABELS):
                self.head.weight[self.vocab[label], i] = 1
        self.calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def forward(self, *, input_ids, output_hidden_states=False, **kwargs):
        self.calls += 1
        hidden = self.embedding(input_ids)
        states = [hidden]
        for block in self.blocks:
            if isinstance(block, ReadSlot):
                hidden = block(hidden, input_ids, self.vocab, self.names)
            else:
                hidden = block(hidden)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
            states.append(hidden)
        return SimpleNamespace(logits=self.head(hidden[:, -1:]), hidden_states=tuple(states))


class ToyBackend:
    def __init__(self, sender):
        self.tokenizer = ToyTokenizer()
        self.model = ToyModel(self.tokenizer, sender).eval().requires_grad_(False)
        self.blocks = list(self.model.blocks)
        self.device = torch.device("cpu")
        self.label_ids = tuple(self.tokenizer.vocab[label] for label in LABELS)
        self.last_logits_kwargs = {}

    def render(self, content):
        return f"user: {content}\nassistant:"

    def metadata(self):
        return {"width": self.model.embedding.embedding_dim}

    def prepare(self, contents):
        prompts = []
        for content in contents:
            ids = tuple(self.tokenizer.encode(self.render(content), add_special_tokens=False))
            prompts.append(vocab.LocatedPrompt(self.render(content), ids, 0, 0))
        batch = vocab.token_batch(self, prompts)
        return PreparedBatch(
            lambda: vocab.receiver_forward(self, batch),
            lambda: self.model(input_ids=batch.ids, output_hidden_states=True).hidden_states,
        )


def config(tmp_path: Path, *, rows=False):
    for name in ("receiver", "sender"):
        model_path = tmp_path / name
        model_path.mkdir()
        (model_path / "tokenizer.json").write_text("{}")
    return ridge.Config(
        str(tmp_path / "receiver"),
        str(tmp_path / "sender"),
        "a" * 40,
        "b" * 40,
        str(tmp_path / "result.json"),
        seeds=(0,),
        device="cpu",
        smoke=True,
        rows_out=str(tmp_path / "rows.jsonl.gz") if rows else None,
    )


@pytest.mark.parametrize("regime", ridge.REGIMES)
def test_fit_training_statistics_unchanged_under_test_mutation(tmp_path, regime):
    c = config(tmp_path)
    splits = ridge.make_splits(16, 8, np.random.default_rng(42))[regime]
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(128, 10, generator=generator, dtype=torch.float64) + 10
    y = {0: torch.randn(128, 9, generator=generator, dtype=torch.float64) + 20}
    before, vectors, _ = ridge.fit_source(c, x, y, splits, 16, np.random.default_rng(2))
    split = splits[0]
    train = ridge.pair_indices(split.train_names, split.train_templates, 8, x.device)
    test = ridge.pair_indices(split.test_names, split.test_templates, 8, x.device)
    # Mutate every excluded row except one untouched test probe. This includes
    # held-out names on training templates and training names on held-out templates.
    excluded = torch.ones(len(x), dtype=torch.bool)
    excluded[train] = False
    excluded[test[0]] = False
    mutated_x, mutated_y = x.clone(), {0: y[0].clone()}
    mutated_x[excluded] += 1e5
    mutated_y[0][excluded] -= 2e5
    after, mutated_vectors, _ = ridge.fit_source(
        c, mutated_x, mutated_y, splits, 16, np.random.default_rng(2)
    )
    a, b = before[0][0], after[0][0]
    for key in ("alpha", "lambda", "inner_relative_errors", "scale_diagnostics"):
        assert a[key] == b[key]
    for rank in c.ranks:
        for method in ("reduced_rank", "svd_of_weight"):
            assert a["ranks"][str(rank)][method]["train"] == b["ranks"][str(rank)][method]["train"]
        index = split.test_names[0] * 4
        torch.testing.assert_close(vectors[0, rank][index], mutated_vectors[0, rank][index])


def test_smoke_end_to_end_and_controls(tmp_path: Path):
    c = config(tmp_path, rows=True)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    result = ridge.run_ridge_bridge(c, receiver, sender)
    assert result["complete"] is True
    assert result["completed_seeds"] == [0]
    assert result["batched_forwards"] == receiver.model.calls + sender.model.calls == 551
    assert result["planned_batched_forwards"]["total"] == 551
    assert result["rows_partial"] is False
    assert result["x_positive_control"] is True
    assert result["x_positive_control_by_sender_block"] == {
        "23": [{"seed": 0, "accuracy": 1.0, "holds": True}]
    }
    assert all(v == 0 for v in result["checks"]["question_invariance"]["max_errors"].values())
    assert result["checks"]["graft_suite"]["zero_change"] > 0
    seed = result["per_seed"][0]
    assert seed["batched_forwards"] == 520
    assert set(seed["regimes"]) == set(ridge.REGIMES)
    for regime, report in seed["regimes"].items():
        assert len(report["cells"]) == 4
        assert report["checks"]["raw_name_max_abs_error"] == 0
        assert report["checks"]["shifted_min_abs_error"] > 0
        assert report["checks"]["text_accuracy"] == 1
        for cell in report["cells"]:
            for rank, game in cell["game"].items():
                assert set(game["conditions"]) == {
                    "intact",
                    "deranged",
                    "deranged_in_candidates",
                    "native",
                    "mean_only",
                    "shuffled_fit",
                    "text",
                    "no_message",
                    "literal",
                }
                conditions = game["conditions"]
                assert conditions["native"]["accuracy"] == conditions["text"]["accuracy"] == 1
                assert (
                    conditions["mean_only"]["accuracy"]
                    == conditions["no_message"]["accuracy"]
                    == 0.25
                )
                assert conditions["deranged"]["total"] == 1024
                assert conditions["deranged_in_candidates"]["donor_present"] == 256
                assert conditions["deranged_in_candidates"]["total"] == 256
                assert len(game["paired_intact_minus_deranged"]["per_name_means"]) == 64
                if regime == "held_out_names":
                    assert conditions["shuffled_fit"]["accuracy"] == 0.25
                    assert conditions["intact"]["accuracy"] == 0.25
                elif rank == "full":
                    assert conditions["intact"]["accuracy"] == 1
                if regime == "seen_names":
                    assert conditions["shuffled_fit"]["accuracy"] == pytest.approx(0.25, abs=0.07)
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert partial["complete"] is False and partial["completed_seeds"] == [0]
    assert "in_progress" not in partial
    vocab.write_final(c.out, result)
    final = json.loads(Path(c.out).read_text())
    assert final["complete"] is True
    assert '"candidates"' not in json.dumps(final)
    assert '"predicted_label"' not in json.dumps(final)
    with gzip.open(c.rows_out, "rt") as stream:
        records = [json.loads(line) for line in stream]
        first = records[0]
        assert {
            "candidates",
            "target",
            "correct_label",
            "logp_correct",
            "predicted_label",
        } <= first.keys()
    assert records[-1] == {"seed_complete": 0}
    data = records[:-1]
    shared = [
        r
        for r in data
        if r["condition"] in ("text", "no_message", "literal", "native", "mean_only")
    ]
    assert len(shared) == 2 * 256 * (3 + 2 * len(c.target_layers))
    assert all("fold" in r and "site" not in r and "rank" not in r for r in shared)
    assert len(
        {
            (
                r["regime"],
                r["fold"],
                r["condition"],
                r.get("target_layer"),
                r["target"],
                r["template"],
            )
            for r in shared
        }
    ) == len(shared)
    assert all(
        r["donor"] in r["candidates"] and r["donor"] != r["target"]
        for r in data
        if r["condition"] == "deranged_in_candidates"
    )
    assert ridge.planned_forwards(replace(c, smoke=False, seeds=(0, 1, 2, 3, 4)), 144) == {
        "shared_capture": 162,
        "shared_graft_checks": 7,
        "per_seed": 8298,
        "total": 41659,
    }


def test_text_accuracy_blocks_before_native(tmp_path):
    c = config(tmp_path, rows=True)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    with torch.no_grad():
        head = receiver.model.head.weight
        head[list(receiver.label_ids)] = head[list(receiver.label_ids)].roll(1, dims=0)
    with pytest.raises(RuntimeError, match="Text accuracy failed: 0.0"):
        ridge.run_ridge_bridge(c, receiver, sender)
    partial = json.loads(Path(c.out + ".partial").read_text())
    checks = partial["in_progress"]["regimes"]["held_out_names"]["checks"]
    assert checks["text_accuracy"] == 0
    assert checks["native_accuracy"] == {}
    assert partial["rows_partial"] is True
    assert not partial["complete"]


def test_existing_rows_output_stops_before_model_load(tmp_path, monkeypatch):
    c = config(tmp_path, rows=True)
    Path(c.rows_out).touch()
    monkeypatch.setattr(ridge, "HFBackend", lambda *args: pytest.fail("model loaded"))
    with pytest.raises(FileExistsError, match="rows.jsonl.gz"):
        ridge.main(
            [
                "--receiver",
                c.receiver,
                "--sender",
                c.sender,
                "--receiver-rev",
                c.receiver_rev,
                "--sender-rev",
                c.sender_rev,
                "--out",
                c.out,
                "--rows-out",
                c.rows_out,
            ]
        )


def test_partial_rows_have_only_completed_seed_markers(tmp_path, monkeypatch):
    c = replace(config(tmp_path, rows=True), seeds=(0, 1))
    receiver, sender = ToyBackend(False), ToyBackend(True)
    original = ridge.score_cell

    def fail_on_second_seed(receiver, game, layer, vectors, shuffled, context, output):
        if context["seed"] == 1:
            raise RuntimeError("Injected scoring failure")
        return original(receiver, game, layer, vectors, shuffled, context, output)

    monkeypatch.setattr(ridge, "score_cell", fail_on_second_seed)
    with pytest.raises(RuntimeError, match="Injected scoring failure"):
        ridge.run_ridge_bridge(c, receiver, sender)
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert partial["rows_partial"] is True
    assert partial["completed_seeds"] == [0]
    assert partial["in_progress"]["seed"] == 1
    with gzip.open(c.rows_out, "rt") as stream:
        records = [json.loads(line) for line in stream]
    assert [r for r in records if "seed_complete" in r] == [{"seed_complete": 0}]
    assert any(r.get("seed") == 1 for r in records)


def test_fingerprint_mismatch_aborts_before_forward(tmp_path):
    c = config(tmp_path)
    (Path(c.sender) / "tokenizer.json").write_text("different")
    receiver, sender = ToyBackend(False), ToyBackend(True)
    with pytest.raises(RuntimeError, match="Tokenizer fingerprints differ"):
        ridge.run_ridge_bridge(c, receiver, sender)
    assert receiver.model.calls == sender.model.calls == 0
    result = json.loads(Path(c.out + ".partial").read_text())
    assert result["complete"] is False
    assert result["failure"]["step"] == "tokenizer"
