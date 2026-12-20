"""CPU-only ridge and game tests with causal, slot-reading model doubles."""

from __future__ import annotations

import gzip
import inspect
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

EXTENDED_GAME_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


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


def test_held_out_reconstruction_can_be_worse_than_mean_only():
    mean = torch.tensor([100.0, 100.0], dtype=torch.float64)
    train_x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    model = ridge.ridge_fit(train_x, mean + train_x, 1e-8)
    held_out_x = train_x * 0.5
    y = mean - held_out_x
    torch.testing.assert_close(model.b, mean)
    fitted = ridge.reconstruction(model.predict(held_out_x), y, model.b)
    assert fitted["r2_centred"] == pytest.approx(-3)
    assert fitted["cosine_centred"] == pytest.approx(-1)
    metrics = ridge.reconstruction(model.b.expand_as(y), y, model.b)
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
    direct, centred = [], []
    for alpha in alphas:
        square_errors, centred_square_errors = [], []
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
            residual = (model.predict(x[valid]) - y[valid]).norm()
            square_errors.append(float((residual / y[valid].norm()).square()))
            centred_square_errors.append(float((residual / (y[valid] - model.b).norm()).square()))
        direct.append(float(np.sqrt(np.mean(square_errors))))
        centred.append(float(np.sqrt(np.mean(centred_square_errors))))
    assert selected["inner_relative_errors"] == pytest.approx(direct)
    assert selected["inner_relative_errors_centred"] == pytest.approx(centred)
    best = int(np.argmin(centred))
    original_best = int(np.argmin(direct))
    assert selected["uncentred_argmin_alpha"] == alphas[original_best]
    assert selected["lambda_selection_criterion"] == (
        "centred" if original_best != best else "uncentred"
    )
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
    assert scaled["inner_relative_errors_centred"] == pytest.approx(
        original["inner_relative_errors_centred"]
    )
    limited = ridge.select_lambda(x, y, split, 8, [1e-8, 1e-6, 1e-4])[0]
    assert limited["lambda_at_grid_edge"] == (limited["alpha"] in (1e-8, 1e-4))


def test_lambda_selection_switches_only_when_centred_argmin_changes():
    split = ridge.make_splits(16, 8, np.random.default_rng(42))["seen_names"][0]
    generator = torch.Generator().manual_seed(8)
    x = torch.randn(128, 3, generator=generator, dtype=torch.float64)
    y = torch.randn(128, 2, generator=generator, dtype=torch.float64) + x[:, :2] * 0.3 + 10
    selected = ridge.select_lambda(x, {0: y}, split, 8, ridge.ALPHAS)[0]
    assert selected["uncentred_argmin_alpha"] == 10.0
    assert selected["alpha"] == 100.0
    assert selected["lambda_selection_criterion"] == "centred"
    constant = ridge.select_lambda(x, {0: torch.ones_like(y)}, split, 8, ridge.ALPHAS)[0]
    assert constant["inner_relative_errors_centred"] is None
    assert constant["alpha"] == constant["uncentred_argmin_alpha"]
    assert constant["lambda_selection_criterion"] == "uncentred"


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
    donor_baseline = torch.tensor([[0.0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    bad = ridge.summarize(deranged, donor_baseline, rows, donor_names=[["Bob", "Bob", "Alice"]])
    assert bad["donor_follow_rate"] == 1
    assert bad["donor_follow_rate_no_message"] == pytest.approx(2 / 3)
    across_draws = ridge.summarize(
        mixed, donor_baseline, rows, donor_names=[["Bob", "Bob", "Alice"], ["Zoe", "Carol", "Zoe"]]
    )
    assert across_draws["rows"] == 3 and across_draws["draws"] == 2
    assert across_draws["donor_present"] == 4
    assert across_draws["donor_follow_rate"] == pytest.approx(3 / 4)
    assert across_draws["donor_follow_rate_no_message"] == pytest.approx(3 / 4)
    absent = ridge.summarize(deranged, baseline, rows, donor_names=[["Zoe"] * len(rows)])
    assert absent["donor_follow_rate_no_message"] is None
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
    permutations = ridge.training_derangements(splits, np.random.default_rng(2))
    before, vectors, shuffled = ridge.fit_source(c, x, y, splits, 16, permutations)
    for fold, split in enumerate(splits):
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
        after, mutated_vectors, mutated_shuffled = ridge.fit_source(
            c, mutated_x, mutated_y, splits, 16, permutations
        )
        a, b = before[0][fold], after[0][fold]
        for key in (
            "alpha", "lambda", "inner_relative_errors", "inner_relative_errors_centred",
            "lambda_selection_criterion", "scale_diagnostics",
        ):
            assert a[key] == b[key]
        for rank in c.ranks:
            for method in ("reduced_rank", "svd_of_weight"):
                assert (
                    a["ranks"][str(rank)][method]["train"]
                    == b["ranks"][str(rank)][method]["train"]
                )
            index = split.test_names[0] * 4
            torch.testing.assert_close(vectors[0, rank][index], mutated_vectors[0, rank][index])
            torch.testing.assert_close(shuffled[0, rank][index], mutated_shuffled[0, rank][index])


def test_game_mean_only_is_fold_fitted_bias(tmp_path, monkeypatch):
    c = config(tmp_path)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    eligible = ridge.filter_names(receiver.tokenizer)
    names = list(eligible)[:ridge.MIN_NAMES]
    x_cache, y = ridge.capture_pairs(c, receiver, sender, names, {})
    x = x_cache["name_last_token", 23]
    original = ridge.score_vectors
    captured = []

    def record(receiver, carriers, vectors, layer):
        captured.append((layer, vectors.clone()))
        return original(receiver, carriers, vectors, layer)

    monkeypatch.setattr(ridge, "score_vectors", record)
    rng = np.random.default_rng(42)
    all_splits = ridge.make_splits(len(names), len(c.templates), rng)
    for regime, splits in all_splits.items():
        captured.clear()
        ridge.prepare_game(c, receiver, names, eligible, splits, y, rng, {})
        for layer, vectors in captured[1::2]:
            for split in splits:
                train = ridge.pair_indices(
                    split.train_names, split.train_templates, len(c.templates), x.device
                )
                model = ridge.ridge_fit(x[train], y[layer][train], 0.1)
                indices = ridge.game_indices(split.test_names, x.device)
                expected = model.b.to(vectors.dtype).expand_as(vectors[indices])
                torch.testing.assert_close(vectors[indices], expected, rtol=0, atol=0)
                if regime == "held_out_names":
                    assert not torch.allclose(model.b, y[layer].double().mean(0))


def test_smoke_end_to_end_and_controls(tmp_path: Path, monkeypatch):
    c = config(tmp_path, rows=True)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    original_score_cell = ridge.score_cell
    grafted = {}

    def record_vectors(receiver, game, layer, vectors, shuffled, context, output):
        native = receiver.model.get_input_embeddings()(
            torch.tensor([receiver.tokenizer.vocab[" " + row.target] for row in game.rows])
        )
        dtype = native.dtype
        # The toy block-0 state is identical to its native embedding.
        norms = ridge.norm_diagnostics(vectors.to(dtype), native)
        fold_norms = [
            ridge.norm_diagnostics(vectors[mask].to(dtype), native[mask])
            for fold in sorted(set(game.folds))
            for mask in [torch.tensor(game.folds) == fold]
        ]
        key = tuple(
            context[k] for k in ("regime", "site", "target_layer", "selection_mode", "rank")
        )
        grafted[key] = (norms, fold_norms)
        return original_score_cell(receiver, game, layer, vectors, shuffled, context, output)

    monkeypatch.setattr(ridge, "score_cell", record_vectors)
    result = ridge.run_ridge_bridge(c, receiver, sender)
    assert result["complete"] is True
    assert result["completed_seeds"] == [0]
    assert result["batched_forwards"] == receiver.model.calls + sender.model.calls == 1255
    assert result["planned_batched_forwards"]["total"] == 1255
    assert result["rows_partial"] is False
    assert result["schema_version"] == 4
    assert result["selection_modes"] == ridge.SELECTION_MODES
    assert result["game_alpha_grid"] == result["config"]["game_alphas"] == ridge.GAME_ALPHAS
    assert result["native_accuracy_by_seed"] == [
        {"seed": 0, "regime": regime, "0": 1.0, "embed": 1.0}
        for regime in ridge.REGIMES
    ]
    assert set(result["site_definitions"]) == set(vocab.SITES)
    audit = result["tokenization_audit"]
    assert len(audit) == 3
    for row in audit:
        assert row["sender_sites"]["name_last_token"]["decoded_token"] == " " + row["target"]
        assert row["sender_sites"]["final_token"]["decoded_token"] == ":"
    assert result["x_positive_control"] is True
    assert result["x_positive_control_by_sender_block"] == {
        "23": [{"seed": 0, "accuracy": 1.0, "holds": True}]
    }
    assert all(v == 0 for v in result["checks"]["question_invariance"]["max_errors"].values())
    assert result["checks"]["graft_suite"]["zero_change"] > 0
    assert result["game_ranks"] == result["reconstruction_ranks"] == (8, "full")
    assert result["map_weight_parameters"]["includes_bias"] is False
    assert result["map_weight_parameters"]["includes_x_mean"] is False
    seed = result["per_seed"][0]
    assert seed["batched_forwards"] == 1224
    assert seed["fit_wall_time_seconds"] > 0
    assert seed["forward_wall_time_seconds"] > 0
    assert (
        seed["fit_wall_time_seconds"] + seed["forward_wall_time_seconds"]
        <= seed["wall_time_seconds"]
    )
    assert seed["batched_forwards_per_second"] == 1224 / seed["forward_wall_time_seconds"]
    assert set(seed["regimes"]) == set(ridge.REGIMES)
    for regime, report in seed["regimes"].items():
        assert len(report["cells"]) == 4
        assert report["checks"]["raw_name_max_abs_error"] == 0
        assert report["checks"]["shifted_min_abs_error"] > 0
        assert report["checks"]["text_accuracy"] == 1
        assert set(report["shared_controls"]) == {"0", "embed"}
        for cell in report["cells"]:
            shared = report["shared_controls"][cell["shared_controls_ref"]]
            assert cell["shared_controls_ref"] == str(cell["target_layer"])
            assert set(shared) == {"native", "mean_only", "text", "no_message", "literal"}
            assert shared["native"]["accuracy"] == shared["text"]["accuracy"] == 1
            assert shared["mean_only"]["accuracy"] == shared["no_message"]["accuracy"] == 0.25
            reconstruction = cell["selection_modes"]["reconstruction"]
            if regime == "held_out_names":
                assert [fit["fold"] for fit in reconstruction["held_out_name_folds"]] == [
                    0, 1, 2, 3,
                ]
                assert "seen_names_fit" not in cell
            else:
                assert "fold" not in reconstruction["seen_names_fit"]
                assert "held_out_name_folds" not in cell
            assert set(cell["selection_modes"]) == set(ridge.SELECTION_MODES)
            fit_key = "held_out_name_folds" if regime == "held_out_names" else "seen_names_fit"
            assert cell[fit_key] == f"selection_modes.reconstruction.{fit_key}"
            assert cell["game"] == "selection_modes.reconstruction.game"
            for mode, selection in cell["selection_modes"].items():
                fits = selection[fit_key] if regime == "held_out_names" else [selection[fit_key]]
                grid = ridge.ALPHAS if mode == "reconstruction" else ridge.GAME_ALPHAS
                for fit in fits:
                    assert fit["alpha"] in grid
                    assert fit["lambda_at_grid_edge"] == (fit["alpha"] in (grid[0], grid[-1]))
                    assert set(fit["inner_criterion_by_alpha"]) == set(map(str, grid))
                    assert fit["inner_best_second_gap"] >= 0
                    assert set(fit["norm_diagnostics"]) == {"8", "full"}
                    if mode == "game":
                        assert fit["lambda_selection_criterion"] == "mean_logp_correct_intact"
                        vals = fit["inner_criterion_by_alpha"]
                        assert fit["alpha"] == min(grid, key=lambda a: (-vals[str(a)], a))
                    for norms in fit["norm_diagnostics"].values():
                        assert norms["mean_native_l2_norm"] == 2
                        assert norms["predicted_native_norm_ratio"] == pytest.approx(
                            norms["mean_predicted_l2_norm"] / 2
                        )
                for rank, game in selection["game"].items():
                    key = (regime, cell["site"], cell["target_layer"], mode, rank)
                    norms, fold_norms = grafted[key]
                    assert game["norm_diagnostics"] == pytest.approx(norms)
                    for fit, expected in zip(fits, fold_norms, strict=True):
                        assert fit["norm_diagnostics"][rank] == pytest.approx(expected)
                    assert game["conditions"]["intact"]["total"] == 256
            for rank, game in reconstruction["game"].items():
                assert set(game["conditions"]) == {
                    "intact",
                    "deranged",
                    "deranged_in_candidates",
                    "shuffled_fit",
                }
                conditions = game["conditions"]
                assert conditions["deranged"]["total"] == 1024
                assert conditions["deranged"]["rows"] == 256
                assert conditions["deranged"]["draws"] == 4
                assert conditions["deranged_in_candidates"]["rows"] == 256
                assert conditions["deranged_in_candidates"]["draws"] == 1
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
    assert partial["x_positive_control"] is None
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
    folds_by_row = {
        (r["regime"], r["target"], r["template"]): r["fold"]
        for r in shared if r["condition"] == "no_message"
    }
    for r in data:
        if "site" in r:
            assert r["rank"] in ("8", "full")
            assert r["selection_mode"] in ridge.SELECTION_MODES
            assert r["fold"] == folds_by_row[r["regime"], r["target"], r["template"]]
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
    default = replace(c, smoke=False, seeds=(0, 1, 2, 3, 4))
    assert ridge.planned_forwards(default, 143) == {
        "shared_capture": 162,
        "shared_graft_checks": 7,
        "inner_game_per_seed": 23936,
        "per_seed": 40298,
        "total": 201659,
    }
    assert ridge.planned_forwards(default, 144) == {
        "shared_capture": 162,
        "shared_graft_checks": 7,
        "inner_game_per_seed": 24320,
        "per_seed": 40682,
        "total": 203579,
    }


def test_extended_game_grid_forward_counts_and_rng(tmp_path, monkeypatch):
    c = config(tmp_path)
    draws = []
    prepare = ridge.prepare_game
    derange = ridge.training_derangements
    inner = ridge.prepare_inner_games

    def record_game(*args):
        game = prepare(*args)
        draws.append((args[4], game.rows, game.folds, game.donors, game.candidate_donors))
        return game

    def record_derangements(*args):
        permutations = derange(*args)
        draws.append(permutations)
        return permutations

    def record_inner(*args):
        games = inner(*args)
        draws.append([(g.train.tolist(), g.valid.tolist(), g.rows) for g in games])
        return games

    monkeypatch.setattr(ridge, "prepare_game", record_game)
    monkeypatch.setattr(ridge, "training_derangements", record_derangements)
    monkeypatch.setattr(ridge, "prepare_inner_games", record_inner)

    def run(c):
        draws.clear()
        receiver, sender = ToyBackend(False), ToyBackend(True)
        result = ridge.run_ridge_bridge(c, receiver, sender)
        assert result["complete"]
        assert result["batched_forwards"] == receiver.model.calls + sender.model.calls
        assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
        assert result["game_alpha_grid"] == result["config"]["game_alphas"] == c.game_alphas
        return result, draws.copy()

    default, original_draws = run(c)
    extended, extended_draws = run(replace(
        c, out=str(tmp_path / "extended.json"), game_alphas=EXTENDED_GAME_ALPHAS,
    ))
    assert extended_draws == original_draws
    old_plan = default["planned_batched_forwards"]
    new_plan = extended["planned_batched_forwards"]
    # 12 held-name and 4 seen-name batches, for two sites and two targets per alpha.
    extra = 2 * (12 + 4) * 2 * 2
    assert old_plan["inner_game_per_seed"] == 256
    assert new_plan == {
        **old_plan,
        "inner_game_per_seed": old_plan["inner_game_per_seed"] + extra,
        "per_seed": old_plan["per_seed"] + extra,
        "total": 1255 + extra,
    }
    for regime, report in extended["per_seed"][0]["regimes"].items():
        for cell in report["cells"]:
            game = cell["selection_modes"]["game"]
            fits = (game["held_out_name_folds"] if regime == "held_out_names"
                    else [game["seen_names_fit"]])
            for fit in fits:
                assert set(fit["inner_criterion_by_alpha"]) == set(map(str, EXTENDED_GAME_ALPHAS))
                assert fit["lambda_at_grid_edge"] == (fit["alpha"] in (0.001, 100.0))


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


@pytest.mark.parametrize("condition", ["text", "native"])
def test_all_seed_controls_block_before_fitting(tmp_path, monkeypatch, condition):
    c = replace(config(tmp_path), seeds=(0, 1))
    receiver, sender = ToyBackend(False), ToyBackend(True)
    original = ridge.prepare_game
    original_score = ridge.score_vectors
    prepared = 0

    def fail_last_game(*args, **kwargs):
        nonlocal prepared
        prepared += 1
        if prepared == 4 and condition == "text":
            with torch.no_grad():
                head = receiver.model.head.weight
                head[list(receiver.label_ids)] = head[list(receiver.label_ids)].roll(1, dims=0)
        return original(*args, **kwargs)

    def fail_last_native(receiver, carriers, vectors, layer):
        logits = original_score(receiver, carriers, vectors, layer)
        if prepared == 4 and condition == "native" and layer == 0:
            return torch.zeros_like(logits)
        return logits

    monkeypatch.setattr(ridge, "prepare_game", fail_last_game)
    monkeypatch.setattr(ridge, "score_vectors", fail_last_native)
    monkeypatch.setattr(ridge, "fit_source", lambda *args: pytest.fail("fit before preflight"))
    monkeypatch.setattr(ridge, "score_cell", lambda *args: pytest.fail("cell before preflight"))
    message = "Text accuracy failed: 0.0" if condition == "text" else "Native accuracy failed at 0"
    with pytest.raises(RuntimeError, match=message):
        ridge.run_ridge_bridge(c, receiver, sender)
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert prepared == 4
    assert partial["completed_seeds"] == []
    assert partial["x_positive_control"] is None
    assert partial["failure"]["step"] == "seed 1 seen_names shared controls"
    checks = partial["in_progress"]["regimes"]["seen_names"]["checks"]
    if condition == "text":
        assert checks["text_accuracy"] == 0
    else:
        assert checks["text_accuracy"] == 1
        assert checks["native_accuracy"]["0"] == 0.25


def test_embed_native_accuracy_is_recorded_but_nonblocking(tmp_path, monkeypatch):
    c = config(tmp_path)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    eligible = ridge.filter_names(receiver.tokenizer)
    names = list(eligible)[:ridge.MIN_NAMES]
    _, y = ridge.capture_pairs(c, receiver, sender, names, {})
    original = ridge.score_vectors

    def zero_embed(receiver, carriers, vectors, layer):
        logits = original(receiver, carriers, vectors, layer)
        return torch.zeros_like(logits) if layer == "embed" else logits

    monkeypatch.setattr(ridge, "score_vectors", zero_embed)
    rng = np.random.default_rng(42)
    splits = ridge.make_splits(len(names), len(c.templates), rng)["held_out_names"]
    checks = {}
    ridge.prepare_game(c, receiver, names, eligible, splits, y, rng, checks)
    assert checks["text_accuracy"] == checks["native_accuracy"]["0"] == 1
    assert checks["native_accuracy"]["embed"] == 0.25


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
        if (
            context["seed"] == 1 and context["regime"] == "seen_names"
            and context["site"] == "final_token"
        ):
            raise RuntimeError("Injected scoring failure")
        return original(receiver, game, layer, vectors, shuffled, context, output)

    monkeypatch.setattr(ridge, "score_cell", fail_on_second_seed)
    with pytest.raises(RuntimeError, match="Injected scoring failure"):
        ridge.run_ridge_bridge(c, receiver, sender)
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert partial["rows_partial"] is True
    assert partial["completed_seeds"] == [0]
    assert partial["x_positive_control"] is None
    assert partial["x_positive_control_by_sender_block"] == {
        "23": [{"seed": 0, "accuracy": 1.0, "holds": True}]
    }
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


@pytest.mark.parametrize("regime", ridge.REGIMES)
def test_inner_game_excludes_outer_rows_and_prompt_mutations(tmp_path, regime, monkeypatch):
    c = config(tmp_path)
    receiver, sender = ToyBackend(False), ToyBackend(True)
    names = list(ridge.filter_names(receiver.tokenizer))[:24]
    x_cache, targets = ridge.capture_pairs(c, receiver, sender, names, {})
    x = x_cache["name_last_token", 23]
    # Break the one-hot symmetry of the toy sender. Smooth logits also avoid
    # the receiver's threshold and saturation hiding changes to predictions.
    x = x + 0.01 * torch.randn(x.shape, generator=torch.Generator().manual_seed(0))

    def smooth_score(receiver, carriers, vectors, layer):
        v = vectors.double()
        w = torch.linspace(-1, 1, v.shape[1], dtype=v.dtype, device=v.device)
        base = torch.tanh(v @ w / 50)[:, None]
        return torch.cat([base * k for k in (1.0, 0.3, -0.2, 0.5)], dim=1)

    monkeypatch.setattr(ridge, "score_vectors", smooth_score)
    split = ridge.make_splits(len(names), len(c.templates), np.random.default_rng(42))[regime][0]
    rng = np.random.default_rng(4)
    games = ridge.prepare_inner_games(c, receiver, names, split, rng)

    # Check every actual prompt and every accessed vector row, independently of
    # the implementation's partition helper.
    for i, game in enumerate(games):
        valid_names = (
            split.inner_validation_names[i] if regime == "held_out_names" else split.train_names
        )
        valid_templates = (
            split.train_templates if regime == "held_out_names"
            else split.inner_validation_templates[i]
        )
        expected = {(names[n], t) for n in valid_names for t in valid_templates}
        assert {(row.target, row.template) for row in game.rows} == expected
        assert all(
            row.correct_label == (names.index(row.target) + valid_templates.index(row.template)) % 4
            for row in game.rows
        )
        assert all(set(row.candidates) <= {names[n] for n in valid_names} for row in game.rows)
        assert game.valid.tolist() == [
            names.index(row.target) * len(c.templates) + row.template for row in game.rows
        ]
        for group, carrier in zip(
            ridge.batches(game.rows, c.batch_size), game.carriers, strict=True
        ):
            expected_batch = vocab.token_batch(
                receiver, [ridge.locate(receiver, row, carrier=True) for row in group]
            )
            torch.testing.assert_close(carrier.ids, expected_batch.ids)
        assert all(
            n in split.train_names and t in split.train_templates
            and (names[n], t) not in expected
            for n, t in (divmod(index, len(c.templates)) for index in game.train.tolist())
        )

    before = ridge.select_game_lambda(receiver, x, targets, split, len(c.templates), games)
    for selection in before.values():
        values = list(selection["inner_criterion_by_alpha"].values())
        assert max(values) - min(values) > 1e-8
    # Mutate both axes separately, including held-out names on training templates
    # and held-out templates on training names. Poison excluded names as strings
    # too, so selecting one as a distractor would fail tokenization.
    mutations = {}
    for axis in ("names", "templates"):
        if axis == "names" and regime == "seen_names":
            continue
        excluded = torch.tensor([
            (n in split.test_names if axis == "names" else t in split.test_templates)
            for n in range(len(names)) for t in range(len(c.templates))
        ])
        changed_x = x.clone()
        changed_x[excluded] += 3.0
        changed_y = {layer: v.clone() for layer, v in targets.items()}
        for v in changed_y.values():
            v[excluded] -= 5.0
        changed_names = [
            "OUTER_TEST_POISON" if axis == "names" and n in split.test_names else name
            for n, name in enumerate(names)
        ]
        changed_games = ridge.prepare_inner_games(
            c, receiver, changed_names, split, np.random.default_rng(4)
        )
        assert ridge.select_game_lambda(
            receiver, changed_x, changed_y, split, len(c.templates), changed_games
        ) == before
        mutations[axis] = (changed_x, changed_y, changed_games)

    # Mutation-test the actual spectral path, bypassing only the specified
    # training statistic or validation access. Comparing the per-alpha logp
    # (not just the selected alpha or scale) detects each leak independently.
    source = inspect.getsource(inspect.unwrap(ridge.select_game_lambda))
    leaks = (
        ("xm, ym = a.mean(0), b.mean(0)", "xm, ym = x.double().mean(0), y.double().mean(0)"),
        ("scale = lambda_scale(a)", "scale = lambda_scale(x)"),
        (
            "validation_x = x[valid].double() - xm",
            "validation_x = x[pair_indices(valid_names, "
            "split.test_templates[:len(valid_templates)], n_templates, x.device)].double() - xm",
        ),
    )
    for original, replacement in leaks:
        assert source.count(original) == 1
        namespace = vars(ridge).copy()
        exec(source.replace(original, replacement), namespace)
        with monkeypatch.context() as patch:
            patch.setattr(ridge, "select_game_lambda", namespace["select_game_lambda"])
            leaked_before = ridge.select_game_lambda(
                receiver, x, targets, split, len(c.templates), games
            )
            for axis, (changed_x, changed_y, changed_games) in mutations.items():
                if axis == "names" and original.startswith("validation_x"):
                    continue
                leaked_after = ridge.select_game_lambda(
                    receiver, changed_x, changed_y, split, len(c.templates), changed_games
                )
                for layer in targets:
                    assert not np.allclose(
                        list(leaked_before[layer]["inner_criterion_by_alpha"].values()),
                        list(leaked_after[layer]["inner_criterion_by_alpha"].values()),
                        rtol=0, atol=1e-8,
                    ), (regime, axis, original, layer)

    # Compare every alpha against the explicit ridge solver on the same game.
    for layer, target in targets.items():
        direct = {}
        for alpha in ridge.GAME_ALPHAS:
            logps = []
            for game in games:
                train_x = x[game.train]
                model = ridge.ridge_fit(
                    train_x, target[game.train], alpha * ridge.lambda_scale(train_x)
                )
                logits = ridge.score_vectors(
                    receiver, game.carriers, model.predict(x[game.valid]).to(target.dtype), layer
                )
                logps.append(ridge.row_metrics(logits, game.rows)[2])
            direct[str(alpha)] = float(torch.cat(logps).mean())
        assert before[layer]["inner_criterion_by_alpha"] == pytest.approx(direct)

    # Inject a leak into the validation indices and require the scoring path
    # to reject it, even when the game prompts themselves are unchanged.
    excluded_indices = [
        split.train_names[0] * len(c.templates) + split.test_templates[0],
    ]
    if regime == "held_out_names":
        excluded_indices.append(
            split.test_names[0] * len(c.templates) + split.train_templates[0]
        )
    for axis in ("train", "valid"):
        for excluded_index in excluded_indices:
            leaked = getattr(games[0], axis).clone()
            leaked[0] = excluded_index
            with pytest.raises(RuntimeError, match="escaped validation product"):
                ridge.select_game_lambda(
                    receiver, x, targets, split, len(c.templates),
                    [replace(games[0], **{axis: leaked}), *games[1:]],
                )

    original = ridge.make_episode

    def leaked_episode(*args, **kwargs):
        episode = original(*args, **kwargs)
        return replace(episode, template=split.test_templates[0])

    monkeypatch.setattr(ridge, "make_episode", leaked_episode)
    with pytest.raises(RuntimeError, match="escaped validation product"):
        ridge.prepare_inner_games(c, receiver, names, split, np.random.default_rng(4))
    if regime == "held_out_names":
        def leaked_candidate(*args, **kwargs):
            episode = original(*args, **kwargs)
            candidates = list(episode.candidates)
            candidates[(episode.correct_label + 1) % 4] = names[split.test_names[0]]
            return replace(episode, candidates=tuple(candidates))

        monkeypatch.setattr(ridge, "make_episode", leaked_candidate)
        with pytest.raises(RuntimeError, match="escaped validation product"):
            ridge.prepare_inner_games(c, receiver, names, split, np.random.default_rng(4))


@pytest.mark.parametrize("grid", [ridge.GAME_ALPHAS, EXTENDED_GAME_ALPHAS, (0.01,)])
def test_game_alpha_ties_choose_smaller(tmp_path, monkeypatch, grid):
    c = config(tmp_path)
    receiver = ToyBackend(False)
    names = list(ridge.filter_names(receiver.tokenizer))[:24]
    splits = ridge.make_splits(len(names), len(c.templates), np.random.default_rng(1))
    split = splits["seen_names"][0]
    games = ridge.prepare_inner_games(c, receiver, names, split, np.random.default_rng(2))
    x = torch.randn(len(names) * len(c.templates), 3)
    monkeypatch.setattr(
        ridge, "score_vectors",
        lambda receiver, carriers, vectors, layer: torch.zeros(len(vectors), 4),
    )
    result = ridge.select_game_lambda(receiver, x, {0: x}, split, len(c.templates), games, grid)[0]
    assert result["alpha"] == min(grid)
    assert result["inner_best_second_gap"] == (0 if len(grid) > 1 else None)
    assert result["lambda_at_grid_edge"] is True


def test_extended_grid_old_minimum_is_interior(tmp_path, monkeypatch):
    c = config(tmp_path)
    receiver = ToyBackend(False)
    names = list(ridge.filter_names(receiver.tokenizer))[:24]
    splits = ridge.make_splits(len(names), len(c.templates), np.random.default_rng(1))
    split = splits["seen_names"][0]
    games = ridge.prepare_inner_games(c, receiver, names, split, np.random.default_rng(2))
    x = torch.tensor([(-1.0)**n for n in range(len(names))], dtype=torch.float64)
    x = x.repeat_interleave(len(c.templates))[:, None]
    labels = {id(g.carriers): torch.tensor([row.correct_label for row in g.rows]) for g in games}

    def peaked_score(receiver, carriers, vectors, layer):
        logits = torch.zeros(len(vectors), 4, dtype=vectors.dtype)
        return logits.scatter(1, labels[id(carriers)][:, None], -(vectors.abs() - 1 / 1.1).square())

    monkeypatch.setattr(ridge, "score_vectors", peaked_score)
    result = ridge.select_game_lambda(
        receiver, x, {0: x}, split, len(c.templates), games, EXTENDED_GAME_ALPHAS
    )[0]
    assert result["alpha"] == 0.1
    assert result["lambda_at_grid_edge"] is False


@pytest.mark.parametrize("maximize, gap", [(False, 0.1), (True, 0.4)])
def test_criterion_report_direction(maximize, gap):
    report = ridge.criterion_report((0.1, 1.0, 10.0), (0.4, 0.5, 0.9), maximize=maximize)
    assert report["inner_criterion_by_alpha"] == {"0.1": 0.4, "1.0": 0.5, "10.0": 0.9}
    assert report["inner_best_second_gap"] == pytest.approx(gap)


def test_game_alpha_known_bad_shrinkage(tmp_path, monkeypatch):
    c = config(tmp_path)
    receiver = ToyBackend(False)
    names = list(ridge.filter_names(receiver.tokenizer))[:24]
    indices = tuple(range(len(names)))
    split = ridge.Split(indices, indices, (0, 1, 2, 3), (4, 5, 6, 7), (), ((0, 1), (2,), (3,)))
    games = ridge.prepare_inner_games(c, receiver, names, split, np.random.default_rng(42))
    # Each validation template has the opposite relationship from the
    # corresponding training average. Shrinkage reduces reconstruction error
    # but also removes the message magnitude that this planted game rewards.
    signs = torch.tensor([(-1.0)**n for n in indices], dtype=torch.float64)
    x = signs.repeat_interleave(8)[:, None]
    y = x * torch.tensor([-1., -1., 1., 1., 1., 1., 1., 1.]).repeat(len(names))[:, None]
    labels = {
        id(game.carriers): torch.tensor([row.correct_label for row in game.rows])
        for game in games
    }

    def magnitude_score(receiver, carriers, vectors, layer):
        logits = torch.zeros(len(vectors), 4, dtype=vectors.dtype)
        return logits.scatter(1, labels[id(carriers)][:, None], vectors.abs())

    monkeypatch.setattr(ridge, "score_vectors", magnitude_score)
    reconstruction = ridge.select_lambda(x, {0: y}, split, 8, ridge.ALPHAS)[0]
    game = ridge.select_game_lambda(receiver, x, {0: y}, split, 8, games)[0]
    expected_error = {
        str(a): np.sqrt(((1 + 1 / (1 + a))**2 + 2 * (1 + 1 / (3 * (1 + a)))**2) / 3)
        for a in ridge.ALPHAS
    }
    expected_logp = {
        str(a): -0.5 * (np.log1p(3 * np.exp(-1 / (1 + a)))
                        + np.log1p(3 * np.exp(-1 / (3 * (1 + a)))))
        for a in ridge.GAME_ALPHAS
    }
    assert reconstruction["inner_criterion_by_alpha"] == pytest.approx(expected_error)
    assert game["inner_criterion_by_alpha"] == pytest.approx(expected_logp)
    assert reconstruction["alpha"] == 1000.0
    assert game["alpha"] == 0.1 < reconstruction["alpha"]
    assert reconstruction["inner_best_second_gap"] == pytest.approx(
        expected_error["100.0"] - expected_error["1000.0"]
    )
    assert game["inner_best_second_gap"] == pytest.approx(
        expected_logp["0.1"] - expected_logp["1.0"]
    )


def test_filters_preserve_game_and_shuffled_fit_rows(tmp_path, monkeypatch):
    c = replace(
        config(tmp_path, rows=True), smoke=False, target_layer_filter=("embed",),
        game_ranks=("full",),
    )
    # Keep the canonical default sender-layer/site grid, using fewer names and
    # templates to make three real toy-model runs inexpensive.
    eligible = dict(list(ridge.filter_names(ToyTokenizer()).items())[:24])
    monkeypatch.setattr(ridge, "filter_names", lambda tokenizer: eligible)
    monkeypatch.setattr(ridge, "TEMPLATES", ridge.TEMPLATES[:8])
    original = ridge.score_cell
    shuffled_vectors = {}

    def record_shuffled(receiver, game, layer, vectors, shuffled, context, output):
        key = tuple(context.items())
        shuffled_vectors[key] = shuffled.clone()
        return original(receiver, game, layer, vectors, shuffled, context, output)

    monkeypatch.setattr(ridge, "score_cell", record_shuffled)

    def run(config):
        shuffled_vectors.clear()
        ridge.run_ridge_bridge(config, ToyBackend(False), ToyBackend(True))
        with gzip.open(config.rows_out, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        return rows[:-1], shuffled_vectors.copy()

    default_rows, default_vectors = run(c)
    for label, filters in (
        ("site", {"sites": ("final_token",)}),
        ("layer", {"sender_layer_filter": (21, 23)}),
    ):
        filtered = replace(
            c, **filters, out=str(tmp_path / f"{label}.json"),
            rows_out=str(tmp_path / f"{label}.jsonl.gz"),
        )
        rows, vectors = run(filtered)
        assert rows == [
            row for row in default_rows
            if "site" not in row or (
                row["site"] in filtered.sites and row["sender_layer"] in filtered.sender_layers
            )
        ]
        assert vectors.keys() == {
            key for key in default_vectors
            if dict(key)["site"] in filtered.sites
            and dict(key)["sender_layer"] in filtered.sender_layers
        }
        for key, value in vectors.items():
            torch.testing.assert_close(value, default_vectors[key], rtol=0, atol=0)


def test_first_cell_forward_mismatch_aborts_early(tmp_path, monkeypatch):
    c = config(tmp_path)
    original = ridge.score_cell
    sites = []

    def extra_forward(receiver, game, layer, vectors, shuffled, context, output):
        sites.append(context["site"])
        if len(sites) == 1:
            ridge.score_vectors(receiver, game.carriers, vectors, layer)
        return original(receiver, game, layer, vectors, shuffled, context, output)

    monkeypatch.setattr(ridge, "score_cell", extra_forward)
    with pytest.raises(RuntimeError, match="First cell forward count differs from plan"):
        ridge.run_ridge_bridge(c, ToyBackend(False), ToyBackend(True))
    assert set(sites) == {"name_last_token"}
    partial = json.loads(Path(c.out + ".partial").read_text())
    assert partial["completed_seeds"] == []


def test_cli_filters_and_filtered_forward_count(tmp_path):
    c = config(tmp_path)
    args = [
        "--receiver", c.receiver, "--sender", c.sender,
        "--receiver-rev", c.receiver_rev, "--sender-rev", c.sender_rev, "--out", c.out,
        "--smoke", "--device", "cpu",
        "--sender-layers", "11,21", "23", "--target-layers", "embed",
        "--sites", "name_last_token", "--game-ranks", "full",
    ]
    filtered = ridge.parse_args(args)
    assert filtered.sender_layers == (11, 21, 23)
    assert filtered.target_layers == ("embed",)
    assert filtered.sites == ("name_last_token",)
    assert filtered.game_ranks == ("full",)
    assert filtered.control_layers == (0, "embed")
    finished_subset = replace(
        c, smoke=False, seeds=(0, 1, 2, 3, 4), sender_layer_filter=(11, 21, 23),
        target_layer_filter=(0, "embed"),
    )
    assert ridge.planned_forwards(finished_subset, 143)["total"] == 76099
    bigger_grid = replace(finished_subset, game_alphas=EXTENDED_GAME_ALPHAS)
    assert ridge.planned_forwards(bigger_grid, 143)["inner_game_per_seed"] == 13464
    assert ridge.planned_forwards(bigger_grid, 143)["total"] == 98539
    assert filtered.game_alphas == ridge.GAME_ALPHAS
    assert ridge.parse_args(args + ["--game-alphas", "1", "0.01", "0.1"]).game_alphas == (
        0.01, 0.1, 1.0,
    )
    for grid, error in (
        (["0"], "positive"), (["-1"], "positive"), (["nan"], "finite"),
        (["inf"], "finite"), (["0.1", "0.10"], "Duplicate"),
    ):
        with pytest.raises(ValueError, match=error):
            ridge.parse_args(args + ["--game-alphas", *grid])
    with pytest.raises(SystemExit):
        ridge.parse_args(args + ["--game-alphas"])
    for option, value in (
        ("--sender-layers", "99"), ("--target-layers", "bad"),
        ("--sites", "bad"), ("--game-ranks", "16"),
    ):
        with pytest.raises(ValueError):
            ridge.parse_args(args + [option, value])
    receiver, sender = ToyBackend(False), ToyBackend(True)
    result = ridge.run_ridge_bridge(filtered, receiver, sender)
    assert result["batched_forwards"] == receiver.model.calls + sender.model.calls
    assert result["batched_forwards"] == ridge.planned_forwards(filtered, ridge.MIN_NAMES)["total"]
    for report in result["per_seed"][0]["regimes"].values():
        assert report["checks"]["native_accuracy"]["0"] == 1
        assert len(report["cells"]) == 3
        for cell in report["cells"]:
            assert cell["site"] == "name_last_token"
            assert cell["target_layer"] == "embed"
            assert set(cell["selection_modes"]["reconstruction"]["game"]) == {"full"}


def test_norm_diagnostics_known_vectors():
    prediction = torch.tensor([[3., 0.], [0., 4.]])
    native = torch.tensor([[1., 0.], [0., -2.]])
    assert ridge.norm_diagnostics(prediction, native) == pytest.approx({
        "mean_predicted_l2_norm": 3.5,
        "mean_native_l2_norm": 1.5,
        "predicted_native_norm_ratio": 3.5 / 1.5,
        "mean_predicted_native_cosine": 0,
    })
    assert ridge.norm_diagnostics(prediction, torch.zeros_like(native))[
        "predicted_native_norm_ratio"
    ] is None
