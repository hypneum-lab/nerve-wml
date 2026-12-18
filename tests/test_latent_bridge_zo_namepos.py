"""CPU-only tests for padded name-position grafts and balanced measurements."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import namepos
from experiments.latent_bridge_zo.episodes import LABELS, NAMES, Episode, stage_rng
from experiments.latent_bridge_zo.graft import ForwardResult
from experiments.latent_bridge_zo.namepos import (
    FILLER,
    Config,
    NameposBackend,
    RotationCounts,
    capture_positions,
    graft_positions,
    named_prompt,
    rotated_episodes,
)


class ToyTokenizer:
    """Merge leading spaces into tokens, with configurable two-token names."""

    pad_token_id = 4
    padding_side = "left"

    def __init__(self, split_words: tuple[str, ...] = ("Emma",)) -> None:
        self.split_words = set(split_words)
        self.pieces = {4: "<pad>"}
        self.vocab = {"<pad>": 4}

    def token_id(self, piece: str) -> int:
        if piece not in self.vocab:
            index = len(self.vocab) + 4
            self.vocab[piece] = index
            self.pieces[index] = piece
        return self.vocab[piece]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<user>\n" + messages[0]["content"] + "\n<assistant>"

    def __call__(
        self,
        prompts,
        *,
        add_special_tokens,
        padding,
        return_attention_mask,
        return_tensors,
        return_offsets_mapping=False,
    ):
        assert (
            not add_special_tokens and padding and return_attention_mask and return_tensors == "pt"
        )
        tokens, offsets = [], []
        for prompt in prompts:
            row, spans = [], []
            for match in re.finditer(r"[A-Za-z]+|[^\sA-Za-z]", prompt):
                start, end = match.span()
                first = start - 1 if start and prompt[start - 1] == " " else start
                if match.group() in self.split_words:
                    split = start + len(match.group()) // 2
                    bounds = [(first, split), (split, end)]
                else:
                    bounds = [(first, end)]
                for a, b in bounds:
                    row.append(self.token_id(prompt[a:b]))
                    spans.append((a, b))
            tokens.append(row)
            offsets.append(spans)
        width = max(map(len, tokens))
        pads = [width - len(row) for row in tokens]
        result = {
            "input_ids": torch.tensor([[4] * p + row for p, row in zip(pads, tokens, strict=True)]),
            "attention_mask": torch.tensor(
                [[0] * p + [1] * len(row) for p, row in zip(pads, tokens, strict=True)]
            ),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = torch.tensor(
                [[(0, 0)] * p + row for p, row in zip(pads, offsets, strict=True)]
            )
        return result

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return "".join(self.pieces[i] for i in ids)


class TupleIdentity(nn.Module):
    def forward(self, hidden_states: Tensor) -> tuple[Tensor, str]:
        return hidden_states, "aux"


class ReadEarlier(nn.Module):
    """The final query reads only its own row's earlier name/filler value."""

    def forward(self, hidden: Tensor, sites: Tensor, candidates: Tensor) -> Tensor:
        result = hidden.clone()
        for i, site in enumerate(sites.tolist()):
            if site < 0:  # Question-only prompts read their contextual final state.
                continue
            value = hidden[i, site]
            scores = value[candidates[i]]
            result[i, -1] = 0
            # The planted identities are nonnegative vectors and mixtures.
            # Unrecognized or absent identities fall back to label A.
            if torch.all(value >= 0) and scores.max() > 0:
                result[i, -1, :4] = 4 * scores
            else:
                result[i, -1, 0] = 0.25 + 0.1 * value[-1]
        return result


class ToyDecoder(nn.Module):
    def __init__(self, tokenizer: ToyTokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.layers = nn.ModuleList([TupleIdentity(), nn.Identity(), ReadEarlier()])
        self.config = SimpleNamespace(model_type="toy")
        self.forward_calls = 0
        self.names = (*NAMES, FILLER)
        self.suffixes = {
            word[len(word) // 2 :] if word in tokenizer.split_words else word: i
            for i, word in enumerate(self.names)
        }
        self.leak_rotation = False
        assert len(self.suffixes) == len(self.names)

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        *,
        use_cache,
        return_dict,
        output_hidden_states,
    ):
        self.forward_calls += 1
        assert not use_cache and return_dict
        assert torch.equal(position_ids, (attention_mask.cumsum(1) - 1).clamp_min(0))
        hidden = torch.zeros((*input_ids.shape, len(self.names)))
        sites, candidates = [], []
        for i, ids in enumerate(input_ids.tolist()):
            pieces = [self.tokenizer.pieces[token].strip() for token in ids]
            for j, piece in enumerate(pieces):
                if piece in self.suffixes:
                    hidden[i, j, self.suffixes[piece]] = 1
            label_positions = [
                j for j in range(len(pieces) - 1) if pieces[j] in LABELS and pieces[j + 1] == "."
            ]
            first = label_positions[0]
            candidate_ids = [
                self.suffixes[pieces[j + 2] if pieces[j + 2] in self.suffixes else pieces[j + 3]]
                for j in label_positions
            ]
            candidates.append(candidate_ids)
            earlier = [j for j in range(first) if pieces[j] in self.suffixes]
            sites.append(earlier[-1] if earlier else -1)
            if not earlier:
                hidden[i, -1, 0] = 0.1 * (candidate_ids[0] + 1)
            elif self.leak_rotation:
                hidden[i, earlier[-1], -1] += 0.01 * (candidate_ids[0] + 1)
        initial = hidden
        first, aux = self.layers[0](hidden_states=hidden)
        assert aux == "aux"
        second = self.layers[1](first)
        last = self.layers[2](second, torch.tensor(sites), torch.tensor(candidates))
        return SimpleNamespace(
            logits=last,
            hidden_states=(initial, first, second, last) if output_hidden_states else None,
        )


@pytest.fixture
def receiver() -> NameposBackend:
    backend = NameposBackend.__new__(NameposBackend)
    backend.tokenizer = ToyTokenizer()
    backend.model = ToyDecoder(backend.tokenizer)
    backend.blocks = list(backend.model.layers)
    backend.label_ids = (0, 1, 2, 3)
    backend.device = torch.device("cpu")
    backend.last_logits_kwargs = {}
    return backend


@pytest.fixture
def episodes() -> list[Episode]:
    return [Episode("Alice", NAMES[:4], 0), Episode("Emma", NAMES[4:8], 0)]


def prepared(receiver, episodes):
    source = receiver.prepare_positioned([named_prompt(e, e.target) for e in episodes])
    carrier = receiver.prepare_positioned([named_prompt(e, FILLER) for e in episodes])
    return source, carrier


def test_padded_multitoken_capture_and_row_local_injection(receiver, episodes):
    source, carrier = prepared(receiver, episodes)
    assert source.positions.tolist()[0] != source.positions.tolist()[1]
    for batch in (source, carrier):
        for example in batch.examples:
            assert example["decoded_span"].strip() == example["word"]
            assert example["decoded_span"].startswith(" ")
            assert (
                example["position"]
                == example["token_span"][-1]
                < example["first_candidate_position"]
            )
    assert source.span_lengths == [1, 2]
    assert carrier.span_lengths == [1, 1]
    _, states = capture_positions(receiver.blocks, source.run, source.positions, [0, 1])
    expected = torch.eye(len(NAMES) + 1)[[NAMES.index(e.target) for e in episodes]]
    assert torch.equal(states[0], expected)
    assert torch.equal(states[1], expected)
    baseline = carrier.run().label_logits
    positions = carrier.positions.clone()
    positions[1] = carrier.examples[1]["sequence_length"] - 1
    mixed = graft_positions(receiver.blocks, carrier.run, positions, 0, states[0], "replace")
    assert not torch.equal(mixed.label_logits[0], baseline[0])
    assert torch.equal(mixed.label_logits[1], baseline[1])
    assert torch.equal(
        graft_positions(
            receiver.blocks, carrier.run, carrier.positions, 0, states[0], "replace"
        ).label_logits,
        source.run().label_logits,
    )


def test_graft_formula_and_cleanup(receiver, episodes):
    source, carrier = prepared(receiver, episodes)
    _, states = capture_positions(receiver.blocks, source.run, source.positions, [0])
    _, originals = capture_positions(receiver.blocks, carrier.run, carrier.positions, [0])
    observed = []
    block = receiver.blocks[0]

    def run():
        handle = block.register_forward_hook(
            lambda module, args, output: observed.append(output[0].clone())
        )
        try:
            return carrier.run()
        finally:
            handle.remove()

    graft_positions(receiver.blocks, run, carrier.positions, 0, states[0], "add_norm")
    expected = originals[0] + states[0]
    rows = torch.arange(len(episodes))
    assert torch.equal(observed[0][rows, carrier.positions], expected)
    unmodified = carrier.hidden_states()[1].clone()
    unmodified[rows, carrier.positions] = expected
    assert torch.equal(observed[0], unmodified)
    with pytest.raises(ValueError, match="shape, device and dtype"):
        graft_positions(
            receiver.blocks, carrier.run, carrier.positions, 0, states[0].double(), "replace"
        )
    with pytest.raises(ValueError, match="positions"):
        capture_positions(receiver.blocks, carrier.run, carrier.positions + 100, [0])
    assert not block._forward_hooks
    with pytest.raises(RuntimeError, match="did not execute"):
        graft_positions(
            receiver.blocks,
            lambda: ForwardResult(torch.zeros(2, 4), torch.ones(2)),
            carrier.positions,
            0,
            states[0],
            "replace",
        )
    assert not block._forward_hooks


def test_offset_validation(receiver, episodes, monkeypatch):
    monkeypatch.setattr(receiver.tokenizer, "decode", lambda *args, **kwargs: "wrong")
    with pytest.raises(ValueError, match="Decoded span"):
        prepared(receiver, episodes)


def test_position_must_precede_candidate_lines(receiver, episodes):
    episode = episodes[0]
    prompt = named_prompt(episode, episode.target)
    candidate_start = prompt.content.index("\nA. ") + len("\nA. ")
    misplaced = namepos.Prompt(prompt.content, episode.target, candidate_start)
    with pytest.raises(ValueError, match="precede the first candidate line"):
        receiver.prepare_positioned([misplaced])


def test_embedding_swap_and_known_bad(receiver, episodes, monkeypatch):
    source, carrier = prepared(receiver, episodes)
    baseline = source.run().label_logits
    checks = namepos.embedding_check(receiver.blocks[0], source, carrier, baseline)
    assert checks["rows"] == 1
    assert checks["max_abs_error"] <= 1e-4 < checks["earlier_max_abs_error"]
    assert not receiver.blocks[0]._forward_pre_hooks
    original = namepos.graft_embedding

    def wrong_position(block, batch, positions, vector, eligible):
        return original(block, batch, positions - 1, vector, eligible)

    monkeypatch.setattr(namepos, "graft_embedding", wrong_position)
    with pytest.raises(RuntimeError, match="Embedding swap check failed"):
        namepos.embedding_check(receiver.blocks[0], source, carrier, baseline)
    assert not receiver.blocks[0]._forward_pre_hooks


def test_embedding_requires_single_token_rows(receiver, episodes):
    source, carrier = prepared(receiver, episodes[1:])
    with pytest.raises(RuntimeError, match="No single-token"):
        namepos.embedding_check(receiver.blocks[0], source, carrier, source.run().label_logits)


def test_propagation_and_known_bad(receiver, episodes, monkeypatch):
    source, carrier = prepared(receiver, episodes)
    _, states = capture_positions(receiver.blocks, source.run, source.positions, [0, 1, 2])
    checks = namepos.propagation_check(receiver.blocks, source, carrier, states)
    assert [(c["target_layer"], c["later_layer"]) for c in checks] == [(0, 1), (1, 2)]
    for check in checks:
        assert check["rows"] == 1
        assert check["max_relative_error"] <= 1e-4 < check["earlier_max_relative_error"]

    def wrong_position(blocks, run, positions, layer, vector, mode):
        return graft_positions(blocks, run, positions - 1, layer, vector, mode)

    monkeypatch.setattr(namepos, "graft_positions", wrong_position)
    with pytest.raises(RuntimeError, match="Propagation check failed"):
        namepos.propagation_check(receiver.blocks, source, carrier, states)
    assert all(not block._forward_hooks for block in receiver.blocks)


def test_structural_null_and_known_bad(receiver, episodes, monkeypatch):
    _, carrier = prepared(receiver, episodes)
    baseline, states = capture_positions(receiver.blocks, carrier.run, carrier.positions, [2])
    checks = namepos.structural_null_check(
        receiver.blocks, carrier, baseline.label_logits, states[2]
    )
    assert checks["max_abs_change"] <= 1e-4 < checks["final_position_max_abs_change"]

    def wrong_position(blocks, run, positions, layer, vector, mode):
        return graft_positions(
            blocks,
            run,
            torch.full_like(positions, carrier.input_ids.shape[1] - 1),
            layer,
            vector,
            mode,
        )

    monkeypatch.setattr(namepos, "graft_positions", wrong_position)
    with pytest.raises(RuntimeError, match="Structural null check failed"):
        namepos.structural_null_check(receiver.blocks, carrier, baseline.label_logits, states[2])


def test_same_template_derangement(episodes):
    grouped = [*episodes, Episode("Irene", NAMES[8:12], 1), Episode("Noah", NAMES[12:], 1)]
    permutation = namepos.derange_within_template(grouped, stage_rng(0, "b"))
    assert sorted(permutation) == list(range(len(grouped)))
    assert all(
        grouped[i].template == grouped[j].template and grouped[i].target != grouped[j].target
        for i, j in enumerate(permutation)
    )
    with pytest.raises(ValueError, match="Template 1"):
        namepos.derange_within_template(grouped[:-1], stage_rng(0, "b"))
    with pytest.raises(ValueError, match="Template 0"):
        namepos.derange_within_template([episodes[0]] * 2, stage_rng(0, "b"))


def test_rotation_state_leak_aborts(receiver, episodes, tmp_path, monkeypatch):
    receiver.model.leak_rotation = True
    monkeypatch.setattr(namepos, "generate_episodes", lambda n, rng: episodes)
    config = Config(
        "toy",
        "rev",
        str(tmp_path / "leak.json"),
        seeds=(0,),
        n_episodes=2,
        batch_size=3,
        dose_cells=(),
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="Source rotation invariance failed"):
        namepos.run_namepos(config, receiver)


def test_present_deranged_source(receiver, tmp_path):
    episodes = [
        Episode("Alice", NAMES[:4], 0),
        Episode("Bob", ("Bob", "Alice", "Carol", "David"), 0),
    ]
    config = Config(
        "toy",
        "rev",
        str(tmp_path / "present.json"),
        seeds=(0,),
        n_episodes=2,
        batch_size=3,
        dose_cells=(),
        device="cpu",
    )
    seed = namepos.measure_seed(receiver, config, 0, episodes, [(0, 0, "replace")], [])
    deranged = next(c for c in seed["cells"] if c["condition"] == "deranged")
    assert deranged["source_target_present"] == deranged["source_target_chosen"] == 8
    assert deranged["correct"] == 0


def test_rotation_balances_constant_label(episodes):
    rows = rotated_episodes(episodes)
    counts = RotationCounts()
    for r in range(4):
        counts.add(
            ForwardResult(
                torch.tensor([[1.0, 0.0, 0.0, 0.0]] * len(episodes)), torch.ones(len(episodes))
            ),
            rows[r * 2 : r * 2 + 2],
            [r] * 2,
        )
    summary = counts.summary(len(episodes))
    assert summary["correct"] / summary["total"] == 0.25
    assert summary["predicted_labels"] == [8, 0, 0, 0]
    assert sum(row["correct"] for row in summary["per_rotation"]) == 2


def test_random_norm_and_seed():
    intact = torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.0, 1.0]])
    a = namepos.random_matched(intact, torch.Generator().manual_seed(7))
    b = namepos.random_matched(intact, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)
    assert torch.allclose(a.norm(dim=-1), intact.norm(dim=-1))
    assert not torch.equal(a, intact)


def test_seed_grid_controls_dose_and_partial(receiver, episodes, tmp_path, monkeypatch):
    monkeypatch.setattr(namepos, "generate_episodes", lambda n, rng: episodes)
    out = tmp_path / "result.json"
    config = Config(
        "toy",
        "rev",
        str(out),
        seeds=(0, 1),
        n_episodes=2,
        batch_size=3,
        dose_cells=((0, 0, "replace"),),
        device="cpu",
    )
    result = namepos.run_namepos(config, receiver)
    # One unrotated source batch, three rotated carrier batches, one dose cell.
    cells_per_seed = len(namepos.grid(len(receiver.blocks), config.layer_stride))
    expected_forwards = len(config.seeds) * (24 + 3 + 2 + 3 * (1 + 3 * cells_per_seed + 33))
    assert receiver.model.forward_calls == expected_forwards
    assert result["complete"] and result["receiver_revision"] == "rev"
    partial = json.loads(Path(str(out) + ".partial").read_text())
    assert not partial["complete"] and [row["seed"] for row in partial["per_seed"]] == [0, 1]
    for seed in result["per_seed"]:
        assert seed["baselines"]["text"]["correct"] == 8
        assert seed["baselines"]["carrier"]["correct"] == 2
        cells = {
            (c["source_layer"], c["target_layer"], c["mode"], c["condition"]): c
            for c in seed["cells"]
        }
        for condition, expected in (("intact", 8), ("deranged", 2), ("random", 2)):
            cell = cells[0, 0, "replace", condition]
            assert (cell["correct"], cell["total"]) == (expected, 8)
            assert sum(cell["predicted_labels"]) == 8
            assert sum(r["correct"] for r in cell["per_rotation"]) == expected
            assert 0 < cell["mean_label_mass"] < 1
        assert cells[0, 0, "replace", "deranged"]["source_target_present"] == 0
        assert all(cell[1] < 2 for cell in cells)
        assert seed["span_lengths"] == {
            "name_histogram": {1: 4, 2: 4},
            "filler_histogram": {1: 8},
            "rows_different": 4,
            "total_rows": 8,
        }
        assert seed["checks"]["structural_null"]["max_abs_change"] <= 1e-4
        assert len(seed["checks"]["rotation_invariance"]["max_relative_errors"]) == 3
        curves = {curve["variant"]: curve["points"] for curve in seed["dose_response"][0]["curves"]}
        assert set(curves) == {"direct", "renormalized", "absent_decoy"}
        for variant, points in curves.items():
            margins = [p["mean_logit_margin"] for p in points]
            assert margins == sorted(margins)
            assert margins[-1] > 0
            assert [p["target_fraction"] for p in points] == sorted(
                p["target_fraction"] for p in points
            )
            assert all(p["total"] == 8 for p in points)
            if variant == "absent_decoy":
                assert margins[0] == pytest.approx(0.0, abs=1e-6)
                assert all("decoy_fraction" not in p for p in points)
            else:
                assert margins[0] < 0 and points[0]["decoy_fraction"] == 1.0
        assert (
            curves["renormalized"][2]["mean_logit_margin"]
            != curves["direct"][2]["mean_logit_margin"]
        )
    with pytest.raises(FileExistsError, match="partial"):
        namepos.run_namepos(config, receiver)
    namepos.write_final(str(out), result)
    assert json.loads(out.read_text())["complete"]
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        namepos.write_final(str(out), result)
    assert out.read_bytes() == original


def test_grid_and_dose_defaults():
    cells = namepos.grid(28, 2)
    assert len(cells) == 60
    assert all(j < 27 for _, j, _ in cells)
    assert (27, 24, "replace") in cells
    assert (26, 26, "add_norm") in cells
    assert (2, 4, "replace") not in cells
    assert namepos.default_dose_cells(28, 2) == [
        (2, 2, "replace"),
        (14, 14, "replace"),
    ]
    args = namepos.parse_args(
        [
            "--receiver",
            "toy",
            "--receiver-rev",
            "rev",
            "--out",
            "out.json",
            "--dose-cells",
            "0,2,add_norm",
        ]
    )
    assert args.dose_cells == ((0, 2, "add_norm"),)


def test_renormalized_dose_uses_mean_norm():
    target = torch.tensor([[2.0, 0.0], [3.0, 0.0]])
    decoy = torch.tensor([[0.0, 4.0], [0.0, 1.0]])
    mixture = namepos.dose_vector(target, decoy, 0.3, True)
    assert torch.allclose(mixture.norm(dim=-1), torch.tensor([3.0, 2.0]))
    with pytest.raises(ValueError, match="Cannot renormalize"):
        namepos.dose_vector(target, -target, 0.5, True)


def test_reject_last_block_dose(receiver, tmp_path):
    config = Config("toy", "rev", str(tmp_path / "bad.json"), dose_cells=((0, 2, "replace"),))
    with pytest.raises(ValueError, match="Invalid or duplicate dose cells"):
        namepos.run_namepos(config, receiver)
    assert receiver.model.forward_calls == 0
