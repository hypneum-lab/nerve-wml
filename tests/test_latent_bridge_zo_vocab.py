"""CPU-only vocabulary bridge tests using different-width causal-model doubles."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import vocab_bridge as bridge
from experiments.latent_bridge_zo.episodes import LABELS, NAMES, TEMPLATES, Episode
from experiments.latent_bridge_zo.graft import ForwardResult
from experiments.latent_bridge_zo.stage0 import PredictionCounts


class ToyTokenizer:
    pad_token_id = 0

    def __init__(self) -> None:
        text = " ".join(TEMPLATES).format(name="placeholder")
        text += " Which option is the target? Answer with one letter. user: assistant:"
        words = sorted(set(re.findall(r"\w+|[^\w\s]", text)) - set(LABELS))
        tokens = [
            "[PAD]",
            *LABELS,
            *[
                prefix + spelling
                for n in NAMES
                for spelling in (n, n.lower(), n.upper())
                for prefix in ("", " ")
            ],
            *[f"code{i}{sign}" for i in range(len(NAMES)) for sign in ("p", "m")],
            "someone",
            " someone",
            *words,
        ]
        self.vocab = {token: i for i, token in enumerate(tokens)}
        assert len(self.vocab) == len(tokens)
        self.tokens = tokens

    def get_vocab(self) -> dict[str, int]:
        return self.vocab.copy()

    def __call__(self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool):
        assert not add_special_tokens and return_offsets_mapping
        ids, offsets = [], []
        for match in re.finditer(r"\w+|[^\w\s]", text):
            token = match.group()
            start = match.start()
            if start > 0 and text[start - 1] == " " and " " + token in self.vocab:
                token = " " + token
                start -= 1
            ids.append(self.vocab[token])
            offsets.append((start, match.end()))
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return self(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)[
            "input_ids"
        ]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids)


class Accumulate(nn.Module):
    def forward(self, hidden: Tensor) -> tuple[Tensor, str]:
        return hidden.cumsum(dim=1), "auxiliary"


class ScaleNorm(nn.Module):
    def forward(self, hidden: Tensor) -> Tensor:
        return hidden * 2


class ToySender(nn.Module):
    def __init__(self, tokenizer: ToyTokenizer, distributed: bool) -> None:
        super().__init__()
        vocab = tokenizer.vocab
        self.embedding = nn.Embedding(len(vocab), len(NAMES) + 1)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Accumulate(), nn.Identity()])
        self.model.norm = ScaleNorm()
        self.head = nn.Linear(len(NAMES) + 1, len(vocab), bias=False)
        self.config = SimpleNamespace(tie_word_embeddings=False)
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[vocab["assistant"], -1] = 1
            self.head.weight.zero_()
            for i, name in enumerate(NAMES):
                self.embedding.weight[vocab[" " + name], i] = 1
                self.head.weight[vocab[" " + name], i] = 12
                if distributed:
                    for sign in ("p", "m"):
                        self.head.weight[vocab[f"code{i}{sign}"], i] = 11

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def forward(self, *, input_ids: Tensor, **_kwargs) -> SimpleNamespace:
        hidden, _ = self.model.layers[0](self.embedding(input_ids))
        hidden = self.model.layers[1](hidden)
        return SimpleNamespace(logits=self.head(self.model.norm(hidden[:, -1:])))


class ToyReceiver(nn.Module):
    def __init__(self, tokenizer: ToyTokenizer) -> None:
        super().__init__()
        self.vocab = tokenizer.vocab
        self.embedding = nn.Embedding(len(self.vocab), len(NAMES) + 2)
        self.head = nn.Linear(len(NAMES) + 2, len(self.vocab), bias=False)
        self.blocks = nn.ModuleList([nn.Identity()])
        self.config = SimpleNamespace(tie_word_embeddings=False)
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[:, -1] = 1
            for i, name in enumerate(NAMES):
                token = self.vocab[" " + name]
                self.embedding.weight[token].zero_()
                self.embedding.weight[token, i] = 2
                # The complementary code tokens cancel their nuisance coordinate
                # only in a mixture. Either token alone is too weak to decode.
                for sign, nuisance in (("p", 3), ("m", -3)):
                    token = self.vocab[f"code{i}{sign}"]
                    self.embedding.weight[token].zero_()
                    self.embedding.weight[token, i] = 1
                    self.embedding.weight[token, -1] = nuisance
            self.head.weight.zero_()
            for i, label in enumerate(LABELS):
                self.head.weight[self.vocab[label], i] = 1
        self.forward_calls = 0

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def forward(self, *, input_ids: Tensor, **_kwargs) -> SimpleNamespace:
        self.forward_calls += 1
        hidden = self.blocks[0](self.embedding(input_ids))
        row = torch.arange(len(input_ids))
        # The target sentence precedes the option names, on both text and carrier prompts.
        slot_ids = torch.tensor([self.vocab[" " + word] for word in (*NAMES, "someone")])
        slot = torch.isin(input_ids, slot_ids).long().argmax(dim=-1)
        message = hidden[row, slot, : len(NAMES)]
        scores = []
        for label in LABELS:
            position = (input_ids == self.vocab[label]).long().argmax(dim=-1) + 2
            candidate = hidden[row, position, : len(NAMES)]
            score = (message * (candidate / candidate.norm(dim=-1, keepdim=True))).sum(-1)
            # Without a confident message use a constant label predictor.
            scores.append(torch.where(score > 0.5, score * 10, 0.0))
        output = torch.zeros((len(row), 1, self.embedding.embedding_dim))
        output[:, 0, : len(LABELS)] = torch.stack(scores, dim=-1)
        return SimpleNamespace(logits=self.head(output))


class ToyBackend:
    def __init__(self, sender: bool, distributed: bool = False) -> None:
        self.tokenizer = ToyTokenizer()
        self.model = (
            (ToySender(self.tokenizer, distributed) if sender else ToyReceiver(self.tokenizer))
            .eval()
            .requires_grad_(False)
        )
        self.blocks = list(self.model.model.layers) if sender else list(self.model.blocks)
        self.device = torch.device("cpu")
        self.label_ids = tuple(self.tokenizer.vocab[label] for label in LABELS)
        self.last_logits_kwargs = {}

    def render(self, content: str) -> str:
        return f"user: {content}\nassistant:"

    def metadata(self) -> dict:
        return {"width": self.model.get_input_embeddings().weight.shape[1]}


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("distributed", [False, True])
def test_bridge_name_only_and_distributed_code(
    tmp_path: Path,
    distributed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receiver, sender = ToyBackend(False), ToyBackend(True, distributed)
    out = tmp_path / "result.json"
    saved_seeds = []
    write_partial = bridge.write_partial

    def observe_partial(path: str, result: dict) -> None:
        write_partial(path, result)
        snapshot = json.loads(Path(path + ".partial").read_text())
        assert snapshot["complete"] is False
        saved_seeds.append(snapshot["completed_seeds"])

    monkeypatch.setattr(bridge, "write_partial", observe_partial)
    config = bridge.Config(
        "r",
        "s",
        "rev-r",
        "rev-s",
        str(out),
        seeds=(0, 1),
        n_episodes=16,
        batch_size=13,
        device="cpu",
        sender_layers=(0, 1),
    )
    result = bridge.run_vocab_bridge(config, receiver, sender)
    assert result["complete"] is True
    assert result["completed_seeds"] == [0, 1]
    assert saved_seeds == [[0], [0, 1]]
    assert result["config"]["sender_rev"] == "rev-s"
    assert result["models"]["sender"]["width"] != result["models"]["receiver"]["width"]
    assert result["checks"]["logit_lens"] == [
        {"seed": seed, "max_abs_error": 0.0, "relative_error": 0.0} for seed in config.seeds
    ]
    assert all(c["max_abs_error"] <= 1e-4 for c in result["checks"]["filler_identity"])
    for check in result["checks"]["text_equivalence"]:
        assert check["rows"] == 64
        assert check["raw_name_max_abs_error"] == 0
        assert 1e-4 < check["shifted_min_abs_error"] <= check["shifted_max_abs_error"]
    for name in NAMES:
        assert result["name_tokens"][name] == {
            "token_ids": [sender.tokenizer.vocab[" " + name]],
            "single_token": True,
        }
        assert sender.tokenizer.vocab[" " + name] != sender.tokenizer.vocab[name]
        assert result["taboo_decoded"][name] == [
            sender.tokenizer.decode([i]) for i in result["taboo_ids"][name]
        ]
        assert result["taboo_strict_counts"][name] == len(result["taboo_strict_ids"][name])
    for backend_name, backend in (("sender", sender), ("receiver", receiver)):
        metadata = result["models"][backend_name]
        assert metadata["n_layers"] == len(backend.blocks)
        assert metadata["head_rows"] == metadata["embedding_rows"] == len(backend.tokenizer.vocab)
        assert metadata["tie_word_embeddings"] is False
    assert len(result["cells"]) == 2 * 2 * 3 * 7
    for cell in result["cells"]:
        for row in cell["per_seed"]:
            conditions = row["conditions"]
            assert set(conditions) == {
                "intact",
                "deranged",
                "no_message",
                "filler_own",
                "literal_name",
                "literal_name_raw",
                "text",
                "top_1",
                "top_1_raw",
            }
            assert all(
                c["total"] == 64
                and sum(c["predicted_labels"]) == 64
                and 0 <= c["mean_label_mass"] <= 1
                for c in conditions.values()
            )
            assert conditions["no_message"] == conditions["filler_own"]
            assert conditions["no_message"]["correct"] == 16
            assert conditions["literal_name"]["correct"] == 64
            assert conditions["text"]["correct"] == conditions["literal_name_raw"]["correct"] == 64
            assert (
                conditions["text"]["mean_label_mass"]
                == conditions["literal_name_raw"]["mean_label_mass"]
            )
            assert (
                conditions["literal_name"]["mean_label_mass"]
                < conditions["text"]["mean_label_mass"]
            )
            assert conditions["literal_name"]["mean_norm_ratio"] == 2
            assert row["mean_norm_ratio"] == conditions["intact"]["mean_norm_ratio"] > 0
            assert (
                conditions["intact"]["mean_norm_ratio"] == conditions["deranged"]["mean_norm_ratio"]
            )
            assert row["mean_open_name_rank"] == 1
            assert row["mean_entropy"] >= 0
            assert 0 < row["mean_open_name_probability"] <= 1
            if cell["variant"] == "open":
                assert row["mean_open_mass_removed"] == 0
            else:
                assert row["mean_open_mass_removed"] >= row["mean_open_name_probability"]
            deranged = conditions["deranged"]
            assert 0 <= deranged["source_target_chosen"] <= deranged["source_target_present"] <= 64
            if cell["tau"] == 0.1:
                if cell["variant"] == "open" or distributed:
                    assert conditions["intact"]["correct"] == 64
                    assert conditions["intact"]["correct"] > deranged["correct"]
                    assert deranged["source_target_chosen"] == deranged["source_target_present"]
                else:
                    assert conditions["intact"]["correct"] == 16
                assert conditions["top_1"]["correct"] == (64 if cell["variant"] == "open" else 16)
                assert conditions["top_1_raw"]["correct"] == (
                    64 if cell["variant"] == "open" or distributed else 16
                )
    for diagnostic in result["taboo_diagnostics"]:
        assert diagnostic["tau"] == 1.0
        for variant, summary in diagnostic["variants"].items():
            assert summary["source_count"] == 32
            assert sum(row["source_count"] for row in summary["by_identity"].values()) == 32
            assert 0 < summary["mean_open_mass_removed"] <= 1.000001
            cells = [
                c
                for c in result["cells"]
                if c["site"] == diagnostic["site"]
                and c["sender_layer"] == diagnostic["sender_layer"]
                and c["variant"] == variant
                and c["tau"] == diagnostic["tau"]
            ]
            assert len(cells) == 1
            assert summary["mean_open_mass_removed"] == pytest.approx(
                sum(r["mean_open_mass_removed"] for r in cells[0]["per_seed"]) / 2
            )
            for name, row in summary["by_identity"].items():
                assert len(row["top_tokens"]) == 10
                mask_key = "taboo_ids" if variant == "taboo" else "taboo_strict_ids"
                assert all(item["id"] not in result[mask_key][name] for item in row["top_tokens"])
                assert all(
                    item["decoded"] == sender.tokenizer.decode([item["id"]])
                    for item in row["top_tokens"]
                )
                probabilities = [item["mean_probability"] for item in row["top_tokens"]]
                assert probabilities == sorted(probabilities, reverse=True)
    for example in result["rendered_examples"]:
        carrier = example["receiver"]
        assert carrier["span_last_token"] == carrier["span_first_token"]
        assert receiver.tokenizer.decode(carrier["span_token_ids"]) == " someone"
        assert (
            sender.tokenizer.decode(example["sender"]["span_token_ids"]) == " " + example["target"]
        )
        assert (
            sum(
                a != b
                for a, b in zip(carrier["input_ids"], example["text"]["input_ids"], strict=True)
            )
            == 1
        )
    partial = json.loads(Path(str(out) + ".partial").read_text())
    assert partial["complete"] is False and partial["cells"] == result["cells"]
    assert not out.exists()
    # Six carrier/text/check passes, two hard-token scores per site/layer/variant,
    # and two mixture scores per temperature. Five rotated minibatches per seed.
    assert receiver.model.forward_calls == 2 * 5 * (6 + 2 * 2 * 3 * (2 + 2 * 7))
    bridge.write_final(str(out), result)
    assert json.loads(out.read_text())["complete"] is True


def test_taboo_masks_exact_ids_and_deranged_source_name() -> None:
    class SplitTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return {
                "Alice": [1, 2],
                " Alice": [3, 2],
                "alice": [4],
                " alice": [5, 2],
                "ALICE": [6, 7],
                " ALICE": [8, 7],
            }[text]

    ids = bridge.taboo_ids(SplitTokenizer(), "Alice")
    assert ids == list(range(1, 9))
    mask = {"Alice": ids, "Bob": [9]}
    logits = torch.arange(20, dtype=torch.float32).reshape(2, 10)
    masked = bridge.mask_logits(logits, ["Alice", "Bob"], mask)
    for i, name in enumerate(("Alice", "Bob")):
        assert torch.where(masked[i].isneginf())[0].tolist() == mask[name]
        kept = [j for j in range(10) if j not in mask[name]]
        torch.testing.assert_close(masked[i, kept], logits[i, kept])
    assert torch.isfinite(logits).all()
    # Permuting after projection must preserve each source's own mask.
    projection = bridge.project(
        logits, torch.eye(10), torch.tensor([1, 9]), ["Alice", "Bob"], mask, "taboo", 1.0
    )
    deranged = projection.vectors[[1, 0]]
    assert deranged[0, 9] == 0 and deranged[1, 1:9].eq(0).all()
    assert deranged[0, 1] > 0 and deranged[1, 9] > 0


def test_strict_taboo_exact_prefix_mask() -> None:
    decoded = {
        0: "ice",
        1: "Alice",
        2: "  aLiEn",
        3: "\tALI",
        4: "malice",
        5: "al",
        6: " Bob",
        7: "ALIKE",
        8: "xAlice",
        9: " ALICE!",
    }
    basic = [0, 1]
    strict = bridge.strict_taboo_ids(decoded, "Alice", basic)
    assert strict == [0, 1, 2, 3, 7, 9]
    logits = torch.arange(10, dtype=torch.float32)[None, :]
    masked = bridge.mask_logits(logits, ["Alice"], {"Alice": strict})
    assert torch.where(masked[0].isneginf())[0].tolist() == strict
    assert torch.equal(masked[0, [4, 5, 6, 8]], logits[0, [4, 5, 6, 8]])


def test_taboo_token_diagnostics_average_full_distributions() -> None:
    decoded = {i: f"token{i}" for i in range(14)}
    decoded[0], decoded[1] = " Alice", " Alice-like"
    masks = {"taboo": {"Alice": [0]}, "taboo_strict": {"Alice": [0, 1]}}
    logits = torch.tensor([[5.0, 4.0, 3.0, *([0.0] * 11)], [5.0, 1.0, 4.0, *([0.0] * 11)]])
    diagnostics = bridge.TabooDiagnostics()
    for variant, mask in masks.items():
        for row in logits:
            bridge.project(
                row[None, :],
                torch.eye(14),
                torch.tensor([0]),
                ["Alice"],
                mask,
                variant,
                1.0,
                diagnostics,
            )
    report = diagnostics.report(decoded, masks)
    for variant, mask in masks.items():
        masked = logits.clone()
        masked[:, mask["Alice"]] = -torch.inf
        mean = masked.softmax(dim=-1).mean(dim=0)
        summary = report[variant]
        assert summary["source_count"] == 2
        assert summary["mean_open_mass_removed"] == pytest.approx(
            float(logits.softmax(dim=-1)[:, mask["Alice"]].sum(dim=-1).mean())
        )
        tokens = summary["by_identity"]["Alice"]["top_tokens"]
        assert tokens[0]["id"] == int(mean.argmax())
        for token in tokens:
            assert token["mean_probability"] == pytest.approx(float(mean[token["id"]]))
        assert set(summary["unobserved_identities"]) == set(NAMES) - {"Alice"}


def test_multi_token_name_aborts_before_forward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    receiver, sender = ToyBackend(False), ToyBackend(True)
    original = sender.tokenizer.encode

    def split_name(text: str, *, add_special_tokens: bool) -> list[int]:
        if text == " Bob":
            return [sender.tokenizer.vocab["Bob"], sender.tokenizer.vocab[" Bob"]]
        return original(text, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(sender.tokenizer, "encode", split_name)
    config = bridge.Config(
        "r",
        "s",
        "rev-r",
        "rev-s",
        str(tmp_path / "result.json"),
        device="cpu",
        sender_layers=(0,),
        seeds=(0,),
        n_episodes=16,
    )
    with pytest.raises(ValueError, match="single leading-space token for 'Bob'"):
        bridge.run_vocab_bridge(config, receiver, sender)
    assert receiver.model.forward_calls == 0


@pytest.mark.parametrize("bad_check", ["raw", "shifted"])
def test_text_checks_abort_on_wrong_intervention(bad_check: str, monkeypatch: pytest.MonkeyPatch):
    receiver = ToyBackend(False)
    episode = Episode("Alice", NAMES[:4], 0)
    filler_id = receiver.tokenizer.vocab[" someone"]
    name_ids = torch.tensor([receiver.tokenizer.vocab[" Alice"]])
    original = bridge.receiver_forward

    def broken_forward(backend, tokens, vector=None):
        if vector is not None:
            if bad_check == "raw":
                # Identity still passes, but the raw name replacement has no effect.
                return original(backend, tokens)
            if (tokens.ids[tokens.rows, tokens.slots] != filler_id).all():
                # A mispositioned hook falsely lands at the real slot for the negative check.
                tokens = replace(tokens, slots=tokens.slots + 1)
        return original(backend, tokens, vector)

    monkeypatch.setattr(bridge, "receiver_forward", broken_forward)
    match = "Raw name identity check failed" if bad_check == "raw" else "Shifted name check"
    with pytest.raises(RuntimeError, match=match):
        bridge.prepare_receiver(receiver, [episode], name_ids, filler_id, 4)


def test_low_temperature_mixture_matches_hard_embedding() -> None:
    logits = torch.tensor([[2.0, 1.95, 0.1, -3.0]])
    weight = torch.tensor([[1.0, 2.0], [3.0, -4.0], [5.0, 6.0], [1.0, -1.0]])
    tau = 0.01
    top_probability = (logits / tau).softmax(dim=-1).max()
    assert 0.99 < top_probability < 1
    projection = bridge.project(logits, weight, torch.tensor([0]), ["Alice"], {}, "open", tau)
    max_distance = float((weight - projection.hard).abs().max())
    torch.testing.assert_close(
        projection.vectors, projection.hard, atol=0.01 * max_distance, rtol=0
    )


def test_chunked_and_dense_products() -> None:
    generator = torch.Generator().manual_seed(7)
    probs = torch.rand(3, 13, generator=generator).softmax(dim=-1)
    weight = torch.randn(13, 5, generator=generator)
    dense = (probs[:, :, None] * weight[None, :, :]).sum(dim=1)
    for chunk in (None, 1, 4, 20):
        torch.testing.assert_close(bridge.weighted_embeddings(probs, weight, chunk), dense)
    filler = torch.randn(3, 5, generator=generator)
    matched = bridge.match_norm(dense, filler)
    torch.testing.assert_close(matched.norm(dim=-1), filler.norm(dim=-1))


def test_untouched_row_and_wrong_normalization() -> None:
    receiver, sender = ToyBackend(False), ToyBackend(True)
    episodes = [Episode("Alice", NAMES[:4], 0), Episode("Bob", NAMES[:4], 7)]
    carrier = bridge.token_batch(receiver, [bridge.carrier_prompt(receiver, e) for e in episodes])
    filler = receiver.model.get_input_embeddings()(carrier.ids[carrier.rows, carrier.slots])
    baseline = bridge.receiver_forward(receiver, carrier)
    identity = bridge.receiver_forward(receiver, carrier, filler)
    assert (
        bridge.check_identity(identity.label_logits, baseline.label_logits, "Filler identity") == 0
    )
    torch.testing.assert_close(
        bridge.receiver_forward(receiver, carrier).label_logits, baseline.label_logits
    )
    prompts = [
        bridge.locate_prompt(sender, e.source, e.target, bridge.name_position(e)) for e in episodes
    ]
    batch = bridge.token_batch(sender, prompts)
    states, error = bridge.capture_sender(
        sender,
        batch,
        [0],
        sender.model.model.norm,
        sender.model.get_output_embeddings(),
        verify=True,
    )
    assert error == {"max_abs_error": 0.0, "relative_error": 0.0}
    assert set(states) == {(site, 0) for site in bridge.SITES}
    final = states[("final_token", 0)]
    name = states[("name_last_token", 0)]
    assert torch.equal(final[:, :-1], name[:, :-1])
    assert final[:, -1].eq(1).all() and name[:, -1].eq(0).all()
    with pytest.raises(RuntimeError, match="Logit lens check failed"):
        bridge.capture_sender(
            sender, batch, [0], nn.Identity(), sender.model.get_output_embeddings(), verify=True
        )
    with pytest.raises(ValueError, match="locate"):
        bridge.locate_prompt(sender, "The target is Alice.", "Bob", 14)


def test_constant_prediction_rotation_chance() -> None:
    episodes = [Episode(name, NAMES[:4], 0) for name in NAMES[:4]]
    rows = [rotated for episode in episodes for rotated in bridge.rotations(episode)]
    counts = PredictionCounts()
    scores = torch.zeros(len(rows), 4)
    scores[:, 2] = 1
    counts.add(ForwardResult(scores, torch.full((len(rows),), 0.5)), rows)
    assert counts.correct / counts.total == 0.25
    assert counts.predicted_labels == [0, 0, 16, 0]


def test_exclusive_final_creation(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    out.write_text("existing result")
    with pytest.raises(FileExistsError):
        bridge.write_final(str(out), {"complete": True})
    assert out.read_text() == "existing result"
    with pytest.raises(ValueError, match="incomplete"):
        bridge.write_final(str(tmp_path / "incomplete.json"), {"complete": False})


def test_main_refuses_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "result.json"
    out.write_text("existing result")

    def forbidden_load(*_args, **_kwargs):
        pytest.fail("Model loading must not start when the result exists")

    monkeypatch.setattr(bridge, "HFBackend", forbidden_load)
    with pytest.raises(FileExistsError):
        bridge.main(
            [
                "--receiver",
                "r",
                "--sender",
                "s",
                "--receiver-rev",
                "r1",
                "--sender-rev",
                "s1",
                "--out",
                str(out),
            ]
        )
    assert out.read_text() == "existing result"
