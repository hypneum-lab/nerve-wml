"""L1 tests for the latent-bridge episode, graft and reporting primitives."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import graft, stage0
from experiments.latent_bridge_zo.episodes import (
    NAMES,
    TEMPLATES,
    Episode,
    derange_targets,
    generate_episodes,
    probe_split,
    stage_rng,
)
from experiments.latent_bridge_zo.graft import (
    Forward,
    ForwardResult,
    PreparedBatch,
    capture_states,
    check_capture_consistency,
    check_grafts,
    check_transplant,
    graft_forward,
    wilson_interval,
)
from experiments.latent_bridge_zo.hf_backend import HFBackend
from experiments.latent_bridge_zo.stage0 import Config, parse_args, run_stage0


def test_episode_determinism_and_validity() -> None:
    episodes = generate_episodes(100, stage_rng(7, "a"))
    assert episodes == generate_episodes(100, stage_rng(7, "a"))
    assert episodes != generate_episodes(100, stage_rng(7, "b"))
    for episode in episodes:
        assert len(set(episode.candidates)) == 4
        assert set(episode.candidates) <= set(NAMES)
        assert episode.candidates[episode.correct_label] == episode.target
        assert episode.text == episode.source + "\n" + episode.question


def test_labels_are_uniform() -> None:
    episodes = generate_episodes(12000, stage_rng(21, "a"))
    counts = np.bincount([e.correct_label for e in episodes], minlength=4)
    # A generous fixed-seed tolerance around the analytical uniform law.
    assert np.all(np.abs(counts / len(episodes) - 0.25) < 0.02)


def test_target_derangement() -> None:
    for seed in range(10):
        rng = stage_rng(seed, "b")
        episodes = generate_episodes(37, rng)
        perm = derange_targets(episodes, rng)
        replay = stage_rng(seed, "b")
        assert episodes == generate_episodes(37, replay)
        assert np.array_equal(perm, derange_targets(episodes, replay))
        assert sorted(perm) == list(range(len(episodes)))
        assert all(i != j and episodes[i].target != episodes[j].target
                   for i, j in enumerate(perm))
    rows = [Episode("Alice", NAMES[:4], 0)] * 3 + [Episode("Bob", NAMES[:4], 0)]
    with pytest.raises(ValueError, match="impossible"):
        derange_targets(rows, stage_rng(0, "b"))


def test_probe_split_has_all_classes_and_no_template_leakage() -> None:
    train, test = probe_split(stage_rng(0, "c"))
    for rows in (train, test):
        assert {row.target for row in rows} == set(range(len(NAMES)))
        for template in {row.template for row in rows}:
            targets = {row.target for row in rows if row.template == template}
            assert targets == set(range(len(NAMES)))
    train_templates = {row.template for row in train}
    test_templates = {row.template for row in test}
    assert train_templates.isdisjoint(test_templates)
    assert train_templates | test_templates == set(range(len(TEMPLATES)))


class Residual(nn.Module):
    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + 1


class TupleResidual(nn.Module):
    def forward(self, hidden: Tensor) -> tuple[Tensor, str]:
        return hidden + 2, "auxiliary"


class ToyModel(nn.Module):
    """Three residual blocks, including a tuple-valued block, and final norm."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([Residual(), TupleResidual(), Residual()])

    def hidden_states(self, hidden: Tensor) -> list[Tensor]:
        initial = hidden
        hidden = self.blocks[0](hidden)
        first = hidden
        hidden, auxiliary = self.blocks[1](first)
        assert auxiliary == "auxiliary"
        second = hidden
        hidden = self.blocks[2](hidden)
        return [initial, first, second, hidden / 2]

    def forward(self, hidden: Tensor) -> Tensor:
        return self.hidden_states(hidden)[-1][:, -1, :4]


def toy_score(logits: Tensor) -> ForwardResult:
    # One additional vocabulary logit gives the four labels half the mass.
    full = torch.cat((logits, logits.logsumexp(dim=-1, keepdim=True)), dim=-1)
    return ForwardResult(logits, full.softmax(dim=-1)[:, :4].sum(dim=-1))


def toy_prepare(model: ToyModel, inputs: Tensor) -> PreparedBatch:
    return PreparedBatch(lambda: toy_score(model(inputs)), lambda: model.hidden_states(inputs))


@pytest.fixture
def toy() -> tuple[ToyModel, Tensor]:
    return ToyModel(), torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)


@pytest.mark.parametrize("layer", [0, 1, 2])
@pytest.mark.parametrize("mode", ["replace", "add_norm"])
def test_graft_formula_and_only_final_token(
    toy: tuple[ToyModel, Tensor], layer: int, mode: str
) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    observed: list[Tensor] = []

    def observe(_module: nn.Module, _args: tuple, output: Tensor | tuple) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        observed.append(hidden.clone())

    # Preceding block increments sum to 1, 3 and 4 respectively.
    baseline_hidden = inputs + (1, 3, 4)[layer]
    vector = torch.tensor([[2.0, 0, 0, 0], [0, 3.0, 0, 0]])
    def run() -> ForwardResult:
        # The graft hook is already registered when run is called.
        handle = blocks[layer].register_forward_hook(observe)
        try:
            return toy_score(model(inputs))
        finally:
            handle.remove()

    logits = graft_forward(blocks, run, layer, vector, mode).label_logits
    expected = vector
    if mode == "add_norm":
        h = baseline_hidden[:, -1]
        expected = h + h.norm(dim=-1, keepdim=True) * vector / vector.norm(dim=-1, keepdim=True)
    assert torch.allclose(logits, (expected + (3, 1, 0)[layer]) / 2)
    assert torch.equal(observed[0][:, :-1], baseline_hidden[:, :-1])
    assert torch.allclose(observed[0][:, -1], expected)


def test_identity_zero_and_hook_removal(toy: tuple[ToyModel, Tensor]) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    prepared = toy_prepare(model, inputs)
    run = prepared.run
    baseline = run().label_logits
    checks = check_grafts(blocks, prepared)
    assert torch.equal(baseline, checks.baseline.label_logits)
    assert checks.identity_errors == {0: 0.0, 1: 0.0, 2: 0.0}
    assert checks.zero_change > 0
    assert checks.transplant_error == 0.0
    assert checks.transplant_baseline_change > 0
    assert checks.capture_errors == {0: 0.0, 1: 0.0}
    assert torch.equal(run().label_logits, baseline)
    _, states = capture_states(blocks, run, [1])
    zero = torch.zeros_like(states[1])
    assert not torch.equal(graft_forward(blocks, run, 1, zero, "replace").label_logits, baseline)
    assert torch.equal(run().label_logits, baseline)


def test_hook_removed_when_forward_raises(toy: tuple[ToyModel, Tensor]) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    baseline = model(inputs)

    def broken_forward() -> ForwardResult:
        model(inputs)
        raise RuntimeError("deliberate failure")

    with pytest.raises(RuntimeError, match="deliberate"):
        graft_forward(blocks, broken_forward, 1, torch.zeros((2, 4)), "replace")
    assert torch.equal(model(inputs), baseline)
    with pytest.raises(RuntimeError, match="did not execute"):
        graft_forward(blocks, lambda: toy_score(baseline), 1, torch.zeros((2, 4)), "replace")


def test_transplant_rejects_wrong_position(
    toy: tuple[ToyModel, Tensor], monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    run = toy_prepare(model, inputs).run
    baseline, states = capture_states(blocks, run, [2])

    def wrong_graft(
        blocks: Sequence[nn.Module], run: Forward, layer: int, vector: Tensor, mode: str,
    ) -> ForwardResult:
        assert mode == "replace"

        def hook(_module: nn.Module, _args: tuple, output: Tensor) -> Tensor:
            output = output.clone()
            output[:, 0, :] = vector
            return output

        handle = blocks[layer].register_forward_hook(hook)
        try:
            return run()
        finally:
            handle.remove()

    monkeypatch.setattr(graft, "graft_forward", wrong_graft)
    with pytest.raises(RuntimeError, match="Cross-prompt transplant failed"):
        check_transplant(blocks, run, baseline.label_logits, states[2])


def test_transplant_rejects_rotated_blocks(toy: tuple[ToyModel, Tensor]) -> None:
    class ContextResidual(nn.Module):
        def forward(self, hidden: Tensor) -> Tensor:
            return hidden + hidden[:, :1, :]

    model, inputs = toy
    # The true last block mixes context from the untouched first position.
    model.blocks[2] = ContextResidual()
    blocks = list(model.blocks)
    run = toy_prepare(model, inputs).run
    baseline, states = capture_states(blocks, run, [2])
    assert check_transplant(blocks, run, baseline.label_logits, states[2])[0] == 0
    rotated = blocks[1:] + blocks[:1]
    baseline, wrong_states = capture_states(rotated, run, [2])
    with pytest.raises(RuntimeError, match="Cross-prompt transplant failed"):
        check_transplant(rotated, run, baseline.label_logits, wrong_states[2])


def test_transplant_rejects_vacuous_baseline(toy: tuple[ToyModel, Tensor]) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    run = toy_prepare(model, inputs[:1].repeat(2, 1, 1)).run
    baseline, states = capture_states(blocks, run, [2])
    with pytest.raises(RuntimeError, match="vacuous"):
        check_transplant(blocks, run, baseline.label_logits, states[2])


def test_capture_consistency_rejects_shifted_index(toy: tuple[ToyModel, Tensor]) -> None:
    model, inputs = toy
    blocks = list(model.blocks)
    prepared = toy_prepare(model, inputs)
    _, states = capture_states(blocks, prepared.run, [0, 1])
    assert check_capture_consistency(blocks, prepared.hidden_states, states) == {0: 0, 1: 0}
    with pytest.raises(RuntimeError, match="Capture consistency failed at block 0"):
        check_capture_consistency(blocks, prepared.hidden_states, {0: states[1]})


@pytest.mark.parametrize("correct,total,expected", [
    (0, 10, (0.0, 0.2775328)),
    (5, 10, (0.2365931, 0.7634069)),
])
def test_wilson_interval(correct: int, total: int, expected: tuple[float, float]) -> None:
    # Hand substitution of p=0 and p=1/2, n=10 into the Wilson formula.
    assert wilson_interval(correct, total) == pytest.approx(expected, abs=1e-7)


class ToyBackend:
    def __init__(self) -> None:
        self.model = ToyModel()
        self.blocks = list(self.model.blocks)

    def render(self, content: str) -> str:
        return f"user: {content}\nassistant: "

    def prepare(self, contents: Sequence[str]) -> PreparedBatch:
        inputs = torch.zeros((len(contents), 2, len(NAMES)))
        for row, content in enumerate(contents):
            options = [line[3:] for line in content.splitlines()
                       if line[:3] in ("A. ", "B. ", "C. ", "D. ")]
            if options:
                # The question is sensitive to the order and identity of candidates.
                inputs[row, -1, :4] = torch.tensor([NAMES.index(name) for name in options])
                if not content.startswith("A. "):
                    source = content.splitlines()[0]
                    target = next(i for i, name in enumerate(options) if name in source)
                    inputs[row, -1, target] = len(NAMES)
            else:
                for target, name in enumerate(NAMES):
                    inputs[row, -1, target] = float(name in content)
        return toy_prepare(self.model, inputs)

    def metadata(self) -> dict:
        return {"label_token_ids": {"A": 0, "B": 1, "C": 2, "D": 3}}


def test_toy_stage0_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "stage0.json"
    monkeypatch.setattr(stage0, "HFBackend", lambda _path, _rev, _device: ToyBackend())
    argv = [
        "--receiver", "receiver-dir", "--sender", "sender-dir",
        "--receiver-rev", "r-rev", "--sender-rev", "s-rev", "--out", str(path),
        "--n-episodes", "16", "--seeds", "0", "1", "--layer-stride", "8",
        "--batch-size", "7", "--device", "cpu",
    ]
    stage0.main(argv)
    result = json.loads(path.read_text())
    assert result["complete"] is True
    assert result["completed"] == {"a": [0, 1], "b": [0, 1], "c": [0, 1]}
    assert result["layer_grid"] == {"layers": [0, 2], "always_includes_last_block": True}
    assert result["probe"]["standardizer"].startswith("StandardScaler")
    assert set(result["rendered_prompts"]["receiver"]) == {"text", "question", "source"}
    assert all(prompt.startswith("user: ") and prompt.endswith("assistant: ")
               for prompt in result["rendered_prompts"]["receiver"].values())
    assert result["config"]["receiver_rev"] == "r-rev"
    assert result["config"]["sender_rev"] == "s-rev"
    assert result["config"]["seeds"] == [0, 1]
    assert len(result["checks"]["per_seed"]) == 2
    for checks in result["checks"]["per_seed"]:
        assert checks["rows"] == 16
        assert {check["layer"] for check in checks["identity"]} == {0, 1, 2}
        assert all(check["passed"] for check in checks["identity"])
        assert checks["zero_graft"]["passed"]
        assert checks["last_block_transplant"]["passed"]
        assert checks["last_block_transplant"]["max_abs_error"] <= 1e-4
        assert checks["last_block_transplant"]["min_batch_max_baseline_change"] > 1e-4
        assert {check["layer"] for check in checks["capture_consistency"]} == {0, 1}
        assert all(check["max_abs_error"] <= 1e-4 for check in checks["capture_consistency"])
        assert checks["mean_label_mass"] == pytest.approx(0.5)
    assert {cell["condition"] for cell in result["cells"] if cell["stage"] == "a"} == {
        "text", "no_info"
    }
    assert {
        (cell["source_layer"], cell["target_layer"], cell["mode"], cell["condition"])
        for cell in result["cells"] if cell["stage"] == "b"
    } == {
        (k, j, mode, condition) for k in (0, 2) for j in (0, 2)
        for mode in ("replace", "add_norm") for condition in ("intact", "deranged")
    }
    assert {(cell["model"], cell["layer"]) for cell in result["cells"] if cell["stage"] == "c"} == {
        (model, layer) for model in ("sender", "receiver") for layer in range(3)
    }
    for cell in result["cells"]:
        total = 32 if cell["stage"] == "c" else 16
        assert [row["seed"] for row in cell["per_seed"]] == [0, 1]
        assert all(row["total"] == total for row in cell["per_seed"])
        assert cell["pooled"]["total"] == 2 * total
        assert cell["pooled"]["correct"] == sum(row["correct"] for row in cell["per_seed"])
        assert cell["pooled"]["accuracy"] == cell["pooled"]["correct"] / (2 * total)
        low, high = cell["pooled"]["wilson_95"]
        assert 0 <= low <= high <= 1
        if cell["stage"] == "c":
            assert cell["pooled"]["accuracy"] == 1.0
        else:
            assert sum(cell["pooled"]["predicted_labels"]) == 2 * total
            assert all(sum(row["predicted_labels"]) == total for row in cell["per_seed"])
            if cell["stage"] == "a":
                assert cell["pooled"]["mean_label_mass"] == pytest.approx(0.5)
                if cell["condition"] == "text":
                    assert cell["pooled"]["accuracy"] == 1.0
            else:
                for row in cell["per_seed"]:
                    assert 0 <= row["source_target_chosen"] <= row["source_target_present"] <= total
                    if cell["condition"] == "intact":
                        assert row["source_target_present"] == row["source_target_chosen"] == 0
                for key in ("source_target_chosen", "source_target_present"):
                    assert cell["pooled"][key] == sum(row[key] for row in cell["per_seed"])
    for split in result["probe"]["splits"]:
        assert set(split["train_templates"]).isdisjoint(split["test_templates"])
    partial = json.loads(Path(str(path) + ".partial").read_text())
    assert partial["complete"] is False
    assert partial["cells"] == result["cells"]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        stage0.main(argv)
    assert path.read_bytes() == original


def test_known_prediction_and_source_counters(tmp_path: Path) -> None:
    rows = [
        Episode("Alice", ("Alice", "Bob", "Emma", "Frank"), 0),
        Episode("Bob", ("Emma", "Bob", "Grace", "Henry"), 0),
        Episode("Carol", ("David", "Emma", "Carol", "Alice"), 0),
        Episode("David", ("Emma", "Frank", "Grace", "David"), 0),
    ]
    config = Config("r", "s", "r-rev", "s-rev", str(tmp_path / "counters.json"),
                    n_episodes=4, seeds=(0,), batch_size=3, device="cpu", layer_stride=8)
    receiver = ToyBackend()
    results = stage0.Results()
    stage0.receiver_competence(receiver, rows, config, 0, results)
    stage0.self_graft(receiver, rows, [1, 2, 3, 0], config, 0, results)
    cells = results.summarize({"a": [0], "b": [0]})
    for cell in cells:
        counts = cell["pooled"]
        assert counts["total"] == 4
        if cell["stage"] == "a":
            assert counts["mean_label_mass"] == pytest.approx(0.5)
            if cell["condition"] == "text":
                assert counts["correct"] == 4
                assert counts["predicted_labels"] == [1, 1, 1, 1]
            else:
                assert counts["correct"] == 0
                assert counts["predicted_labels"] == [0, 1, 1, 2]
        elif cell["mode"] == "replace":
            assert counts["predicted_labels"] == [1, 1, 1, 1]
            if cell["condition"] == "intact":
                assert counts["correct"] == 4
                assert counts["source_target_present"] == counts["source_target_chosen"] == 0
            else:
                assert counts["correct"] == 0
                # Bob is present and chosen, Carol and Alice are absent, and
                # David is present but the predicted label points to Alice.
                assert counts["source_target_present"] == 2
                assert counts["source_target_chosen"] == 1


def test_partial_survives_late_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "interrupted.json"
    partial_path = Path(str(path) + ".partial")
    config = Config("r", "s", "r-rev", "s-rev", str(path), n_episodes=16,
                    seeds=(0, 1), device="cpu", stages=("a", "b"), batch_size=7, layer_stride=8)
    original_checks = stage0.receiver_checks
    original_graft = stage0.self_graft

    def interrupt(
        receiver: stage0.Backend, episodes: list[Episode], config: Config, seed: int,
    ) -> dict:
        if seed == 1:
            saved = json.loads(partial_path.read_text())
            assert saved["completed"] == {"a": [0], "b": [0]}
            assert saved["complete"] is False
            raise RuntimeError("interrupted after first seed")
        return original_checks(receiver, episodes, config, seed)

    def observe_graft(
        receiver: stage0.Backend, episodes: list[Episode], permutation: Sequence[int],
        config: Config, seed: int, results: stage0.Results,
    ) -> None:
        saved = json.loads(partial_path.read_text())
        assert saved["completed"] == {"a": [0], "b": []}
        assert {cell["stage"] for cell in saved["cells"]} == {"a"}
        original_graft(receiver, episodes, permutation, config, seed, results)

    monkeypatch.setattr(stage0, "receiver_checks", interrupt)
    monkeypatch.setattr(stage0, "self_graft", observe_graft)
    with pytest.raises(RuntimeError, match="interrupted after first seed"):
        run_stage0(config, ToyBackend(), None)
    saved = json.loads(partial_path.read_text())
    assert saved["completed"] == {"a": [0], "b": [0]}
    assert not path.exists()
    assert all([row["seed"] for row in cell["per_seed"]] == [0] for cell in saved["cells"])


def test_final_creation_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "raced.json"
    monkeypatch.setattr(stage0, "HFBackend", lambda _path, _rev, _device: ToyBackend())

    def race(config: Config, receiver: ToyBackend, sender: ToyBackend | None) -> dict:
        path.write_text("existing result")
        return {"complete": True}

    monkeypatch.setattr(stage0, "run_stage0", race)
    with pytest.raises(FileExistsError):
        stage0.main([
            "--receiver", "r", "--sender", "s", "--receiver-rev", "a", "--sender-rev", "b",
            "--out", str(path), "--stages", "a",
        ])
    assert path.read_text() == "existing result"


def test_stage0_rejects_ineffective_graft(tmp_path: Path) -> None:
    class BlindBackend(ToyBackend):
        def prepare(self, contents: Sequence[str]) -> PreparedBatch:
            prepared = super().prepare(contents)
            return PreparedBatch(
                lambda: toy_score(torch.zeros_like(prepared.run().label_logits)),
                prepared.hidden_states,
            )

    path = tmp_path / "invalid.json"
    config = Config("r", "s", "r-rev", "s-rev", str(path), n_episodes=16,
                    seeds=(0,), device="cpu", stages=("a",))
    with pytest.raises(RuntimeError, match="vacuous"):
        run_stage0(config, BlindBackend(), None)
    assert not path.exists()


def test_smoke_configuration() -> None:
    config = parse_args([
        "--receiver", "r", "--sender", "s", "--receiver-rev", "a", "--sender-rev", "b",
        "--out", "result.json", "--smoke",
    ])
    assert (config.seeds, config.n_episodes, config.layer_stride) == ((0, 1), 16, 8)


@pytest.mark.parametrize("fused_label", [True, False])
def test_hf_rejects_bad_label_context_or_missing_loading_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fused_label: bool,
) -> None:
    class Tokenizer:
        pad_token_id = 0
        chat_template = "toy chat template"

        def apply_chat_template(self, *_args, **_kwargs) -> str:
            return "assistant: "

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            labels = {"A": 1, "B": 2, "C": 3, "D": 4}
            if text in labels:
                return [labels[text]]
            if text == "assistant: ":
                return [5]
            if fused_label:
                return [6]
            return [5, labels[text[-1]]]

    def incomplete_load(*_args, **_kwargs) -> tuple[None, dict]:
        if fused_label:
            pytest.fail("A context-incompatible tokenizer should fail before model loading")
        # A missing diagnostic key cannot be interpreted as a successful load.
        return None, {"missing_keys": [], "mismatched_keys": []}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: Tokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=incomplete_load),
    ))
    if fused_label:
        with pytest.raises(ValueError, match="does not append its scored token in context"):
            HFBackend(str(tmp_path), "local", "cpu")
    else:
        with pytest.raises(RuntimeError, match="missing required diagnostic keys"):
            HFBackend(str(tmp_path), "local", "cpu")


@pytest.mark.slow
def test_qwen2_left_padding_offline(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    tokens = ["[PAD]", "[UNK]", "A", "B", "C", "D", "user", "assistant", "target", *NAMES]
    vocabulary = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
    )
    fast.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}"
        "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    )
    fast.save_pretrained(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        config = Qwen2Config(
            vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            pad_token_id=0,
        )
        Qwen2ForCausalLM(config).save_pretrained(tmp_path)

    backend = HFBackend(str(tmp_path), "local-test", "cpu")
    short, long = "Alice", "Alice Bob Carol target"
    alone = backend.prepare([short]).run()
    prepared = backend.prepare([long, short])
    padded = prepared.run()
    torch.testing.assert_close(alone.label_logits[0], padded.label_logits[1], atol=1e-4, rtol=0)
    torch.testing.assert_close(alone.label_mass[0], padded.label_mass[1], atol=1e-4, rtol=0)
    with torch.no_grad():
        ids = backend.tokenizer.encode(backend.render(short), add_special_tokens=False)
        full = backend.model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
        mass = full.softmax(dim=-1)[list(backend.label_ids)].sum()
    torch.testing.assert_close(alone.label_mass[0], mass, atol=1e-4, rtol=0)
    checks = check_grafts(backend.blocks, prepared)
    assert checks.transplant_error <= 1e-4
    assert checks.capture_errors[0] <= 1e-4


def test_check_forward_tolerates_float32_mass_rounding() -> None:
    from experiments.latent_bridge_zo.graft import MASS_ATOL, ForwardResult, check_forward

    logits = torch.zeros(2, 4)
    check_forward(ForwardResult(logits, torch.tensor([1.0000038, 0.5])))
    with pytest.raises(ValueError, match="probability mass"):
        check_forward(ForwardResult(logits, torch.tensor([1.0 + 10 * MASS_ATOL, 0.5])))
    with pytest.raises(ValueError, match="probability mass"):
        check_forward(ForwardResult(logits, torch.tensor([float("nan"), 0.5])))
