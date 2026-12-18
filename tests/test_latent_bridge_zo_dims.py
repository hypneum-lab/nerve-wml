"""CPU-only tests for the latent-bridge dimension measurement."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.linalg import hadamard
from sklearn.linear_model import LogisticRegression
from torch import Tensor, nn

from experiments.latent_bridge_zo import dims
from experiments.latent_bridge_zo.episodes import (
    NAMES,
    TEMPLATES,
    ProbeExample,
    probe_split,
    stage_rng,
)
from experiments.latent_bridge_zo.graft import ForwardResult, PreparedBatch
from experiments.latent_bridge_zo.stage0 import extract_states


class ToyTokenizer:
    """Character tokens give names multiple tokens and prompts different lengths."""

    def __init__(self, leading_space: bool = False):
        self.leading_space = leading_space

    def __call__(self, prompts: Sequence[str], **kwargs: object) -> dict[str, Tensor]:
        assert kwargs["add_special_tokens"] is False
        assert kwargs["padding"] is True
        assert kwargs["return_attention_mask"] is True
        assert kwargs["return_tensors"] == "pt"
        tokens = []
        for prompt in prompts:
            pieces = []
            i = 0
            while i < len(prompt):
                if self.leading_space and prompt[i] == " " and i + 1 < len(prompt):
                    pieces.append((65536 + ord(prompt[i + 1]), (i, i + 2)))
                    i += 2
                else:
                    pieces.append((ord(prompt[i]) + 1, (i, i + 1)))
                    i += 1
            tokens.append(pieces)
        length = max(map(len, tokens))
        ids, mask, offsets = [], [], []
        for pieces in tokens:
            pad = length - len(pieces)
            ids.append([0] * pad + [token for token, _ in pieces])
            mask.append([0] * pad + [1] * len(pieces))
            offsets.append([(0, 0)] * pad + [offset for _, offset in pieces])
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask),
                "offset_mapping": torch.tensor(offsets)}

    def decode(self, ids: list[int], **kwargs: object) -> str:
        assert kwargs == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        return "".join(" " + chr(token - 65536) if token >= 65536 else chr(token - 1)
                       for token in ids)


class TupleBlock(nn.Module):
    def forward(self, hidden: Tensor) -> tuple[Tensor, str]:
        return hidden + 1, "aux"


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([TupleBlock(), nn.Identity()])

    def forward(self, *, input_ids: Tensor, vectors: Tensor | None = None) -> list[Tensor]:
        if vectors is None:
            inputs = input_ids.double().unsqueeze(-1).expand(-1, -1, 4)
        else:
            inputs = vectors[:, None, :].expand(-1, input_ids.shape[1], -1)
        first, _ = self.blocks[0](inputs)
        last = self.blocks[1](first)
        return [inputs, first, last / 2]


class ToyBackend:
    def __init__(self, vectors: dict[str, np.ndarray] | None = None):
        self.tokenizer = ToyTokenizer()
        self.model = ToyModel()
        self.blocks = list(self.model.blocks)
        self.vectors = vectors

    def render(self, content: str) -> str:
        return f"<user>{content}</user><assistant>"

    def metadata(self) -> dict:
        return {"model_type": "toy"}

    def prepare(self, contents: Sequence[str]) -> PreparedBatch:
        batch = self.tokenizer([self.render(c) for c in contents], add_special_tokens=False,
                               padding=True, return_attention_mask=True, return_tensors="pt")
        ids = batch["input_ids"]
        vectors = (torch.from_numpy(np.stack([self.vectors[c] for c in contents]))
                   if self.vectors is not None else None)

        def hidden_states() -> list[Tensor]:
            return self.model(input_ids=ids, vectors=vectors)

        def run() -> ForwardResult:
            logits = hidden_states()[-1][:, -1, :4]
            return ForwardResult(logits, torch.ones(len(contents)))

        return PreparedBatch(run, hidden_states)


def planted_vectors(identity_scale: float, nuisance_scale: float) -> dict[str, np.ndarray]:
    # Balanced class simplex and template-only nuisance, on orthogonal axes.
    identities = hadamard(len(NAMES))[:, 1:].astype(float)
    nuisances = np.random.default_rng(42).normal(size=(len(TEMPLATES), 5))
    # Mix coordinates in the high-identity-variance case so removal leaves
    # finite nuisance variance on each coordinate of the residual.
    rotation = np.eye(20)
    if identity_scale > nuisance_scale:
        rotation, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(20, 20)))
    vectors = {
        ProbeExample(i, t).source: np.concatenate((identity_scale * identity,
                                                  nuisance_scale * nuisance)) @ rotation
        for i, identity in enumerate(identities) for t, nuisance in enumerate(nuisances)
    }
    vectors.update({template.format(name="someone"): np.concatenate((np.zeros(15),
                   nuisance_scale * nuisance)) @ rotation
                   for template, nuisance in zip(TEMPLATES, nuisances, strict=True)})
    return vectors


def probe_inputs(backend: ToyBackend, train: list[ProbeExample], test: list[ProbeExample]):
    train_states = extract_states(backend, [row.source for row in train], [0], 32)[0].numpy()
    test_states = extract_states(backend, [row.source for row in test], [0], 32)[0].numpy()
    train_y, test_y = np.array([r.target for r in train]), np.array([r.target for r in test])
    return train_states, test_states, train_y, test_y


def measure_toy(backend: ToyBackend, seed: int = 0):
    rng = stage_rng(seed, "c")
    train, test = probe_split(rng)
    train_states, test_states, train_y, test_y = probe_inputs(backend, train, test)
    anonymous_states = extract_states(backend, dims.source_prompts(test, "someone"), [0], 32)
    return dims.measure_states(
        train_states, test_states, train_y, test_y, anonymous_test=anonymous_states[0].numpy(),
        random_train_y=rng.permutation(train_y),
        class_null_labels=[rng.permutation(train_y) for _ in range(dims.DRAWS)], rng=rng,
    )


@pytest.mark.parametrize("low_variance", [False, True])
def test_planted_identity_curves(low_variance: bool) -> None:
    backend = ToyBackend(planted_vectors(1, 100) if low_variance else planted_vectors(100, 1))
    spectrum, probes = measure_toy(backend)
    assert spectrum["all_available"] == 20
    assert len(spectrum["explained_variance_ratio"]) == 20
    assert sum(spectrum["explained_variance_ratio"]) == pytest.approx(1)
    assert spectrum["unavailable_keep"] == [32, 64, 128]
    assert probes["raw", "all"] == probes["keep", "all"] == {"correct": 32, "total": 32}
    assert spectrum["raw_pca_prediction_agreement_rate"] == 1
    assert probes["class_mean", 15]["correct"] == 32
    assert probes["someone", "all"]["correct"] == 2
    assert len(spectrum["class_mean_permuted_variance_fractions"]) == dims.DRAWS
    for draw in range(dims.DRAWS):
        assert ("class_mean_permuted", 15, draw) in probes
        assert ("class_mean_permuted_basis", 15, draw) in probes
        assert ("random_keep", 4, draw) in probes
        assert ("random_remove_raw", 4, draw) in probes
        assert ("random_remove_scores", 4, draw) in probes
    if low_variance:
        assert probes["keep", 1]["correct"] == 2
        assert probes["keep", 2]["correct"] == 2
        assert probes["keep", 4]["correct"] == 2
        assert probes["remove_raw", 4]["correct"] == 32
        assert probes["remove_scores", 4]["correct"] == 32
        assert spectrum["class_mean_variance_fraction"] < 0.01
        assert spectrum["class_mean_test_variance_fraction"] < 0.01
    else:
        assert probes["keep", 4]["correct"] > 2
        assert probes["keep", 16]["correct"] == 32
        assert probes["remove_raw", 16]["correct"] < 32
        assert probes["remove_scores", 16]["correct"] < 32
        assert probes["class_mean_remove_raw", 15]["correct"] < 32
        assert spectrum["class_mean_variance_fraction"] > 0.99
        assert spectrum["class_mean_test_variance_fraction"] > 0.99


def test_participation_ratio() -> None:
    assert dims.participation_ratio(np.array([4, 2, 1, 0])) == pytest.approx(49 / 21)
    with pytest.raises(ValueError, match="variance"):
        dims.participation_ratio(np.zeros(4))


def test_random_label_control_reports_leaky_toy() -> None:
    per_seed = []
    for seed in range(5):
        rng = stage_rng(seed, "c")
        train, test = probe_split(rng)
        train_random = rng.permutation([r.target for r in train])
        test_y = np.array([r.target for r in test])
        # Train states leak shuffled labels and test states leak the true labels.
        vectors = {
            r.source: np.eye(len(NAMES))[label]
            for r, label in zip(train + test, [*train_random, *test_y], strict=True)
        }
        train_states, test_states, _, _ = probe_inputs(ToyBackend(vectors), train, test)
        count = dims.probe_counts(train_states, test_states, train_random, test_y)
        per_seed.append({"seed": seed, **count})
    key = ("sender", "final", 0, "random_labels", "raw")
    key2 = ("sender", "final", 1, "random_labels", "raw")
    key3 = ("sender", "final", 1, "random_labels", "keep_8")
    at_chance = [{"seed": seed, "correct": 2, "total": 32} for seed in range(5)]
    result = dims.random_label_summary(dims.summarize(
        {key: per_seed, key2: per_seed, key3: at_chance}, list(range(5)),
    ))
    assert result["random_labels_passed"] is False
    assert result["n_pooled_tests"] == 2
    assert result["wilson_level"] == pytest.approx(0.975)
    assert result["tests"][0]["correct"] == result["tests"][0]["total"] == 320
    assert result["tests"][1]["passed"] is True
    # Pool layers before checking: individual cells can deviate in either direction.
    result = dims.random_label_summary(dims.summarize({
        key: [{"seed": 0, "correct": 0, "total": 320}],
        key2: [{"seed": 0, "correct": 40, "total": 320}],
    }, [0]))
    assert result["random_labels_passed"] is True


def test_name_capture_with_left_padding_and_different_positions() -> None:
    backend = ToyBackend()
    examples = [ProbeExample(0, 0), ProbeExample(1, 7), ProbeExample(14, 1)]
    prompts = [backend.render(row.source) for row in examples]
    length = max(map(len, prompts))
    expected_positions = [
        length - len(p) + p.index(NAMES[row.target]) + len(NAMES[row.target]) - 1
        for row, p in zip(examples, prompts, strict=True)
    ]
    assert len(set(map(len, prompts))) > 1
    assert len(set(expected_positions)) > 1
    positions, _ = dims.name_positions(backend, examples)
    assert positions.tolist() == expected_positions
    states, errors = dims.extract_name_states(backend, examples, [0, 1], 3)
    expected = torch.tensor([ord(NAMES[r.target][-1]) + 2 for r in examples], dtype=torch.float64)
    for state in states.values():
        torch.testing.assert_close(state, expected[:, None].expand(-1, 4))
    assert errors == {0: 0.0}
    assert all(not block._forward_hooks for block in backend.blocks)


def test_position_capture_checks_and_hook_removal() -> None:
    backend = ToyBackend()
    examples = [ProbeExample(0, 0), ProbeExample(1, 7)]
    prepared = backend.prepare([r.source for r in examples])
    positions, _ = dims.name_positions(backend, examples)
    states = dims.capture_positions(backend.blocks, prepared.run, [0, 1], positions)
    states[0] += 1
    with pytest.raises(RuntimeError, match="consistency failed"):
        dims.check_position_capture(backend.blocks, prepared.hidden_states, states, positions)
    with pytest.raises(ValueError, match="positions"):
        dims.capture_positions(backend.blocks, prepared.run, [0, 1], torch.tensor([999, 999]))
    assert all(not block._forward_hooks for block in backend.blocks)
    with pytest.raises(RuntimeError, match="below the last"):
        dims.check_position_capture(
            backend.blocks, prepared.hidden_states, {1: states[1]}, positions,
        )


def test_name_span_must_decode_to_name(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = ToyBackend()
    monkeypatch.setattr(backend.tokenizer, "decode", lambda *args, **kwargs: "wrong")
    with pytest.raises(ValueError, match="decodes to"):
        dims.name_positions(backend, [ProbeExample(0, 0)])


def test_name_position_accepts_leading_space_and_first_source_occurrence() -> None:
    backend = ToyBackend()
    backend.tokenizer = ToyTokenizer(leading_space=True)
    row = ProbeExample(0, 0)
    backend.render = lambda source: f"Alice outside source. {source} {source}"
    prompt = backend.render(row.source)
    positions, ids = dims.name_positions(backend, [row])
    expected_end = prompt.index(row.source) + row.source.index("Alice") + len("Alice")
    batch = backend.tokenizer([prompt], add_special_tokens=False, padding=True,
                              return_attention_mask=True, return_tensors="pt")
    last = positions.item()
    assert batch["offset_mapping"][0, last, 1].item() == expected_end
    first = last - len("Alice") + 1
    assert backend.tokenizer.decode(ids[0, first:last + 1].tolist(), skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False) == " Alice"


def test_name_capture_rejects_mismatched_forward_tokenization() -> None:
    class MismatchTokenizer(ToyTokenizer):
        def __call__(self, prompts: Sequence[str], **kwargs: object) -> dict[str, Tensor]:
            batch = super().__call__(prompts, **kwargs)
            if not kwargs.get("return_offsets_mapping"):
                batch["input_ids"][:, -1] += 1
            return batch

    backend = ToyBackend()
    backend.tokenizer = MismatchTokenizer()
    with pytest.raises(RuntimeError, match="input_ids differ"):
        dims.extract_name_states(backend, [ProbeExample(0, 0)], [0, 1], 1)
    assert not backend.model._forward_pre_hooks
    assert all(not block._forward_hooks for block in backend.blocks)


@pytest.mark.parametrize("leaky", [False, True])
def test_cli_measures_both_models_and_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leaky: bool,
) -> None:
    if leaky:
        rng = stage_rng(0, "c")
        train, test = probe_split(rng)
        labels = [*rng.permutation([r.target for r in train]), *[r.target for r in test]]
        noise = np.random.default_rng(1)
        vectors = {
            row.source: np.concatenate((np.eye(len(NAMES))[label], noise.normal(size=4)))
            for row, label in zip(train + test, labels, strict=True)
        }
        vectors.update({template.format(name="someone"): np.zeros(20) for template in TEMPLATES})
    else:
        vectors = planted_vectors(100, 1)
    monkeypatch.setattr(dims, "HFBackend", lambda *args: ToyBackend(vectors))
    out = tmp_path / "dims.json"
    args = ["--receiver", "r", "--sender", "s", "--receiver-rev", "r1", "--sender-rev", "s1",
            "--out", str(out), "--seeds", "0", "--device", "cpu"]
    dims.main(args)
    result = json.loads(out.read_text())
    partial = json.loads(out.with_suffix(".json.partial").read_text())
    assert result["complete"] is True and partial["complete"] is False
    assert result["completed"] == partial["completed"] == [0]
    assert result["models"]["receiver"]["revision"] == "r1"
    assert result["models"]["sender"]["revision"] == "s1"
    assert isinstance(result["checks"]["random_labels_passed"], bool)
    assert result["checks"]["random_labels"]["n_pooled_tests"] == 12
    assert "full_pca_equals_raw" not in result["checks"]
    assert partial["checks"]["random_labels_passed"] is None
    assert result["spectrum"]["max_reported_components"] == 20
    assert len(result["probe"]["splits"][0]["train_templates"]) == 6
    assert len(result["probe"]["splits"][0]["test_templates"]) == 2
    assert "optimistic" in result["probe"]["wilson_note"]
    assert {(r["model"], r["position"], r["layer"]) for r in result["spectrum"]["per_seed"]} == {
        (model, position, layer) for model in ("receiver", "sender")
        for position in ("final", "name") for layer in (0, 1)
    }
    for cell in result["cells"]:
        assert cell["per_seed"][0]["total"] == cell["pooled"]["total"] == 32
        assert len(cell["pooled"]["wilson_95"]) == 2
        if cell["method"] == "someone":
            assert cell["pooled"]["at_chance"] is True
    if leaky:
        assert result["checks"]["random_labels_passed"] is False
        raw_and_full = {
            (c["model"], c["position"], c["layer"], c["method"]): c["pooled"]["correct"]
            for c in result["cells"] if c["components"] == "all" and c["method"] in ("raw", "keep")
        }
        assert any(
            raw_and_full[model, position, layer, "raw"]
            != raw_and_full[model, position, layer, "keep"]
            for model, position, layer, method in raw_and_full if method == "raw"
        )
    with pytest.raises(FileExistsError):
        dims.main(args)
    assert json.loads(out.read_text()) == result


def test_wide_toy_and_different_full_pca_counts() -> None:
    rng = np.random.default_rng(42)
    vectors = {ProbeExample(i, t).source: rng.normal(size=256)
               for i in range(len(NAMES)) for t in range(len(TEMPLATES))}
    vectors.update({template.format(name="someone"): rng.normal(size=256)
                    for template in TEMPLATES})
    spectrum, probes = measure_toy(ToyBackend(vectors))
    assert spectrum["all_available"] == spectrum["max_reported_components"] == 95
    assert len(spectrum["explained_variance_ratio"]) == 95
    assert spectrum["unavailable_keep"] == [128]
    assert spectrum["unavailable_random_keep"] == [128]
    assert ("keep", 128) not in probes
    assert probes["raw", "all"] != probes["keep", "all"]
    assert 0 <= spectrum["raw_pca_prediction_agreement_rate"] < 1
    assert spectrum["pca_checks"]["relative_reconstruction_error"] < 1e-6
    assert spectrum["pca_checks"]["orthonormality_max_abs_error"] < 1e-8


def test_projection_and_random_direction_invariants() -> None:
    rng = np.random.default_rng(12)
    states = rng.normal(size=(96, 256))
    states -= states.mean(axis=0)
    _, _, directions = np.linalg.svd(states, full_matrices=False)
    directions = directions[:95]
    dims.pca_checks(states, states @ directions.T, directions)
    with pytest.raises(RuntimeError, match="reconstruction"):
        dims.pca_checks(states, states @ directions[:8].T, directions[:8])
    with pytest.raises(RuntimeError, match="orthonormality"):
        dims.pca_checks(states, states @ directions.T / 2, 2 * directions)
    random_basis = dims.random_directions(directions, np.random.default_rng(23))
    np.testing.assert_allclose(random_basis @ random_basis.T, np.eye(95), atol=1e-12)
    np.testing.assert_allclose(random_basis, random_basis @ directions.T @ directions, atol=1e-12)
    np.testing.assert_array_equal(
        random_basis, dims.random_directions(directions, np.random.default_rng(23)),
    )
    other_basis = dims.random_directions(directions, np.random.default_rng(24))
    assert not np.allclose(random_basis[:8], other_basis[:8])
    for basis in (directions[:8], random_basis[:8]):
        residual = dims.project_out(states, basis)
        np.testing.assert_allclose(residual @ basis.T, 0, atol=1e-12)


def test_subspace_nonconvergence_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = stage_rng(0, "c")
    train, test = probe_split(rng)
    arrays = probe_inputs(ToyBackend(planted_vectors(100, 1)), train, test)
    train_states, test_states, train_y, test_y = arrays
    monkeypatch.setattr(dims, "LogisticRegression", lambda **kw: LogisticRegression(
        **{**kw, "max_iter": 1},
    ))
    assert dims.probe_counts(train_states, test_states, train_y, test_y) == {"converged": False}
    with pytest.raises(RuntimeError, match="Raw full-width probe did not converge"):
        dims.fit_probe(train_states, train_y, strict=True)
    key = ("sender", "final", 0, "random_labels", "keep_8")
    per_seed = [{"seed": 0, "converged": False}, {"seed": 1, "correct": 2, "total": 32}]
    cell = dims.summarize({key: per_seed}, [0, 1])[0]
    assert cell["per_seed"][0] == {"seed": 0, "converged": False}
    assert cell["pooled"]["total"] == 32
    assert cell["pooled"]["nonconverged_seeds"] == 1
    assert dims.random_label_summary([cell])["random_labels_passed"] is False
