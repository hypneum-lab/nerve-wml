"""CPU-only tests for relative-anchor reconstruction and reporting."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import anchors, stage0
from experiments.latent_bridge_zo.anchor_texts import ANCHOR_TEXTS
from experiments.latent_bridge_zo.anchors import (
    CenteredAnchors,
    anchor_weights,
    reconstructed_vectors,
)
from experiments.latent_bridge_zo.episodes import (
    NAMES,
    TEMPLATES,
    derange_targets,
    generate_episodes,
    probe_split,
    stage_rng,
)
from experiments.latent_bridge_zo.graft import ForwardResult, PreparedBatch, graft_forward


def test_anchor_pool_rules() -> None:
    forbidden = re.compile(
        r"\b(?:" + "|".join((*NAMES, "target", "option", "answer")) + r")\b", re.I,
    )
    assert len(ANCHOR_TEXTS) >= 600
    assert len(set(ANCHOR_TEXTS)) == len(ANCHOR_TEXTS)
    assert all(text.endswith(".") and not forbidden.search(text) for text in ANCHOR_TEXTS)
    assert all(name.lower() not in text.lower() for text in ANCHOR_TEXTS for name in NAMES)


@pytest.mark.parametrize("weighting", (*anchors.WEIGHTINGS, anchors.TOP1))
def test_weights_normalized_and_sparse(weighting: anchors.Weighting) -> None:
    scores = torch.linspace(-1, 1, 256).repeat(3, 1)
    weights = anchor_weights(scores, weighting.tau, weighting.top_m)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(3, dtype=weights.dtype))
    expected = weighting.top_m or scores.shape[1]
    assert (weights.count_nonzero(dim=1) == expected).all()
    if weighting.top_m is not None:
        assert (weights[:, :-expected] == 0).all()
        torch.testing.assert_close(
            weights[:, -expected:],
            (scores[:, -expected:].double() / weighting.tau).softmax(dim=-1),
        )


# The sender and receiver share a canonical identity/template space, but
# expose different widths and coordinate systems through an isometric map.
WIDTH = len(NAMES) + len(TEMPLATES) + 2


class CandidateReadout(nn.Module):
    def __init__(self, encoding: Tensor) -> None:
        super().__init__()
        self.register_buffer("encoding", encoding)

    def forward(self, hidden: Tensor) -> Tensor:
        canonical = hidden @ self.encoding.T
        logits = (canonical[:, :4, :len(NAMES)] * canonical[:, -1:, :len(NAMES)]).sum(dim=-1)
        result = hidden.clone()
        result[:, -1, :4] = logits
        return result


class ShiftBlock(nn.Module):
    def __init__(self, width: int, shift: int, scale: float) -> None:
        super().__init__()
        self.shift = shift
        self.register_buffer("scales", torch.linspace(1, scale, width))

    def forward(self, hidden: Tensor) -> Tensor:
        return torch.roll(hidden * self.scales, self.shift, dims=-1)


class ToyBackend:
    def __init__(self, extra_width: int, shift: int) -> None:
        self.encoding = torch.roll(torch.eye(WIDTH + extra_width), shift, dims=1)[:WIDTH]
        width = self.encoding.shape[1]
        self.blocks = [
            ShiftBlock(width, 1, 1.5),
            ShiftBlock(width, 3, 2.0),
            CandidateReadout(torch.roll(self.encoding, 4, dims=1)),
        ]
        self.forward_calls = 0

    def encode(self, canonical: Tensor) -> Tensor:
        return canonical @ self.encoding

    def encode_at(self, canonical: Tensor, layer: int) -> Tensor:
        state = self.encode(canonical)
        for block in self.blocks[:layer + 1]:
            state = block(state)
        return state

    def render(self, content: str) -> str:
        return f"user: {content}\nassistant:"

    def metadata(self) -> dict:
        return {"width": self.encoding.shape[1]}

    def prepare(self, contents: Sequence[str]) -> PreparedBatch:
        canonical = torch.zeros(len(contents), 5, WIDTH)
        for i, content in enumerate(contents):
            if content.startswith("A. "):
                for j, line in enumerate(content.splitlines()[:4]):
                    canonical[i, j, NAMES.index(line[3:])] = 1
                canonical[i, -1, :len(NAMES)] = torch.arange(len(NAMES)) / len(NAMES)
            elif content in anchors.LEAK_TEXTS:
                index = anchors.LEAK_TEXTS.index(content)
                canonical[i, -1, index % len(NAMES)] = 1
                canonical[i, -1, len(NAMES) + index // len(NAMES)] = 0.3
            else:
                # The ordinary corpus contains no identity coordinates.
                index = ANCHOR_TEXTS.index(content)
                canonical[i, -1, -2:] = torch.tensor([1.0, index / len(ANCHOR_TEXTS)])
        initial = self.encode(canonical)

        def hidden_states() -> list[Tensor]:
            self.forward_calls += 1
            states = [initial]
            for block in self.blocks:
                states.append(block(states[-1]))
            return states

        def run() -> ForwardResult:
            logits = hidden_states()[-1][:, -1, :4]
            return ForwardResult(logits, torch.ones(len(contents)))

        return PreparedBatch(run, hidden_states)


@pytest.mark.parametrize("spans_identity", [True, False])
def test_relative_transfer_with_and_without_identity_coverage(spans_identity: bool) -> None:
    sender = ToyBackend(0, 0)
    receiver = ToyBackend(5, 7)
    rng = stage_rng(10, "b")
    episodes = generate_episodes(1600, rng)
    derangement = derange_targets(episodes, rng).tolist()
    permutation = rng.permutation(len(NAMES)).tolist()
    sources = torch.eye(WIDTH)[[NAMES.index(row.target) for row in episodes]]
    canonical_anchors = torch.eye(WIDTH)[:len(NAMES)].clone()
    if not spans_identity:
        canonical_anchors.zero_()
        canonical_anchors[:, -2] = 1
        canonical_anchors[:, -1] = torch.arange(len(NAMES))
    sender_anchors = CenteredAnchors.from_states(sender.encode_at(canonical_anchors, 0))
    receiver_anchors = CenteredAnchors.from_states(receiver.encode_at(canonical_anchors, 0))
    weights = anchor_weights(sender_anchors.similarities(sender.encode_at(sources, 0)), 0.05)
    vectors = reconstructed_vectors(weights, receiver_anchors, derangement, permutation, rng)

    prepared = receiver.prepare([episode.question for episode in episodes])
    expected = torch.tensor([episode.correct_label for episode in episodes])
    accuracies = {}
    for condition, vector in vectors.items():
        logits = graft_forward(
            receiver.blocks, prepared.run, 0, vector.float(), "replace",
        ).label_logits
        accuracies[condition] = float((logits.argmax(dim=-1) == expected).float().mean())
    if spans_identity:
        assert accuracies["intact"] == 1
        assert accuracies["deranged"] < 0.30
        # A single random permutation of 16 identities can have several fixed
        # points. Average over independent shuffles to test the chance null.
        shuffled_accuracies = [accuracies["receiver_anchors_permuted"]]
        for _ in range(31):
            shuffled = receiver_anchors.reconstruct(
                weights, rng.permutation(len(NAMES)).tolist(),
            )
            logits = graft_forward(
                receiver.blocks, prepared.run, 0, shuffled.float(), "replace",
            ).label_logits
            shuffled_accuracies.append(float((logits.argmax(dim=-1) == expected).float().mean()))
        assert sum(shuffled_accuracies) / len(shuffled_accuracies) == pytest.approx(0.25, abs=0.04)
    else:
        assert accuracies["intact"] == pytest.approx(0.25, abs=0.04)


@pytest.mark.parametrize("identity_signal", [True, False])
def test_leave_one_template_out_retrieval(identity_signal: bool) -> None:
    states = torch.eye(len(TEMPLATES)).repeat_interleave(len(NAMES), dim=0) * 0.1
    identity = torch.eye(len(NAMES)).repeat(len(TEMPLATES), 1)
    if identity_signal:
        states = torch.cat((states, identity), dim=1)
    result = anchors.template_identity_retrieval(states, "sender", 4)
    expected = 1.0 if identity_signal else 1 / len(NAMES)
    assert result["accuracy"] == expected
    assert result["chance"] == 1 / len(NAMES)
    assert result["total"] == len(anchors.LEAK_TEXTS)


def test_centroid_probe_on_held_out_templates() -> None:
    train, test = probe_split(stage_rng(0, "c"))
    identity_weights = torch.eye(len(NAMES)).repeat(len(TEMPLATES), 1)
    lookup_weights = torch.eye(len(anchors.LEAK_TEXTS))
    assert anchors.centroid_probe(identity_weights, train, test) == {"correct": 32, "total": 32}
    # Top-1 sentence lookup codes are disjoint across templates, even when
    # exact reconstruction succeeds. The held-out probe must see chance.
    assert anchors.centroid_probe(lookup_weights, train, test) == {"correct": 2, "total": 32}


def test_permuted_and_random_controls_preserve_weights_and_norm() -> None:
    states = torch.arange(24, dtype=torch.float64).reshape(6, 4)
    basis = CenteredAnchors.from_states(states)
    weights = anchor_weights(torch.arange(18).reshape(3, 6), 0.1, 4)
    permutation = [3, 1, 4, 0, 5, 2]
    original = weights.clone()
    rng = stage_rng(10, "b")
    vectors = reconstructed_vectors(weights, basis, [1, 2, 0], permutation, rng)
    torch.testing.assert_close(basis.mean, states[permutation].mean(dim=0))
    inverse = torch.argsort(torch.tensor(permutation))
    permuted_weights = weights[:, inverse]
    torch.testing.assert_close(weights.sort(dim=1).values, permuted_weights.sort(dim=1).values)
    torch.testing.assert_close(
        vectors["receiver_anchors_permuted"], basis.reconstruct(permuted_weights),
    )
    torch.testing.assert_close(weights, original)
    torch.testing.assert_close(
        (vectors["random"] - basis.mean).norm(dim=-1),
        (vectors["intact"] - basis.mean).norm(dim=-1),
    )


def test_same_model_gate_rejects_corrupted_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = anchors.reconstructed_vectors

    def corrupt(*args, **kwargs) -> dict[str, Tensor]:
        vectors = original(*args, **kwargs)
        vectors["intact"] = vectors["intact"] + 1
        return vectors

    monkeypatch.setattr(anchors, "reconstructed_vectors", corrupt)
    config = anchors.Config(
        "r", "s", "r-rev", "s-rev", str(tmp_path / "gate.json"),
        n_episodes=16, batch_size=5, sender_layers=(0, 1), receiver_layers=(0, 1),
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="Same-model reconstruction failed"):
        anchors.measure_seed(config, ToyBackend(5, 7), ToyBackend(0, 0), 0)


def test_selection_ignores_confirmation_seeds() -> None:
    def cell(layer: int, correct: list[int]) -> dict:
        return {
            "configuration": {
                "variant": "pool", "sender_layer": layer, "receiver_layer": 4,
                "mode": "replace", "weighting": "top4",
            },
            "per_seed": [
                {"seed": seed, "conditions": {
                    "intact": {"correct": n, "total": 100},
                    "deranged": {"correct": 25, "total": 100},
                    "receiver_anchors_permuted": {"correct": 35, "total": 100},
                    "random": {"correct": 45, "total": 100},
                }}
                for seed, n in enumerate(correct)
            ],
        }

    selected_early = cell(8, [60, 60, 40, 30, 40])
    selected_late = cell(16, [40, 40, 40, 100, 40])
    report = anchors.selection_tables([selected_late, selected_early])
    assert report["selected_configurations"]["pool"] == selected_early["configuration"]
    assert {row["seed"] for row in report["confirmation_table"]} == {2, 3, 4}
    assert all(row["configuration"] == selected_early["configuration"]
               for row in report["confirmation_table"])
    assert all([row["seed"] for row in entry["per_seed"]] == [0, 1]
               for entry in report["selection_table"])
    winner = next(entry for entry in report["selection_table"]
                  if entry["configuration"] == selected_early["configuration"])
    assert winner["intact_minus_deranged"] == pytest.approx(0.35)
    assert winner["intact_minus_max_controls"] == pytest.approx(0.15)
    assert report["confirmation_table"][1]["intact_minus_max_controls"] == pytest.approx(-0.15)


def test_full_toy_run_and_partial_files(tmp_path: Path) -> None:
    receiver = ToyBackend(5, 7)
    sender = ToyBackend(0, 0)
    path = tmp_path / "anchors.json"
    config = anchors.Config(
        "receiver", "sender", "r-rev", "s-rev", str(path),
        n_episodes=16, batch_size=5, sender_layers=(0, 1), receiver_layers=(0, 1), device="cpu",
    )
    result = anchors.run_anchors(config, receiver, sender)
    # Three receiver check batches (7 passes each), one sender consistency
    # pass, two models x (4 source + 52 pool + 26 leak batches), and
    # four question batches x (2 baseline/reference + 432 graft passes).
    assert receiver.forward_calls + sender.forward_calls == len(config.seeds) * (
        21 + 1 + 164 + 4 * (2 + 432)
    )
    anchors.write_final(config.out, result)
    saved = json.loads(path.read_text())
    assert saved["complete"]
    assert saved["models"]["receiver"]["revision"] == "r-rev"
    assert saved["models"]["sender"]["revision"] == "s-rev"
    assert saved["leak_semantics"] == "anchors identical to evaluation sources; lookup upper bound"
    assert len(saved["cells"]) == 108
    for metadata in saved["per_seed"]:
        seed = metadata["seed"]
        rng = stage_rng(seed, "b")
        episodes = generate_episodes(config.n_episodes, rng)
        assert metadata["episode_derangement"] == derange_targets(episodes, rng).tolist()
        expected_indices = rng.choice(len(ANCHOR_TEXTS), 256, replace=False).tolist()
        assert metadata["pool_indices"] == expected_indices
        assert len(set(metadata["pool_indices"])) == 256
        assert sorted(metadata["anchor_permutations"]["pool"]) == list(range(256))
        assert sorted(metadata["anchor_permutations"]["leak"]) == list(range(128))
        assert metadata["receiver_checks"]["zero_graft"]["passed"]
        assert metadata["sender_capture_consistency"]["rows"] == config.batch_size
        assert metadata["sender_capture_consistency"]["max_abs_errors"] == {"0": 0.0, "1": 0.0}
        assert len(metadata["leave_one_template_out_retrieval"]) == 4
        assert all(row["correct"] == 128 for row in metadata["leave_one_template_out_retrieval"])
        assert len(metadata["same_model_reconstruction_checks"]) == 2
        assert all(row["max_relative_error"] < anchors.RECONSTRUCTION_RTOL
                   for row in metadata["same_model_reconstruction_checks"])
        split = metadata["weight_probe_split"]
        assert len(split["train_templates"]) == 6 and len(split["test_templates"]) == 2
        assert set(split["train_templates"]).isdisjoint(split["test_templates"])
        assert len(metadata["weight_diagnostics"]) == 52
        for diagnostic in metadata["weight_diagnostics"]:
            assert diagnostic["mean_effective_anchors"] >= 1 - 1e-12
            assert diagnostic["identity_centroid_probe"]["total"] == 32
            assert diagnostic["mean_cosine_std_across_episodes"] >= 0
            assert diagnostic["mean_deviation_to_median_anchor_norm"] >= 0
            assert 0 <= diagnostic["identity_centroid_probe"]["correct"] <= 32
            if diagnostic["variant"] == "same_model":
                assert diagnostic["identity_centroid_probe"]["correct"] == 2
        partial = json.loads(Path(f"{path}.seed-{seed}.partial").read_text())
        assert not partial["complete"]
        assert [row["seed"] for row in partial["per_seed"]] == list(range(seed + 1))
    for cell in saved["cells"]:
        key = cell["configuration"]
        assert [row["seed"] for row in cell["per_seed"]] == list(config.seeds)
        for row in cell["per_seed"]:
            if key["variant"] != "self_graft":
                assert set(row["conditions"]) == set(anchors.CONDITIONS)
            for counts in row["conditions"].values():
                assert counts["total"] == sum(counts["predicted_labels"]) == config.n_episodes
                low, high = counts["wilson_95"]
                assert 0 <= low <= high <= 1
                assert counts["source_target_chosen"] <= counts["source_target_present"]
            conditions = row["conditions"]
            assert conditions["no_message"]["mean_injected_norm"] is None
            assert conditions["no_message"]["mean_injected_deviation_norm"] is None
            for name, counts in conditions.items():
                if name != "no_message":
                    assert counts["mean_injected_norm"] >= 0
                    assert counts["mean_injected_deviation_norm"] >= 0
            if key["variant"] != "self_graft":
                assert conditions["constant"]["mean_injected_deviation_norm"] == 0
                assert conditions["random"]["mean_injected_deviation_norm"] == pytest.approx(
                    conditions["intact"]["mean_injected_deviation_norm"], abs=1e-12,
                )
            if key["variant"] in ("leak", "same_model", "self_graft") and key["mode"] == "replace":
                assert row["conditions"]["intact"]["correct"] == config.n_episodes
                deranged = row["conditions"]["deranged"]
                rng = stage_rng(row["seed"], "b")
                episodes = generate_episodes(config.n_episodes, rng)
                permutation = derange_targets(episodes, rng)
                present = sum(
                    episodes[source].target in episode.candidates
                    for episode, source in zip(episodes, permutation, strict=True)
                )
                assert deranged["source_target_present"] == present
                assert deranged["source_target_chosen"] == present
    assert len(saved["confirmation_table"]) == 6
    assert len(saved["matched_leak_confirmation"]) == 3
    pool_winner = saved["selected_configurations"]["pool"]
    assert all(row["configuration"] == {**pool_winner, "variant": "leak"}
               for row in saved["matched_leak_confirmation"])


def test_existing_partial_refuses_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "existing.json"
    partial = Path(f"{path}.seed-0.partial")
    partial.write_text("existing measurement")
    monkeypatch.setattr(anchors, "HFBackend", lambda *_args: pytest.fail("model loaded"))
    with pytest.raises(FileExistsError, match="Partial result already exists"):
        anchors.main([
            "--receiver", "r", "--sender", "s", "--receiver-rev", "a", "--sender-rev", "b",
            "--out", str(path),
        ])
    assert partial.read_text() == "existing measurement"


def test_final_creation_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "raced.json"
    monkeypatch.setattr(anchors, "HFBackend", lambda *_args: ToyBackend(0, 0))

    def race(config: anchors.Config, receiver: stage0.Backend, sender: stage0.Backend) -> dict:
        path.write_text("existing measurement")
        return {"complete": True}

    monkeypatch.setattr(anchors, "run_anchors", race)
    with pytest.raises(FileExistsError):
        anchors.main([
            "--receiver", "r", "--sender", "s", "--receiver-rev", "a", "--sender-rev", "b",
            "--out", str(path),
        ])
    assert path.read_text() == "existing measurement"
