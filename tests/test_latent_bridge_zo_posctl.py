"""L1 tests for the final-token graft positive control without model downloads."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import posctl, stage0
from experiments.latent_bridge_zo.episodes import (
    LABELS,
    NAMES,
    Episode,
)
from experiments.latent_bridge_zo.graft import IDENTITY_ATOL, ForwardResult, PreparedBatch

REVISION = "a" * 40


class ShiftBlock(nn.Module):
    def __init__(self, shift: int) -> None:
        super().__init__()
        self.offset = torch.tensor([float(shift), 0, 0, 0])

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.offset


class ToyReceiver:
    """The final block is followed by a row-local label readout."""

    def __init__(self, *, ignore_graft: bool = False, perturb_deranged: bool = False) -> None:
        self.blocks = [ShiftBlock(k + 1) for k in range(3)]
        self.ignore_graft = ignore_graft
        self.perturb_deranged = perturb_deranged
        self.forward_calls = 0
        self.text_answers: dict[str, int] = {}

    def render(self, content: str) -> str:
        return content

    def metadata(self) -> dict:
        return {
            "label_token_ids": dict(zip(LABELS, range(4), strict=True)),
            "tokenizer_fingerprint": "toy",
        }

    def prepare(self, contents: Sequence[str]) -> PreparedBatch:
        inputs = torch.ones(len(contents), 2, 4)
        for i, content in enumerate(contents):
            lines = content.splitlines()
            options = [line[3:] for line in lines if line[:3] in ("A. ", "B. ", "C. ", "D. ")]
            if not options:
                # Stage 0 uses source-only prompts as well as text and question.
                target = next(j for j, name in enumerate(NAMES) if name in content)
                inputs[i, -1, target % len(LABELS)] += 32
                continue
            inputs[i, -1] = torch.tensor([1 + NAMES.index(name) for name in options])
            if not content.startswith("A. "):
                answer = self.text_answers.get(content)
                if answer is None:
                    answer = next(j for j, name in enumerate(options) if name in lines[0])
                inputs[i, -1, answer] += 32

        def hidden_states() -> list[Tensor]:
            self.forward_calls += 1
            states = [inputs]
            for block in self.blocks:
                states.append(block(states[-1]))
            return states

        def run() -> ForwardResult:
            states = hidden_states()
            logits = (inputs if self.ignore_graft else states[-1])[:, -1]
            if self.perturb_deranged:
                # An intact text graft boosts only one coordinate above the
                # question baseline. Detect a foreign row by additional changes.
                baseline = inputs[:, -1] + sum(block.offset for block in self.blocks)
                foreign = (logits - baseline).count_nonzero(dim=-1) > 1
                logits = logits + foreign[:, None] * (10 * IDENTITY_ATOL)
            mass = torch.sigmoid(logits.mean(dim=-1) / 10)
            return ForwardResult(logits, mass)

        return PreparedBatch(run, hidden_states)


def config(tmp_path: Path, **options) -> posctl.Config:
    return posctl.Config("toy", REVISION, str(tmp_path / "posctl.json"), **options)


def cell(measurement: dict, condition: str, layer: int = 2, mode: str = "replace") -> dict:
    return next(
        c
        for c in measurement["cells"]
        if (c["source_layer"], c["target_layer"], c["mode"], c["condition"])
        == (layer, layer, mode, condition)
    )


def test_known_good_grid_and_seed_pooling(tmp_path: Path) -> None:
    receiver = ToyReceiver()
    cfg = config(tmp_path, seeds=(0, 1), n_episodes=16, batch_size=7, layer_stride=9)
    result = posctl.run_posctl(cfg, receiver)
    assert result["complete"]
    assert result["layer_grid"] == [0, 2]
    assert receiver.forward_calls == result["planned_forward_passes"]
    assert result["planned_forward_passes"] == 2 * (3 * (2 + 8) + 7)
    for seed in result["per_seed"]:
        assert seed["checks"]["known_good"]["passed"]
        assert seed["checks"]["known_good"]["prediction_matches"] == 16
        assert seed["checks"]["known_good"]["max_abs_logit_error"] <= IDENTITY_ATOL
        assert seed["checks"]["known_bad"]["passed"]
        assert seed["checks"]["known_bad"]["max_abs_logit_error"] <= IDENTITY_ATOL
        assert seed["checks"]["graft_checks"]["passed"]
        assert seed["checks"]["graft_checks"]["rows"] == 7
        text = seed["baselines"]["text"]
        assert text["correct"] == 16
        assert len(text["rows"]) == 16
        assert all(
            row["predicted_label"] == row["correct_label"] and row["correct"]
            for row in text["rows"]
        )
        assert len(seed["baselines"]["no_graft"]["rows"]) == 16
        intact = cell(seed, "intact")
        assert intact["correct"] == intact["total"] == intact["source_answer_chosen"] == 16
        assert intact["source_answer_differs"] == 0
        assert intact["predicted_labels"] == text["predicted_labels"]
        assert intact["mean_label_mass"] == pytest.approx(text["mean_label_mass"])
        assert len(seed["cells"]) == 8
    for pooled in result["pooled"]["cells"]:
        assert pooled["total"] == 32
        assert "wilson_95" not in pooled
        assert sum(pooled["predicted_labels"]) == pooled["total"]
        rows = [
            cell(seed, pooled["condition"], pooled["source_layer"], pooled["mode"])
            for seed in result["per_seed"]
        ]
        for key in ("correct", *posctl.SOURCE_COUNTS):
            assert pooled[key] == sum(row[key] for row in rows)
        for key in posctl.TABLE_COUNTS:
            for row in rows:
                assert [sum(counts) for counts in row[key]] == row["predicted_labels"]
            assert pooled[key] == [
                [sum(row[key][i][j] for row in rows) for j in range(4)] for i in range(4)
            ]
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert not partial["complete"] and len(partial["per_seed"]) == 2
    assert partial["pooled"] == result["pooled"]


def test_ignored_graft_fails_known_good_and_persists_checks(tmp_path: Path) -> None:
    cfg = config(tmp_path, seeds=(0,), n_episodes=16, batch_size=7)
    with pytest.raises(RuntimeError, match="Known-good"):
        posctl.run_posctl(cfg, ToyReceiver(ignore_graft=True))
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert not partial["complete"] and partial["per_seed"] == []
    checks = partial["failed_seed"]["checks"]
    assert not checks["known_good"]["passed"]
    assert checks["known_good"]["max_abs_logit_error"] > IDENTITY_ATOL
    assert not Path(cfg.out).exists()


def test_known_bad_rejects_logit_error_with_matching_predictions(tmp_path: Path) -> None:
    cfg = config(tmp_path, seeds=(0,), n_episodes=16, batch_size=7)
    with pytest.raises(RuntimeError, match="Known-bad"):
        posctl.run_posctl(cfg, ToyReceiver(perturb_deranged=True))
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    checks = partial["failed_seed"]["checks"]
    assert checks["known_good"]["passed"]
    bad = checks["known_bad"]
    assert bad["prediction_matches"] == cfg.n_episodes
    assert bad["source_answer_differs"] > 0
    assert bad["max_abs_logit_error"] > bad["atol"] == IDENTITY_ATOL
    assert not bad["passed"]


def test_deranged_source_letter_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        Episode("Alice", ("Alice", "Bob", "Carol", "David"), 0),
        Episode("Emma", ("Frank", "Emma", "Grace", "Henry"), 0),
        Episode("Irene", ("Jack", "Irene", "Kate", "Liam"), 0),
        Episode("Paul", ("Maria", "Noah", "Olivia", "Paul"), 0),
    ]
    permutation = [1, 2, 3, 0]
    monkeypatch.setattr(posctl, "seed_episodes", lambda seed, n: (rows, permutation))
    receiver = ToyReceiver()
    # Deliberately wrong text answer on row 1. Follow its letter C, rather than
    # its correct B or its identity (Emma is absent from row 0's candidates).
    receiver.text_answers[rows[1].text] = 2
    result = posctl.run_posctl(config(tmp_path, seeds=(0,), n_episodes=4, batch_size=3), receiver)
    measurement = result["per_seed"][0]
    deranged = cell(measurement, "deranged")
    assert measurement["permutation"] == permutation
    assert deranged["correct"] == 1
    assert deranged["total"] == deranged["source_answer_chosen"] == 4
    assert deranged["predicted_labels"] == [1, 1, 1, 1]
    assert deranged["source_answer_differs"] == deranged["source_answer_chosen_when_differs"] == 3
    assert measurement["checks"]["known_bad"]["source_answer_differs"] == 3
    intact = cell(measurement, "intact")
    assert intact["correct"] == 3
    assert intact["pred_vs_correct"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    assert deranged["pred_vs_correct"] == [[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
    identity = torch.eye(4, dtype=int).tolist()
    assert intact["pred_vs_source"] == deranged["pred_vs_source"] == identity


def test_prediction_tables_with_biased_predictions_and_mismatches() -> None:
    rows = [
        Episode("Alice", NAMES[:4], 0),
        Episode("Frank", NAMES[4:8], 0),
        Episode("Jack", NAMES[8:12], 0),
        Episode("Paul", NAMES[12:16], 0),
    ]
    logits = torch.eye(4)[[2, 2, 0, 1]]
    count = posctl.AnswerCounts()
    count.add_graft(ForwardResult(logits, torch.ones(4)), rows, [0, 2, 2, 0], "deranged")
    summary = count.summary(4)
    assert summary["pred_vs_correct"] == [[0, 1, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0]]
    assert summary["pred_vs_source"] == [[0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]]


def test_grafts_use_requested_block_output(tmp_path: Path) -> None:
    rows = [Episode("Alice", NAMES[:4], 0), Episode("Frank", NAMES[4:8], 0)]
    measurement = posctl.measure_seed(
        ToyReceiver(), config(tmp_path, n_episodes=2), rows, [1, 0], [0, 1, 2], {}
    )
    question = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]])
    text = question + torch.tensor([[32., 0, 0, 0], [0, 32., 0, 0]])
    # Independent reference: the first two blocks have cumulative shifts
    # of 1 and 3 along the first coordinate, and the final shift totals 6.
    for k, shift in enumerate((1., 3.)):
        offset = torch.tensor([shift, 0, 0, 0])
        tail = torch.tensor([6 - shift, 0, 0, 0])
        source = text + offset
        target = question + offset
        unit = source / source.norm(dim=-1, keepdim=True)
        added = target + target.norm(dim=-1, keepdim=True) * unit
        for mode, logits in (("replace", source + tail), ("add_norm", added + tail)):
            expected_mass = torch.sigmoid(logits.mean(dim=-1) / 10).mean().item()
            measured_mass = cell(measurement, "intact", k, mode)["mean_label_mass"]
            assert measured_mass == pytest.approx(expected_mass)


def test_vacuous_known_bad_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [Episode("Alice", NAMES[:4], 0), Episode("Emma", NAMES[4:8], 0)]
    monkeypatch.setattr(posctl, "seed_episodes", lambda seed, n: (rows, [1, 0]))
    cfg = config(tmp_path, seeds=(0,), n_episodes=2)
    with pytest.raises(RuntimeError, match="Known-bad"):
        posctl.run_posctl(cfg, ToyReceiver())
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    checks = partial["failed_seed"]["checks"]
    assert checks["known_good"]["passed"]
    assert checks["known_bad"]["prediction_matches"] == 2
    assert checks["known_bad"]["source_answer_differs"] == 0
    assert not checks["known_bad"]["passed"]


def test_cli_exclusive_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "result.json"
    monkeypatch.setattr(posctl, "PosctlBackend", lambda *args: ToyReceiver())
    argv = [
        "--receiver",
        "toy",
        "--receiver-rev",
        REVISION,
        "--out",
        str(out),
        "--smoke",
        "--device",
        "cpu",
    ]
    posctl.main(argv)
    result = json.loads(out.read_text())
    assert result["complete"] and result["receiver_revision"] == REVISION
    assert result["receiver"]["tokenizer_fingerprint"] == "toy"
    assert result["config"]["n_episodes"] == 16
    assert result["config"]["layer_stride"] == 9
    assert result["config"]["seeds"] == [0, 1]
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        posctl.main(argv)
    with pytest.raises(FileExistsError):
        posctl.write_final(str(out), result)
    assert out.read_bytes() == original


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        posctl.main(["--help"])
    assert exc.value.code == 0
    assert "--receiver" in capsys.readouterr().out


def test_tokenizer_file_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(posctl.HFBackend, "__init__", lambda *args: None)
    monkeypatch.setattr(posctl.HFBackend, "metadata", lambda self: {"model_type": "toy"})
    payload = b'{"tokenizer":"toy"}\r\n' * 65536
    (tmp_path / "tokenizer.json").write_bytes(payload)
    metadata = posctl.PosctlBackend(str(tmp_path), REVISION, "cpu").metadata()
    assert metadata == {
        "model_type": "toy",
        "tokenizer_fingerprint": hashlib.sha256(payload).hexdigest(),
        "tokenizer_file_size_bytes": len(payload),
        "tokenizer_fingerprint_method": "sha256(tokenizer.json)",
    }


def test_missing_tokenizer_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"Receiver tokenizer.json not found"):
        posctl.PosctlBackend(str(tmp_path), REVISION, "cpu")


@pytest.mark.parametrize("seed", [0, 1, 4])
def test_stage_b_episode_alignment(
    seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(tmp_path, seeds=(seed,), n_episodes=300, layer_stride=9, device="cpu")
    stage_cfg = stage0.Config(
        cfg.receiver, "unused", cfg.receiver_rev, REVISION, str(tmp_path / "stage0.json"),
        n_episodes=cfg.n_episodes, seeds=cfg.seeds, layer_stride=cfg.layer_stride,
        batch_size=cfg.batch_size, device=cfg.device, stages=("b",),
    )
    observed = []
    original_graft = stage0.self_graft
    original_measure = posctl.measure_seed

    def observe_graft(receiver, episodes, permutation, config, seed, results):
        observed.append((seed, list(episodes), list(permutation)))
        original_graft(receiver, episodes, permutation, config, seed, results)

    def observe_measure(receiver, config, episodes, permutation, layers, checks):
        assert observed == [(seed, episodes, permutation)]
        return original_measure(receiver, config, episodes, permutation, layers, checks)

    monkeypatch.setattr(stage0, "self_graft", observe_graft)
    monkeypatch.setattr(posctl, "measure_seed", observe_measure)
    assert stage0.run_stage0(stage_cfg, ToyReceiver(), None)["complete"]
    result = posctl.run_posctl(cfg, ToyReceiver())
    assert result["complete"]
    assert result["per_seed"][0]["permutation"] == observed[0][2]


def test_default_forward_count(tmp_path: Path) -> None:
    assert posctl.planned_forwards(config(tmp_path), 28) == 2885
