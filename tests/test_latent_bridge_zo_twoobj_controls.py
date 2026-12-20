"""CPU-only checks of the receiver's position, binding and necessity controls."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import pytest
import torch

from experiments.latent_bridge_zo import twoobj
from experiments.latent_bridge_zo import twoobj_controls as ctl
from tests.test_latent_bridge_zo_twoobj import Bind, ReadColour, toy_receiver


class CausalBind(Bind):
    """The neighboring fake decoder with additional causal control positions."""

    def __init__(self, encoding="both", leak=False):
        super().__init__(encoding)
        self.leak = leak

    def forward(self, hidden_states, sites, roles):
        hidden, aux = super().forward(hidden_states, sites, roles)
        for i, (first, _, end) in enumerate(sites):
            hidden[i, end - 1] = hidden[i, end]
            hidden[i, end + 1] = hidden[i, end]
            if self.leak:
                hidden[i, first - 1] = hidden[i, first]
        return hidden, aux


def receiver_for_controls(encoding="both", leak=False, read_end=False):
    receiver = toy_receiver()
    receiver.model.layers[0] = CausalBind(encoding, leak)
    if not read_end:
        receiver.model.layers[-1] = ReadColour("ignore")
    receiver.blocks = list(receiver.model.layers)
    return receiver


def config(tmp_path, **options):
    defaults = dict(seeds=(0,), n_profiles=64, layers=(0,), batch_size=64, smoke=True, device="cpu")
    defaults.update(options)
    return ctl.Config("toy", "a" * 40, str(tmp_path / "result.json"), **defaults)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_plans_and_reversed_queries():
    cfg = ctl.Config("toy", "a" * 40, "out.json")
    assert ctl.planned_forwards(cfg) == (3444, 220416)
    smoke = ctl.parse_args(
        [
            "--receiver",
            "toy",
            "--receiver-rev",
            "a" * 40,
            "--out",
            "out.json",
            "--smoke",
        ]
    )
    assert smoke.layers == (0, 12) and smoke.n_profiles == 256
    assert ctl.planned_forwards(smoke) == (212, 13568)
    profiles = twoobj.generate_profiles(64)
    for rows in twoobj.seed_queries(profiles, 3):
        for row in rows:
            reversed_row = ctl.reverse_query(row)
            assert reversed_row.profile.id == row.profile.id
            assert reversed_row.profile.group == row.profile.group
            assert reversed_row.profile.nouns == row.profile.nouns[::-1]
            assert reversed_row.profile.colours == row.profile.colours[::-1]
            assert reversed_row.correct_label == row.correct_label
            assert reversed_row.candidates == row.candidates
            assert ctl.reverse_query(reversed_row) == row
            original, reversed_prompt = [
                q.prompt((True, True)).content for q in (row, reversed_row)
            ]
            assert original.split("\nEnd\n")[1] == reversed_prompt.split("\nEnd\n")[1]


@pytest.mark.parametrize(
    "n_profiles,first_seed,bad_block,should_block",
    [
        (256, 0, False, False),
        (256, 0, True, True),
        (64, 0, True, False),
        (256, 3, True, False),
    ],
)
def test_per_block_reproduction(
    tmp_path, monkeypatch, n_profiles, first_seed, bad_block, should_block
):
    cfg = config(tmp_path, n_profiles=n_profiles, seeds=(first_seed,), layers=(0, 12))
    profiles = twoobj.generate_profiles(n_profiles)
    _, (first, _), _ = ctl.probe_targets(profiles)
    bank = {
        (site, layer): torch.tensor([site == "delimiter", layer])
        for site in ctl.PROBE_SITES
        for layer in cfg.layers
    }

    def published_probe(states, labels, groups, split, n_classes):
        chance = 1 / n_classes
        if not states[0]:
            return {
                "test_accuracy": chance,
                "chance": chance,
                "wilson_95": [chance, chance],
                "permutation_null": {"p_value": 1.0},
            }
        name = "pair" if n_classes == 16 else "first" if torch.equal(labels, first) else "second"
        layer = int(states[1])
        accuracy = ctl.PUBLISHED_END[layer][name]
        if bad_block and layer == 12 and name == "pair":
            accuracy -= 5 / 256
        return {"test_accuracy": accuracy, "permutation_null": {"p_value": 1 / 201}}

    monkeypatch.setattr(twoobj, "ridge_probe", published_probe)
    output = {}
    if should_block:
        with pytest.raises(RuntimeError, match="Known-good End probe failed: delimiter/12/pair"):
            ctl.position_probes(bank, profiles, cfg, "cpu", output)
    else:
        ctl.position_probes(bank, profiles, cfg, "cpu", output)
    checks = output["checks"]
    assert checks["delimiter/0/pair"]["passed"]
    check = checks["delimiter/12/pair"]
    assert check["blocking"] == (n_profiles == 256 and first_seed == 0)
    assert check["passed"] == (not bad_block)
    assert check["source"] == ctl.PUBLISHED_END_SOURCE
    assert bool(check["non_blocking_reasons"]) == (not check["blocking"])


def test_reproduction_tolerance_and_split(tmp_path):
    cfg = config(tmp_path, n_profiles=256)
    probe = {"test_accuracy": 252 / 256, "permutation_null": {"p_value": 1 / 201}}
    assert ctl.reproduction_check(cfg, ctl.REFERENCE_SPLIT, 0, "pair", probe)["passed"]
    check = ctl.reproduction_check(cfg, ctl.REFERENCE_SPLIT[::-1], 0, "pair", probe)
    assert not check["blocking"] and check["non_blocking_reasons"]


def test_all_controls_with_fake_decoder(tmp_path):
    receiver = receiver_for_controls()
    cfg = config(tmp_path, seeds=(0, 3), layers=(0, 1), batch_size=48)
    output = ctl.run_controls(cfg, receiver)
    assert output["complete"]
    assert output["planned_forward_passes"] == output["actual_forward_passes"] == 210
    assert output["planned_row_forwards"] == output["actual_row_forwards"] == 6720
    assert receiver.model.forward_calls == 210 and receiver.model.row_calls == 6720
    assert output["code_sha256"] == twoobj.code_sha256()
    assert output["attention_mask_control"]["status"] == "skipped"
    positions = output["position_probes"]
    assert all(
        check["passed"] and check["by_construction"]
        for key, check in positions["checks"].items()
        if key.startswith("before_colour/")
    )
    assert not output["binding"]["noun_pairs_seen_in_training"]
    for layer in cfg.layers:
        for site in ctl.PROBE_SITES:
            for name in twoobj.SLOTS:
                probe = positions["positions"][site][layer][name]
                assert probe["test_accuracy"] == (0.25 if site == "before_colour" else 1.0)
                assert probe["permutation_null"]["n_permutations"] == twoobj.PROBE_PERMUTATIONS
        assert positions["positions"]["delimiter"][layer]["pair"]["test_accuracy"] == 1
        for name in ("original_to_reversed", "reversed_to_original"):
            direction = output["binding"][layer][name]
            order = direction["mentioned_first"]
            assert order["test_accuracy"] == 1
            assert order["permutation_null"]["p_value"] == 1 / 201
            for noun in ("noun_first_original", "noun_second_original"):
                assert direction[noun]["test_accuracy"] == 0.25
                assert direction[noun]["permutation_null"]["p_value"] > 0.05
        reversed_probe = output["binding"][layer]["reversed_to_reversed"]
        assert all(probe["test_accuracy"] == 1 for probe in reversed_probe.values())
    for order in ("original", "reversed"):
        audit = output["tokenization_audit"][order]
        assert len(audit["examples"]) == 4
        assert set(audit["site_tokens"]["before_end"].values()) == {"."}
        assert set(audit["site_tokens"]["question_first"].values()) <= {"What", "Which"}
        for row in audit["examples"].values():
            sites = row["sites"]
            assert sites["before_colour"]["position"] < sites["first"]["position"]
            assert sites["before_end"]["position"] + 1 == sites["delimiter"]["position"]
            assert sites["question_first"]["position"] > sites["delimiter"]["position"]
    sensitivity = output["sensitivity"]
    assert sensitivity["layer"] == 1 and len(sensitivity["draws"]) == 5
    assert len({draw["label_seed"] for draw in sensitivity["draws"]}) == 5
    assert len({draw["direction_seed"] for draw in sensitivity["draws"]}) == 5
    for draw in sensitivity["draws"]:
        assert draw["baseline"]["chance"] == 0.5
        assert not draw["checks"]["amplitude_zero"]["blocking"]
        assert [a["amplitude"] for a in draw["amplitudes"]] == list(ctl.AMPLITUDES)
        for amplitude in draw["amplitudes"]:
            assert amplitude["per_row_rms"] == pytest.approx(
                amplitude["amplitude"] * sensitivity["mean_dimension_std"]
            )
            assert amplitude["permutation_null"]["n_permutations"] == 200
        detected = [
            a["amplitude"]
            for a in draw["amplitudes"]
            if a["permutation_null"]["p_value"] <= ctl.ALPHA
        ]
        assert draw["smallest_detected_amplitude"] == (
            min(detected) if detected and draw["baseline_at_chance"] else None
        )
    limits = [
        draw["smallest_detected_amplitude"]
        for draw in sensitivity["draws"]
        if draw["smallest_detected_amplitude"] is not None
    ]
    assert sensitivity["median_smallest_detected_amplitude"] == (median(limits) if limits else None)
    for seed in output["per_seed"]:
        baseline = seed["baseline"]
        assert baseline["accuracy"] == 1
        assert seed["checks"]["colour_necessity"]["passed"]
        assert seed["checks"]["colour_necessity"]["blocking"]
        assert seed["checks"]["colour_necessity"]["minimum_accuracy_drop"] == 0.25
        assert seed["wall_seconds"] > 0
        assert seed["forwards_per_second"] == pytest.approx(
            seed["batched_forwards"] / seed["wall_seconds"]
        )
        assert len(seed["cells"]) == 2 * len(ctl.GRAFT_SITES) * len(ctl.CONDITIONS)
        for cell in seed["cells"]:
            assert cell["total"] == 128 and sum(cell["predicted_labels"]) == 128
            paired = cell["paired_vs_full_text"]
            assert paired["n_clusters"] == len(paired["per_group"]) == 4
            assert paired["metrics"]["accuracy"]["mean"] == pytest.approx(
                cell["accuracy"] - baseline["accuracy"]
            )
            assert paired["metrics"]["logp_correct"]["mean"] == pytest.approx(
                cell["mean_logp_correct"] - baseline["mean_logp_correct"]
            )
            for i, label in enumerate(twoobj.LABELS):
                assert paired["metrics"][label]["mean"] == pytest.approx(
                    (cell["predicted_labels"][i] - baseline["predicted_labels"][i]) / 128
                )
            if cell["slot"] == "both_colours":
                assert cell["accuracy"] == (0 if cell["condition"] == "deranged" else 0.25)
            if cell["slot"] in ("first_colour", "second_colour"):
                expected = 0 if cell["condition"] == "deranged" else 0.25
                affected = ("first_colour", "second_colour").index(cell["slot"])
                assert cell["per_query"][affected]["accuracy"] == expected
                assert cell["per_query"][1 - affected]["accuracy"] == 1
            if cell["slot"] == "delimiter":
                assert cell["accuracy"] == 1
                if cell["condition"] == "zero":
                    assert cell["mean_logp_correct"] < baseline["mean_logp_correct"]
                else:
                    assert cell["mean_logp_correct"] == baseline["mean_logp_correct"]
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert not partial["complete"] and len(partial["per_seed"]) == 2
    twoobj.write_final(cfg.out, output)
    with pytest.raises(FileExistsError):
        ctl.run_controls(cfg, receiver)


def test_sensitivity_label_is_balanced_conditional_on_both_colours():
    profiles = twoobj.generate_profiles(256)
    labels = ctl.sensitivity_labels(profiles, 7)
    assert torch.equal(labels, ctl.sensitivity_labels(profiles, 7))
    assert not torch.equal(labels, ctl.sensitivity_labels(profiles, 8))
    for group in range(16):
        for obj in range(2):
            for colour in twoobj.COLOURS:
                ids = [p.id for p in profiles if p.group == group and p.colours[obj] == colour]
                assert labels[ids].sum() == 2


def test_sensitivity_injections_have_rank_one_and_requested_rms(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    profiles = twoobj.generate_profiles(cfg.n_profiles)
    _, (first, second), _ = ctl.probe_targets(profiles)
    features = torch.cat(
        [torch.nn.functional.one_hot(y, 4) for y in (first, second)], dim=1
    ).double()
    captured = []
    original = twoobj.ridge_probe

    def observe(states, *args):
        captured.append(states.clone())
        return original(states, *args)

    monkeypatch.setattr(twoobj, "ridge_probe", observe)
    output = {}
    ctl.sensitivity_probe({("delimiter", 0): features}, profiles, cfg, "cpu", output)
    assert len(captured) == ctl.SENSITIVITY_DRAWS * (1 + len(ctl.AMPLITUDES))
    unit = features.std(0, unbiased=False).mean()
    for i in range(0, len(captured), 1 + len(ctl.AMPLITUDES)):
        assert torch.equal(captured[i], features)
        planted = captured[i + 1 : i + 1 + len(ctl.AMPLITUDES)]
        for states, amplitude in zip(planted, ctl.AMPLITUDES, strict=True):
            added = states - features
            assert torch.allclose(
                added.square().mean(1).sqrt(), (amplitude * unit).expand(len(added))
            )
            assert torch.linalg.matrix_rank(added, atol=1e-12) == 1


def test_cross_order_noun_code_and_matching_probe():
    profiles = twoobj.generate_profiles(64)
    groups, (first, second), split = ctl.probe_targets(profiles)
    # Synthetic order-independent code for the two original noun identities.
    states = torch.cat([torch.nn.functional.one_hot(y, 4) for y in (first, second)], dim=1).double()
    noun = ctl.cross_order_probe(states, states, first, first, groups, split)
    order = ctl.cross_order_probe(states, states, first, second, groups, split)
    within = twoobj.ridge_probe(states, first, groups, split, 4)
    assert noun["test_accuracy"] == within["test_accuracy"] == 1
    assert noun["permutation_null"]["p_value"] == within["permutation_null"]["p_value"] == 1 / 201
    assert order["test_accuracy"] == 0.25
    assert order["permutation_null"]["p_value"] > 0.05
    assert noun["test_accuracy"] + order["test_accuracy"] == 1.25


def test_binding_noun_pair_coverage_with_reference_split(tmp_path, monkeypatch):
    cfg = config(tmp_path, n_profiles=256)
    profiles = twoobj.generate_profiles(cfg.n_profiles)
    bank = {("delimiter", 0): torch.zeros((cfg.n_profiles, 1))}
    monkeypatch.setattr(ctl, "cross_order_probe", lambda *args: {})
    monkeypatch.setattr(twoobj, "ridge_probe", lambda *args: {})
    output = {}
    ctl.binding_probes(bank, bank, profiles, cfg, "cpu", output)
    assert output["noun_pairs_seen_in_training"]


def test_pre_colour_wiring_failure_persists(tmp_path):
    cfg = config(tmp_path)
    error = "Known-bad probe failed: before_colour"
    with pytest.raises(RuntimeError, match=error):
        ctl.run_controls(cfg, receiver_for_controls(leak=True))
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert not partial["complete"] and not Path(cfg.out).exists()
    assert partial["error"].startswith(error)
    assert any(not item["passed"] for item in partial["position_probes"]["checks"].values())


def test_embedding_ablation_and_nonblocking_block0_output(tmp_path):
    output = ctl.run_controls(config(tmp_path), receiver_for_controls(read_end=True))
    checks = output["per_seed"][0]["checks"]
    assert checks["colour_necessity"]["passed"]
    check = checks["colour_necessity_block0_output"]
    assert not check["passed"] and not check["blocking"]
    assert all(item["accuracy_drop"] == 0 for item in check["per_query"])
    assert output["complete"]


def test_embedding_ablation_blocks_if_graft_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(twoobj, "graft_embedding", lambda block, carrier, *args: carrier.run())
    cfg = config(tmp_path)
    with pytest.raises(RuntimeError, match="Known-good embedding colour ablation"):
        ctl.run_controls(cfg, receiver_for_controls())
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    check = partial["failed_seed"]["checks"]["colour_necessity"]
    assert check["blocking"] and not check["passed"]
    assert all(item["accuracy_drop"] == 0 for item in check["per_query"])
    assert not partial["complete"]


def test_keyboard_interrupt_persists_partial(tmp_path, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    cfg = config(tmp_path)
    monkeypatch.setattr(ctl, "measure_seed", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ctl.run_controls(cfg, receiver_for_controls())
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert partial["error"] == partial["error_type"] == "KeyboardInterrupt"
    assert partial["failed_seed"]["wall_seconds"] >= 0
    assert not partial["complete"]


def test_sensitivity_baseline_nonblocking_on_existing_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ctl,
        "sensitivity_labels",
        lambda profiles, seed: torch.tensor(
            [twoobj.COLOURS.index(p.colours[0]) % 2 for p in profiles]
        ),
    )
    cfg = config(tmp_path)
    result = ctl.run_controls(cfg, receiver_for_controls())
    sensitivity = result["sensitivity"]
    assert result["complete"] and result["per_seed"][0]["checks"]["colour_necessity"]["passed"]
    assert sensitivity["status"] == "limit_not_interpretable"
    assert sensitivity["median_smallest_detected_amplitude"] is None
    assert sensitivity["n_baselines_at_chance"] == 0
    for draw in sensitivity["draws"]:
        assert not draw["baseline_at_chance"]
        assert draw["status"] == "limit_not_interpretable"
        assert draw["smallest_detected_amplitude"] is None
        assert draw["baseline"]["test_accuracy"] == 1
        assert draw["baseline"]["wilson_95"][0] > 0.5
        assert draw["baseline"]["permutation_null"]["p_value"] <= ctl.ALPHA


def test_sensitivity_median_excludes_nonchance_draw(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    profiles = twoobj.generate_profiles(cfg.n_profiles)
    _, (first, second), _ = ctl.probe_targets(profiles)
    features = torch.stack((first, second), dim=1).double()
    # The first draw detects at every amplitude but has a non-chance baseline.
    # Four valid draws have different detection limits, including no detection.
    first_hits = (0, 1, 3, 5, None)
    calls = iter(
        (draw, amplitude)
        for draw in range(5)
        for amplitude in range(-1, len(ctl.AMPLITUDES))
    )

    def probe(*args):
        draw, amplitude = next(calls)
        hit = first_hits[draw]
        passed = draw != 0 if amplitude == -1 else hit is None or amplitude < hit
        return {
            "test_accuracy": 0.5 if passed else 1.0,
            "chance": 0.5,
            "wilson_95": [0.4, 0.6] if passed else [0.9, 1.0],
            "permutation_null": {"p_value": 1.0 if passed else 1 / 201},
        }

    monkeypatch.setattr(twoobj, "ridge_probe", probe)
    output = {}
    ctl.sensitivity_probe({("delimiter", 0): features}, profiles, cfg, "cpu", output)
    assert output["n_baselines_at_chance"] == 4
    assert output["n_valid_detections"] == 3
    assert output["draws"][0]["status"] == "limit_not_interpretable"
    assert output["draws"][-1]["status"] == "no_detection"
    assert output["median_smallest_detected_amplitude"] == ctl.AMPLITUDES[3]


def test_forward_count_mismatch_blocks_completion(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    forwards, rows = ctl.planned_forwards(cfg)
    monkeypatch.setattr(ctl, "planned_forwards", lambda _: (forwards + 1, rows))
    with pytest.raises(RuntimeError, match="Forward count mismatch"):
        ctl.run_controls(cfg, receiver_for_controls())
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert partial["actual_forward_passes"] == forwards
    assert partial["planned_forward_passes"] == forwards + 1
    assert not partial["complete"]


def test_refuses_partial_before_backend_load(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    Path(cfg.out + ".partial").touch()
    monkeypatch.setattr(twoobj, "TwoObjBackend", lambda *_: pytest.fail("Backend loaded"))
    with pytest.raises(FileExistsError):
        ctl.main(
            [
                "--receiver",
                cfg.receiver,
                "--receiver-rev",
                cfg.receiver_rev,
                "--out",
                cfg.out,
                "--smoke",
            ]
        )
