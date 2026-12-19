"""CPU-only factorial and causal self-graft controls with a toy decoder."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from experiments.latent_bridge_zo import twoobj
from experiments.latent_bridge_zo.episodes import LABELS
from experiments.latent_bridge_zo.graft import ForwardResult
from tests.test_latent_bridge_zo_namepos import ToyTokenizer


class ColourTokenizer(ToyTokenizer):
    def encode(self, text, *, add_special_tokens):
        return self(
            [text],
            add_special_tokens=add_special_tokens,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()


class Bind(nn.Module):
    def __init__(self, encoding):
        super().__init__()
        self.encoding = encoding

    def forward(self, hidden_states: Tensor, sites, roles) -> tuple[Tensor, str]:
        hidden = hidden_states.clone()
        for i, (first, second, end) in enumerate(sites):
            hidden[i, end, :4] = hidden[i, first, :4]
            if self.encoding not in ("first", "ignore"):
                hidden[i, end, 4:8] = hidden[i, second, :4]
            if self.encoding == "leaky":
                hidden[i, end, 9] = roles[i]
            elif self.encoding == "leaky_first":
                hidden[i, first, 9] = roles[i]
            elif self.encoding == "leaky_second":
                hidden[i, second, 9] = roles[i]
            elif self.encoding == "probe_failure":
                hidden[i, first, :4] = 0
            elif self.encoding == "noisy":
                # Large residuals with small, query-dependent numerical noise.
                hidden[i, [first, second, end], 9] = 128 + roles[i] * 0.0005
        return hidden, "aux"


class Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, hidden):
        return hidden * self.factor


class ReadColour(nn.Module):
    def __init__(self, encoding):
        super().__init__()
        self.encoding = encoding

    def forward(self, hidden, sites, roles, orders):
        result = hidden.clone()
        for i, (first, second, end) in enumerate(sites):
            obj = roles[i]
            # Distinct block scales make a k+1 substitution invalid at k.
            delimiter = hidden[i, end, obj * 4 : obj * 4 + 4]
            value = hidden[i, (first, second)[obj], :4]
            if self.encoding not in ("ignore", "slot_failure") and float(delimiter.sum()) == 6:
                value = delimiter
            if self.encoding == "slot_failure" and any(
                float(hidden[i, pos, :4].sum()) != 6 for pos in (first, second)
            ):
                value = torch.zeros_like(value)
            label = orders[i].index(int(value.argmax())) if float(value.sum()) == 6 else 0
            result[i, -1] = 0
            # A delimiter feature affects logits even when text supplies the colour.
            result[i, -1, label] = hidden[i, -1, 8] + hidden[i, end, 8]
        return result


class ToyDecoder(nn.Module):
    def __init__(self, tokenizer, encoding):
        super().__init__()
        self.tokenizer = tokenizer
        self.layers = nn.ModuleList([Bind(encoding), Scale(2), Scale(3), ReadColour(encoding)])
        self.config = SimpleNamespace(model_type="toy")
        self.forward_calls = 0
        self.row_calls = 0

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
        assert not use_cache and return_dict
        assert torch.equal(position_ids, (attention_mask.cumsum(1) - 1).clamp_min(0))
        self.forward_calls += 1
        self.row_calls += len(input_ids)
        state = torch.zeros((*input_ids.shape, 10))
        sites, roles, orders = [], [], []
        colours = twoobj.COLOURS
        for i, ids in enumerate(input_ids.tolist()):
            pieces = [self.tokenizer.pieces[token].strip() for token in ids]
            end = pieces.index(twoobj.DELIMITER)
            positions = [
                j for j, piece in enumerate(pieces[:end]) if piece in (*colours, twoobj.FILLER)
            ]
            if not positions:
                # Bare text supplies nouns but no colour-bearing positions.
                positions = [
                    j
                    for j, piece in enumerate(pieces[:end])
                    if piece in sum(twoobj.OBJECT_PAIRS, ())
                ]
            assert len(positions) == 2
            sites.append((*positions, end))
            for j in positions:
                if pieces[j] in colours:
                    state[i, j, colours.index(pieces[j])] = 1
            first_candidate = pieces.index("A", end)
            query = pieces[end + 1 : first_candidate]
            nouns = [piece for piece in pieces[:end] if piece in sum(twoobj.OBJECT_PAIRS, ())]
            roles.append(nouns.index(next(noun for noun in nouns if noun in query)))
            orders.append([colours.index(pieces[pieces.index(label, end) + 2]) for label in LABELS])
            state[i, -1, 8] = 1
            state[i, end, 8] = 1
        initial = state
        first, aux = self.layers[0](hidden_states=state, sites=sites, roles=roles)
        assert aux == "aux"
        second = self.layers[1](first)
        third = self.layers[2](second)
        final = self.layers[3](third, sites, roles, orders)
        return SimpleNamespace(
            logits=final,
            hidden_states=(initial, first, second, third, final) if output_hidden_states else None,
        )


def toy_receiver(encoding="both"):
    receiver = twoobj.TwoObjBackend.__new__(twoobj.TwoObjBackend)
    receiver.tokenizer = ColourTokenizer()
    receiver.model = ToyDecoder(receiver.tokenizer, encoding)
    receiver.blocks = list(receiver.model.layers)
    receiver.device = torch.device("cpu")
    receiver.label_ids = (0, 1, 2, 3)
    receiver.last_logits_kwargs = {}
    receiver.tokenizer_fingerprint = "fake-sha256"
    receiver.tokenizer_file_size_bytes = 123
    return receiver


def config(tmp_path, **options):
    defaults = dict(
        seeds=(0,), n_profiles=64, src_layers=(0,), tgt_layers=(0,), batch_size=16, smoke=True
    )
    defaults.update(options)
    return twoobj.Config("toy", "a" * 40, str(tmp_path / "result.json"), **defaults)


def cell(seed, condition="intact", slot="one_slot", src=0, tgt=0, mode="replace", carrier="filler"):
    return next(
        c
        for c in seed["cells"]
        if (
            c["slot"],
            c["condition"],
            c["source_layer"],
            c["target_layer"],
            c["mode"],
            c["carrier"],
        )
        == (slot, condition, src, tgt, mode, carrier)
    )


def rates(summary, name="accuracy"):
    return [q[name] for q in summary["per_query"]]


def test_factorial_profiles_and_donors():
    profiles = twoobj.generate_profiles(256)
    assert len({(p.nouns, p.template, p.colours) for p in profiles}) == 256
    assert set(Counter(p.colours for p in profiles).values()) == {16}
    queries = twoobj.seed_queries(profiles, 0)
    assert all([q.profile.id for q in rows] == list(range(256)) for rows in queries)
    assert Counter(q.object_index for rows in queries for q in rows) == {0: 256, 1: 256}
    assert queries != twoobj.seed_queries(profiles, 1)
    assert all(set(Counter(q.correct_label for q in rows).values()) == {64} for rows in queries)
    donors = twoobj.donor_profiles(profiles, 0)
    mappings = twoobj.derangements(profiles, 0, 4)
    assert len(mappings) == 4 and len({tuple(m.values()) for m in mappings}) == 4
    assert mappings == twoobj.derangements(profiles, 0, 4)
    assert mappings != twoobj.derangements(profiles, 1, 4)
    all_mappings = twoobj.derangements(profiles, 0, twoobj.MAX_DERANGEMENTS)
    assert all(len({m[p.id] for m in all_mappings}) == 9 for p in profiles)
    assert all(len({m[p.id] for m in mappings}) == 4 for p in profiles)
    for mapping in all_mappings:
        assert sorted(mapping.values()) == list(range(256))
        for own, donor in mapping.items():
            a, b = profiles[own], profiles[donor]
            assert own != donor and a.group == b.group
            assert all(x != y for x, y in zip(a.colours, b.colours, strict=True))
    assert len(donors["swapped"]) == 192
    for condition, mapping in donors.items():
        for own, donor in mapping.items():
            a, b = profiles[own], profiles[donor]
            assert a.group == b.group
            if condition == "single_change_first":
                assert a.colours[0] != b.colours[0] and a.colours[1] == b.colours[1]
            elif condition == "single_change_second":
                assert a.colours[0] == b.colours[0] and a.colours[1] != b.colours[1]
            elif condition == "swapped":
                assert a.colours[0] != a.colours[1] and a.colours == b.colours[::-1]


def test_token_positions_and_variants():
    receiver = toy_receiver()
    tokens = twoobj.verify_tokens(receiver)
    profiles = twoobj.generate_profiles(256)
    queries = twoobj.seed_queries(profiles, 3)[0]
    rows = [queries[0], queries[-1]]
    source = twoobj.prepare_rows(receiver, rows, (True, True), tokens)
    assert source.batch.attention_mask[0].sum() != source.batch.attention_mask[1].sum()
    for visible in twoobj.TEXT_SLOTS[1:]:
        carrier = twoobj.prepare_rows(receiver, rows, visible, tokens)
        twoobj.verify_variant(source, carrier, visible)
        for i in range(len(rows)):
            changed = (source.batch.input_ids[i] != carrier.batch.input_ids[i]).nonzero().flatten()
            assert changed.tolist() == [
                int(source.sites[site][i])
                for site, show in zip(twoobj.SLOTS, visible, strict=True)
                if not show
            ]
    bare = twoobj.prepare_rows(receiver, rows, None, tokens)
    assert set(bare.sites) == {"delimiter"}
    for i, row in enumerate(rows):
        prompt = row.prompt(None)
        assert prompt.content[prompt.start : prompt.start + 3] == "End"
        assert bare.batch.input_ids[i, bare.sites["delimiter"][i]] == tokens["End"]
        assert "unknown" not in prompt.content
    receiver.tokenizer.split_words.add("green")
    with pytest.raises(ValueError, match="single token for ' green'"):
        twoobj.verify_tokens(receiver)


@pytest.mark.parametrize(
    "encoding,expected", [("first", [1.0, 0.25]), ("both", [1.0, 1.0]), ("ignore", [0.25, 0.25])]
)
def test_receiver_controls(tmp_path, encoding, expected):
    receiver = toy_receiver(encoding)
    cfg = config(tmp_path, batch_size=32)
    output = twoobj.run_twoobj(cfg, receiver)
    seed = output["per_seed"][0]
    assert receiver.model.forward_calls == output["planned_forward_passes"]
    assert receiver.model.row_calls == output["planned_row_forwards"]
    assert seed["checks"]["graft_checks"]["passed"]
    assert seed["checks"]["query_invariance"]["passed"]
    assert seed["checks"]["query_invariance"]["profiles_checked"] == cfg.n_profiles
    assert seed["checks"]["known_good"]["passed"]
    assert seed["checks"]["delimiter_zero"]["passed"]
    assert seed["checks"]["propagation"]["passed"]
    assert seed["checks"]["propagation"]["earlier_max_relative_error"] > twoobj.RELATIVE_ATOL
    assert seed["checks"]["known_good"]["earlier_max_abs_logit_error"] > twoobj.IDENTITY_ATOL
    assert seed["checks"]["known_good"]["carrier_full_text_logit_gap"] > twoobj.IDENTITY_ATOL
    chance = seed["checks"]["known_bad"]
    assert chance["by_construction"] and not chance["blocking"]
    assert chance["accuracy"] == 0.25 and chance["n"] == 128
    assert chance["per_query"] == [{"n": 64, "accuracy": 0.25}] * 2
    assert "band" not in chance and "within_band" not in chance
    assert "0.25 by construction" in output["reading_notes"]
    assert seed["wall_time_seconds"] > 0
    assert seed["batched_forwards"] == receiver.model.forward_calls
    assert seed["batched_forwards_per_second"] == (
        seed["batched_forwards"] / seed["wall_time_seconds"]
    )
    baselines = seed["baselines"]
    assert rates(baselines["full_text"]) == [1, 1]
    assert rates(baselines["carrier"]) == [0.25, 0.25]
    assert rates(baselines["text_first_only"]) == [1, 0.25]
    assert rates(baselines["text_second_only"]) == [0.25, 1]
    assert baselines["text_first_only"]["accuracy"] == 0.625
    assert rates(cell(seed)) == expected
    assert rates(cell(seed, slot="two_slot")) == [1, 1]
    changed_first = cell(seed, "single_change_first")
    changed_second = cell(seed, "single_change_second")
    assert rates(changed_first, "donor_follow_rate") == expected
    assert rates(changed_second, "donor_follow_rate") == expected
    assert rates(changed_first) == [0 if expected[0] == 1 else 0.25, expected[1]]
    assert rates(changed_second) == [expected[0], 0 if expected[1] == 1 else 0.25]
    assert [q["query_relation"] for q in changed_first["per_query"]] == ["changed", "unchanged"]
    assert cell(seed, "swapped")["total"] == 96
    assert rates(cell(seed, "swapped"), "donor_follow_rate") == expected
    deranged = cell(seed, "deranged")
    assert deranged["source_answer_differs"] == deranged["total"] == 128 * cfg.n_derangements
    paired = deranged["paired_intact_minus_deranged"]
    assert len(paired["per_profile_means"]) == cfg.n_profiles
    assert len(paired["per_derangement_means"]) == cfg.n_derangements
    assert paired["mean"] == pytest.approx(
        cell(seed)["mean_logp_correct"] - deranged["mean_logp_correct"]
    )
    assert cell(seed)["mean_delta_vs_carrier"] == pytest.approx(
        cell(seed)["mean_logp_correct"] - baselines["carrier"]["mean_logp_correct"]
    )
    assert rates(cell(seed, slot="colour_slot_first")) == [1, 0.25]
    assert rates(cell(seed, slot="colour_slot_second")) == [0.25, 1]
    assert all(c["passed"] for c in seed["checks"]["colour_slot_known_good"].values())
    assert rates(cell(seed, carrier="bare")) == expected
    assert rates(baselines["carrier_bare"]) == [0.25, 0.25]
    assert all(c["slot"] == "one_slot" for c in seed["cells"] if c["carrier"] == "bare")
    assert seed["checks"]["bare_skipped"]["reason"]
    good = output["probes"]["known_good"]
    assert good["passed"] and good["token_identity"] and good["by_construction"]
    probe = output["probes"]["source_delimiter"][0]
    if encoding == "ignore":
        assert probe["first"]["test_accuracy"] == 1.0
        assert cell(seed)["accuracy"] == 0.25
        assert cell(seed)["mean_kl_carrier_to_grafted"] == 0
        assert cell(seed)["mean_max_abs_label_logit_change"] == 0
    if encoding == "first":
        assert probe["second"]["test_accuracy"] <= probe["second"]["permutation_null"]["p95"]
        assert probe["second"]["permutation_null"]["p_value"] > 0.05
    if encoding == "both":
        assert cell(seed)["mean_kl_carrier_to_grafted"] > 0
        assert cell(seed)["mean_max_abs_label_logit_change"] > 0
    for carrier in cfg.carriers:
        zero = seed["checks"]["delimiter_zero_by_layer"][carrier][0]
        assert not zero["blocking"] and zero["n"] == 128
        assert zero["mean_max_abs_label_logit_change"] == 6
        assert zero["max_abs_logit_change"] == 6
    sensitivity = output["probes"]["sensitivity"]
    assert sensitivity["layer"] == 0
    assert [a["amplitude"] for a in sensitivity["amplitudes"]] == [0.25, 0.5, 1, 2]
    assert all(a["n_test"] == cfg.n_profiles for a in sensitivity["amplitudes"])
    for carrier in cfg.carriers:
        probe = output["probes"]["carrier_delimiter"][carrier][0]
        assert probe["by_construction"] and probe["pair"]["test_accuracy"] == 1 / 16
        assert probe["first"]["test_accuracy"] == probe["second"]["test_accuracy"] == 0.25
    for q in deranged["per_query"]:
        assert sum(map(sum, q["pred_vs_correct"])) == q["total"]
        assert sum(map(sum, q["pred_vs_source"])) == q["total"]
    if encoding == "both":
        assert deranged["donor_follow_when_differs"] == 1
        assert rates(cell(seed, "single_change_first", "two_slot")) == [0, 1]
        assert rates(cell(seed, "single_change_second", "two_slot")) == [1, 0]
    assert "pooled" not in output
    assert output["receiver"]["tokenizer_fingerprint"] == "fake-sha256"
    assert output["code_sha256"] == {
        str(p.relative_to(Path(twoobj.__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(twoobj.__file__).parent.rglob("*.py")
    }
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert not partial["complete"] and len(partial["per_seed"]) == 1
    twoobj.write_final(cfg.out, output)
    with pytest.raises(FileExistsError):
        twoobj.write_final(cfg.out, output)
    with pytest.raises(FileExistsError):
        twoobj.run_twoobj(cfg, receiver)


def test_block_index_is_raw_block_output(tmp_path):
    receiver = toy_receiver()
    cfg = config(tmp_path, src_layers=(0, 1), tgt_layers=(0, 1, 3))
    queries = twoobj.seed_queries(twoobj.generate_profiles(16), 0)[0]
    prepared = twoobj.prepare_rows(receiver, queries, (True, True), twoobj.verify_tokens(receiver))
    _, captured = twoobj.capture_profile(receiver, prepared, {"delimiter": (0, 1)})
    assert torch.all(captured["delimiter", 0][:, :8].sum(dim=1) == 2)
    assert torch.all(captured["delimiter", 1][:, :8].sum(dim=1) == 4)
    output = twoobj.run_twoobj(cfg, receiver)
    seed = output["per_seed"][0]
    assert rates(cell(seed, src=0, tgt=0)) == [1, 1]
    assert rates(cell(seed, src=1, tgt=1)) == [1, 1]
    assert rates(cell(seed, src=1, tgt=0)) == [0.25, 0.25]
    assert rates(cell(seed, src=0, tgt=1)) == [0.25, 0.25]
    assert cell(seed, src=0, tgt=1)["depth_relation"] == "shallower_into_deeper"
    assert cell(seed, src=1, tgt=0)["depth_relation"] == "deeper_into_shallower"
    assert cell(seed, src=1, tgt=1)["depth_relation"] == "same"
    assert all(c["depth_relation"] == "same" for c in seed["cells"] if c["mode"] == "add_norm")
    assert set(seed["checks"]["delimiter_zero_by_layer"]) == set(cfg.carriers)
    for layers in seed["checks"]["delimiter_zero_by_layer"].values():
        assert set(layers) == set(cfg.tgt_layers)
        assert layers[1]["mean_max_abs_label_logit_change"] == 6
        assert layers[3]["mean_max_abs_label_logit_change"] == 0
        assert not layers[3]["blocking"]
    # The explicit capture above adds one extra forward outside the experiment.
    assert output["planned_forward_passes"] == receiver.model.forward_calls - 1
    assert output["planned_row_forwards"] == receiver.model.row_calls - len(queries)


def test_query_invariance_accepts_relative_noise(tmp_path):
    output = twoobj.run_twoobj(config(tmp_path), toy_receiver("noisy"))
    check = output["per_seed"][0]["checks"]["query_invariance"]
    assert check["passed"]
    for site in ("delimiter", *twoobj.SLOTS):
        assert check["max_abs_errors"][site][0] > twoobj.IDENTITY_ATOL
        assert 0 < check["max_relative_errors"][site][0] <= twoobj.RELATIVE_ATOL


@pytest.mark.parametrize(
    "encoding,site", [("leaky", "delimiter"), ("leaky_first", "first"), ("leaky_second", "second")]
)
def test_query_leak_blocks_and_persists(tmp_path, encoding, site):
    cfg = config(tmp_path)
    with pytest.raises(RuntimeError, match=f"{site} query-invariance"):
        twoobj.run_twoobj(cfg, toy_receiver(encoding))
    result = json.loads(Path(cfg.out + ".partial").read_text())
    assert not result["complete"] and not result["per_seed"]
    check = result["failed_seed"]["checks"]["query_invariance"]
    assert not check["passed"]
    assert check["max_relative_errors"][site]["0"] > twoobj.RELATIVE_ATOL
    assert not Path(cfg.out).exists()


def test_propagation_rejects_vacuous_earlier_control(tmp_path, monkeypatch):
    original = twoobj.graft_positions
    correct_positions = None

    def ignore_offset(blocks, run, positions, layer, vector, mode):
        nonlocal correct_positions
        if torch.any(vector):
            if correct_positions is None:
                correct_positions = positions
            positions = correct_positions
        return original(blocks, run, positions, layer, vector, mode)

    monkeypatch.setattr(twoobj, "graft_positions", ignore_offset)
    cfg = config(tmp_path)
    with pytest.raises(RuntimeError, match="propagation check failed"):
        twoobj.run_twoobj(cfg, toy_receiver())
    result = json.loads(Path(cfg.out + ".partial").read_text())
    check = result["failed_seed"]["checks"]["propagation"]
    assert not check["passed"]
    assert check["earlier_max_relative_error"] <= twoobj.RELATIVE_ATOL


def test_embedding_swap_rejects_vacuous_earlier_control(tmp_path, monkeypatch):
    original = twoobj.graft_embedding
    correct_positions = []
    calls = 0

    def ignore_offset(block, carrier, positions, vector, eligible):
        nonlocal calls
        if len(correct_positions) < 2:
            correct_positions.append(positions)
        else:
            # Nested hooks execute second site first, then first site.
            index = calls % 2
            positions = correct_positions[index]
        calls += 1
        return original(block, carrier, positions, vector, eligible)

    monkeypatch.setattr(twoobj, "graft_embedding", ignore_offset)
    cfg = config(tmp_path)
    with pytest.raises(RuntimeError, match="Double embedding swap failed"):
        twoobj.run_twoobj(cfg, toy_receiver())
    result = json.loads(Path(cfg.out + ".partial").read_text())
    check = result["failed_seed"]["checks"]["known_good"]
    assert not check["passed"]
    assert check["earlier_max_abs_logit_error"] <= twoobj.IDENTITY_ATOL


def test_tokenization_audit_once_per_run(tmp_path, monkeypatch):
    receiver = toy_receiver()
    cfg = config(tmp_path, seeds=(3, 1), rows_out=str(tmp_path / "rows.jsonl.gz"))
    probe_calls = []
    original = twoobj.measure_probes

    def count_probes(*args):
        probe_calls.append(1)
        return original(*args)

    monkeypatch.setattr(twoobj, "measure_probes", count_probes)
    result = twoobj.run_twoobj(cfg, receiver)
    assert len(probe_calls) == 1
    audit = result["tokenization_audit"]
    assert audit["seed"] == 3
    rows = twoobj.seed_queries(twoobj.generate_profiles(cfg.n_profiles), 3)[0][: cfg.batch_size]
    for name, visible in (("source", (True, True)), ("filler", (False, False))):
        prepared = twoobj.prepare_rows(receiver, rows, visible, result["token_ids"])
        row = audit[name]
        assert row["rendered"] == receiver.render(rows[0].prompt(visible).content)
        assert row["input_ids"] == prepared.batch.input_ids[0].tolist()
        assert row["attention_mask"] == prepared.batch.attention_mask[0].tolist()
        for site, word in zip(
            twoobj.SLOTS,
            rows[0].profile.colours if all(visible) else (twoobj.FILLER,) * 2,
            strict=True,
        ):
            info = row["sites"][site]
            assert info["position"] == int(prepared.sites[site][0])
            assert info["token_id"] == row["input_ids"][info["position"]]
            assert info["decoded_token"] == f" {word}"
        delimiter = row["sites"]["delimiter"]
        assert delimiter["position"] == int(prepared.sites["delimiter"][0])
        assert delimiter["token_id"] == row["input_ids"][delimiter["position"]]
        assert delimiter["decoded_token"] == twoobj.DELIMITER
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert partial["tokenization_audit"] == audit
    assert all("tokenization_audit" not in seed for seed in partial["per_seed"])
    with gzip.open(cfg.rows_out, "rt") as stream:
        records = [json.loads(line) for line in stream]
    first_end = records.index({"seed_complete": 3})
    assert all(row["seed"] == 3 for row in records[:first_end])
    assert all(row["seed"] == 1 for row in records[first_end + 1:-1])
    assert records[-1] == {"seed_complete": 1}


def test_smoke_respects_explicit_args():
    args = ["--receiver", "toy", "--receiver-rev", "a" * 40, "--out", "out.json"]
    cfg = twoobj.parse_args([*args, "--smoke", "--seeds", "1", "3", "--src-layers", "1", "2"])
    assert cfg.seeds == (1, 3) and cfg.src_layers == (1, 2)
    assert cfg.n_profiles == 64 and cfg.tgt_layers == (0,)
    cfg = twoobj.parse_args(
        [
            *args,
            "--smoke",
            "--n-profiles",
            "256",
            "--tgt-layers",
            "0",
            "2",
        ]
    )
    assert cfg.n_profiles == 256 and cfg.tgt_layers == (0, 2)
    assert cfg.seeds == (0,) and cfg.src_layers == (0,)
    assert twoobj.parse_args(args) == twoobj.Config("toy", "a" * 40, "out.json")
    cfg = twoobj.parse_args([*args, "--smoke"])
    assert twoobj.planned_forwards(cfg, 28) == (142, 8896)


def test_default_plan_and_help(capsys):
    cfg = twoobj.Config("toy", "a" * 40, "out.json")
    assert twoobj.planned_forwards(cfg, 28) == (42380, 2712320)
    with pytest.raises(SystemExit) as exc:
        twoobj.parse_args(["--help"])
    assert exc.value.code == 0
    assert "--n-profiles" in capsys.readouterr().out


def test_logp_and_paired_differences():
    profiles = twoobj.generate_profiles(16)
    queries = [
        [twoobj.Query(profiles[i], obj, twoobj.COLOURS, 0) for i in range(2)] for obj in range(2)
    ]
    # The correct labels are red and blue for both roles in these two profiles.
    probabilities = torch.tensor(
        [[0.5, 0.25, 0.125, 0.125], [0.25, 0.5, 0.125, 0.125]], dtype=torch.float64
    )
    intact_results = [ForwardResult(probabilities.log(), torch.ones(2))] * 2
    base_results = [ForwardResult(torch.zeros(2, 4), torch.ones(2))] * 2
    _, base = twoobj.summarize(base_results, queries, profiles)
    summary, intact = twoobj.summarize(
        intact_results, queries, profiles, carrier_logps=base,
        carrier_logits=torch.stack([r.label_logits for r in base_results]),
    )
    from math import log

    assert torch.allclose(intact, torch.full((2, 2), log(0.5), dtype=torch.float64))
    assert summary["mean_logp_correct"] == pytest.approx(log(0.5))
    assert summary["mean_delta_vs_carrier"] == pytest.approx(log(2))
    assert summary["mean_kl_carrier_to_grafted"] == pytest.approx(log(2) / 4)
    assert summary["mean_max_abs_label_logit_change"] == pytest.approx(log(8))
    # Different effects per role/draw/profile, while retaining paired row order.
    d1 = intact - torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    d2 = intact - torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    paired = twoobj.paired_differences(intact, [d1, d2], [0, 1])
    assert paired["mean"] == pytest.approx(4.5)
    assert paired["per_derangement_means"] == pytest.approx([2.5, 6.5])
    assert paired["per_profile_means"] == [
        {"recipient_profile_id": 0, "mean": 4.0},
        {"recipient_profile_id": 1, "mean": 5.0},
    ]


def test_probe_group_holdout_linear_and_noise():
    profiles = twoobj.generate_profiles(192)
    split = twoobj.probe_split(profiles)
    assert len(split) == 4 and all(len(fold) == 3 for fold in split)
    assert sorted(group for fold in split for group in fold) == list(range(12))
    assert all(len(fold) == 4 for fold in twoobj.probe_split(twoobj.generate_profiles(256)))
    groups = torch.tensor([p.group for p in profiles])
    labels = torch.tensor([twoobj.COLOURS.index(p.colours[0]) for p in profiles])
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(192, 1536, generator=generator, dtype=torch.float64)
    code = torch.nn.functional.one_hot(labels, 4).double() @ torch.randn(
        4, 1536, generator=generator, dtype=torch.float64
    )
    planted = twoobj.ridge_probe(code + 0.5 * noise, labels, groups, split, 4)
    assert planted["test_accuracy"] == 1.0
    assert planted["permutation_null"]["p_value"] == 1 / 201
    assert planted["wilson_95"][1] == pytest.approx(1.0)
    bad = twoobj.ridge_probe(noise, labels, groups, split, 4)
    assert bad["permutation_null"]["p_value"] > 0.05
    assert bad["test_accuracy"] <= bad["permutation_null"]["p95"]
    for probe in (planted, bad):
        assert probe["n_test"] == sum(f["n_test"] for f in probe["folds"]) == 192
        assert probe["permutation_null"]["n_permutations"] == 200
        assert probe["wilson_95"][0] <= probe["test_accuracy"] <= probe["wilson_95"][1]
        assert probe["permutation_null"]["mean"] == pytest.approx(0.25, abs=0.03)


def test_rows_out_smoke_and_no_main_rows(tmp_path):
    receiver = toy_receiver()
    cfg = config(
        tmp_path, rows_out=str(tmp_path / "rows.jsonl.gz"), n_derangements=2, batch_size=64
    )
    output = twoobj.run_twoobj(cfg, receiver)
    seed = output["per_seed"][0]
    with gzip.open(cfg.rows_out, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert rows.pop() == {"seed_complete": 0}
    assert len(rows) == sum(c["total"] for c in seed["cells"]) + sum(
        c["total"] for c in seed["baselines"].values()
    )
    assert all("logp_correct" in r for r in rows)
    grafted = [r for r in rows if r.get("condition") == "deranged"]
    assert {r["derangement_index"] for r in grafted} == {0, 1}
    assert all(r["recipient_profile_id"] != r["donor_profile_id"] for r in grafted)
    assert all(r["correct_label"] != r["donor_label"] for r in grafted)
    baseline = {
        (r["baseline"], r["recipient_profile_id"], r["object_index"]): r["logp_correct"]
        for r in rows
        if "baseline" in r
    }
    for r in grafted:
        name = "carrier" if r["carrier"] == "filler" else "carrier_bare"
        assert r["delta_vs_carrier"] == pytest.approx(
            r["logp_correct"] - baseline[name, r["recipient_profile_id"], r["object_index"]]
        )
    assert all("rows" not in c for c in [*seed["cells"], *seed["baselines"].values()])
    assert "queries" not in seed and "donor_profiles" not in seed
    assert set(output["tokenization_audit"]["bare"]["sites"]) == {"delimiter"}
    assert output["planned_forward_passes"] == receiver.model.forward_calls
    assert output["planned_row_forwards"] == receiver.model.row_calls


def test_bare_only(tmp_path):
    receiver = toy_receiver()
    cfg = config(tmp_path, carriers=("bare",), batch_size=64)
    output = twoobj.run_twoobj(cfg, receiver)
    seed = output["per_seed"][0]
    assert all(c["carrier"] == "bare" and c["slot"] == "one_slot" for c in seed["cells"])
    assert "known_good" not in seed["checks"] and "propagation" not in seed["checks"]
    assert output["planned_forward_passes"] == receiver.model.forward_calls
    assert output["planned_row_forwards"] == receiver.model.row_calls


@pytest.mark.parametrize(
    "encoding,carriers,message",
    [
        ("probe_failure", ("bare",), "First-colour block-0 probe accuracy"),
        ("slot_failure", ("filler",), "colour_slot_first block-0 accuracy"),
    ],
)
def test_blocking_accuracy_thresholds(tmp_path, encoding, carriers, message):
    cfg = config(tmp_path, carriers=carriers, rows_out=str(tmp_path / "rows.jsonl.gz"))
    with pytest.raises(RuntimeError, match=message):
        twoobj.run_twoobj(cfg, toy_receiver(encoding))
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert partial["failed_seed"]["rows_partial"]
    with gzip.open(cfg.rows_out, "rt") as stream:
        records = [json.loads(line) for line in stream]
    assert records and all("seed_complete" not in row for row in records)


def test_output_validation_before_backend(tmp_path, monkeypatch):
    rows = tmp_path / "rows.jsonl.gz"
    rows.touch()
    cfg = config(tmp_path, rows_out=str(rows))
    monkeypatch.setattr(twoobj, "TwoObjBackend", lambda *_: pytest.fail("Backend loaded"))
    with pytest.raises(FileExistsError, match="Row output already exists"):
        twoobj.main([
            "--receiver", cfg.receiver, "--receiver-rev", cfg.receiver_rev,
            "--out", cfg.out, "--smoke", "--rows-out", cfg.rows_out,
        ])
    with pytest.raises(ValueError, match="distinct derangements"):
        config(tmp_path, n_derangements=10).validate()
    with pytest.raises(ValueError, match="multiple of 16"):
        config(tmp_path, batch_size=7).validate()
