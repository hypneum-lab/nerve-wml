"""CPU-only factorial and causal self-graft controls with a toy decoder."""

from __future__ import annotations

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
            if self.encoding != "ignore" and float(delimiter.sum()) == 6:
                value = delimiter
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
        seeds=(0,), n_profiles=16, src_layers=(0,), tgt_layers=(0,), batch_size=16, smoke=True
    )
    defaults.update(options)
    return twoobj.Config("toy", "a" * 40, str(tmp_path / "result.json"), **defaults)


def cell(seed, condition="intact", slot="one_slot", src=0, tgt=0, mode="replace"):
    return next(
        c
        for c in seed["cells"]
        if (c["slot"], c["condition"], c["source_layer"], c["target_layer"], c["mode"])
        == (slot, condition, src, tgt, mode)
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
    assert sorted(donors["deranged"].values()) == list(range(256))
    assert len(donors["swapped"]) == 192
    for condition, mapping in donors.items():
        for own, donor in mapping.items():
            a, b = profiles[own], profiles[donor]
            assert a.group == b.group
            if condition == "deranged":
                assert a.colours != b.colours
            elif condition == "single_change_first":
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
    receiver.tokenizer.split_words.add("green")
    with pytest.raises(ValueError, match="single token for ' green'"):
        twoobj.verify_tokens(receiver)


@pytest.mark.parametrize(
    "encoding,expected", [("first", [1.0, 0.25]), ("both", [1.0, 1.0]), ("ignore", [0.25, 0.25])]
)
def test_receiver_controls(tmp_path, encoding, expected):
    receiver = toy_receiver(encoding)
    cfg = config(tmp_path, batch_size=7)
    output = twoobj.run_twoobj(cfg, receiver)
    seed = output["per_seed"][0]
    assert receiver.model.forward_calls == output["planned_forward_passes"]
    assert receiver.model.row_calls == output["planned_row_forwards"]
    assert seed["checks"]["graft_checks"]["passed"]
    assert seed["checks"]["query_invariance"]["passed"]
    assert seed["checks"]["query_invariance"]["profiles_checked"] == 16
    assert seed["checks"]["known_good"]["passed"]
    assert seed["checks"]["delimiter_zero"]["passed"]
    assert seed["checks"]["propagation"]["passed"]
    assert seed["checks"]["propagation"]["earlier_max_relative_error"] > twoobj.RELATIVE_ATOL
    assert seed["checks"]["known_good"]["earlier_max_abs_logit_error"] > twoobj.IDENTITY_ATOL
    assert seed["checks"]["known_good"]["carrier_full_text_logit_gap"] > twoobj.IDENTITY_ATOL
    chance = seed["checks"]["known_bad"]
    assert chance["by_construction"] and not chance["blocking"]
    assert chance["accuracy"] == 0.25 and chance["n"] == 32
    assert chance["per_query"] == [{"n": 16, "accuracy": 0.25}] * 2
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
    assert cell(seed, "swapped")["total"] == 24
    assert rates(cell(seed, "swapped"), "donor_follow_rate") == expected
    deranged = cell(seed, "deranged")
    assert deranged["source_answer_differs"] == sum(
        row["correct_label"] != row["donor_label"] for row in deranged["rows"]
    )
    for record in deranged["rows"]:
        assert {
            "source_profile_id",
            "donor_profile_id",
            "object_index",
            "predicted_label",
            "correct_label",
            "label_mass",
            "donor_label",
        } <= record.keys()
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
    cfg = config(tmp_path, src_layers=(0, 1), tgt_layers=(0, 1))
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


def test_tokenization_audit_once_per_run(tmp_path):
    receiver = toy_receiver()
    cfg = config(tmp_path, seeds=(3, 1))
    result = twoobj.run_twoobj(cfg, receiver)
    audit = result["tokenization_audit"]
    assert audit["seed"] == 3
    rows = twoobj.seed_queries(twoobj.generate_profiles(cfg.n_profiles), 3)[0]
    for name, visible in (("source", (True, True)), ("carrier", (False, False))):
        prepared = twoobj.prepare_rows(receiver, rows, visible, result["token_ids"])
        row = audit[name]
        assert row["rendered"] == receiver.render(rows[0].prompt(visible).content)
        assert row["input_ids"] == prepared.batch.input_ids[0].tolist()
        assert row["attention_mask"] == prepared.batch.attention_mask[0].tolist()
        for site, word in zip(
            twoobj.SLOTS, rows[0].profile.colours if all(visible) else (twoobj.FILLER,) * 2,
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


def test_smoke_respects_explicit_args():
    args = ["--receiver", "toy", "--receiver-rev", "a" * 40, "--out", "out.json"]
    cfg = twoobj.parse_args([*args, "--smoke", "--seeds", "1", "3", "--src-layers", "1", "2"])
    assert cfg.seeds == (1, 3) and cfg.src_layers == (1, 2)
    assert cfg.n_profiles == 32 and cfg.tgt_layers == (0,)
    cfg = twoobj.parse_args([
        *args, "--smoke", "--n-profiles", "256", "--tgt-layers", "0", "2",
    ])
    assert cfg.n_profiles == 256 and cfg.tgt_layers == (0, 2)
    assert cfg.seeds == (0,) and cfg.src_layers == (0,)
    assert twoobj.parse_args(args) == twoobj.Config("toy", "a" * 40, "out.json")
    cfg = twoobj.parse_args([*args, "--smoke"])
    assert twoobj.planned_forwards(cfg, 28) == (67, 2080)


def test_default_plan_and_help(capsys):
    cfg = twoobj.Config("toy", "a" * 40, "out.json")
    assert twoobj.planned_forwards(cfg, 28) == (17475, 1118400)
    with pytest.raises(SystemExit) as exc:
        twoobj.parse_args(["--help"])
    assert exc.value.code == 0
    assert "--n-profiles" in capsys.readouterr().out
