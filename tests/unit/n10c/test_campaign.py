"""Campaign tests: fake train/eval functions, no mlx / procgen needed."""
import hashlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from experiments.procgen_multiagent_gtm_comm.campaign import guards
from experiments.procgen_multiagent_gtm_comm.campaign import queue as q
from experiments.procgen_multiagent_gtm_comm.campaign import run_campaign as rc


@pytest.fixture(autouse=True)
def _frozen_registered_preset(monkeypatch):
    """These runner tests exercise the 60-run mechanics with the frozen
    configuration (no pre-trained trunk, no control runs); the fix-C
    specifics (seed trunks, the 10 control runs of seed 101, the liveness
    restart) are tested in test_liveness_control.py."""
    monkeypatch.setattr(guards, "REGISTERED_TRAIN_OPTIONS", "frozen-20261024")


TOTAL = 64


SEEDS6 = (0, 17, 42, 73, 101, 131)
HOST_OF = {0: "macm1", 17: "macm1", 42: "macm1", 73: "kxkm", 101: "kxkm", 131: "kxkm"}


def test_queue_is_the_frozen_60_unique_runs():
    runs = q.build_queue()
    assert len(runs) == 60 and len({r.run_id for r in runs}) == 60
    reg = [r for r in runs if r.condition == "registered"]
    closed = [r for r in runs if r.condition == "closed"]
    assert len(reg) == 36 and len(closed) == 24
    assert {(r.arm, r.seed) for r in reg} == {
        (a, s) for a in ("gtm", "mlp", "atoc", "dial", "eng", "nocomm")
        for s in SEEDS6}
    assert {(r.arm, r.seed) for r in closed} == {
        (a, s) for a in ("gtm", "dial", "eng", "nocomm") for s in SEEDS6}
    assert q.SEEDS == SEEDS6 and q.N_RUNS == 60


def test_seed_to_host_mapping_exact_and_per_run_host_field():
    assert q.SEED_HOST == HOST_OF
    for r in q.build_queue():
        assert r.host == HOST_OF[r.seed]
        assert q.new_state(r)["host"] == HOST_OF[r.seed]
    # all arms and both conditions of a seed share its host
    for s in SEEDS6:
        assert len({r.host for r in q.build_queue() if r.seed == s}) == 1


def test_host_filtering_partitions_the_queue():
    mac, kx = q.runs_for_host("macm1"), q.runs_for_host("kxkm")
    assert len(mac) == 30 and len(kx) == 30
    assert {r.seed for r in mac} == {0, 17, 42}
    assert {r.seed for r in kx} == {73, 101, 131}
    assert set(mac) | set(kx) == set(q.build_queue()) and not set(mac) & set(kx)
    with pytest.raises(ValueError):
        q.runs_for_host("grosmac")


def test_queue_order_deterministic_and_balanced():
    assert q.build_queue() == q.build_queue()
    runs = q.build_queue()
    first10 = runs[:10]  # one complete seed block
    assert {r.seed for r in first10} == {0}
    assert sum(r.condition == "closed" for r in first10) == 4
    # arm rotation: the first run is not the same arm for every seed
    firsts = [runs[i * 10].arm for i in range(6)]
    assert len(set(firsts)) > 1


KX = q.runs_for_host("kxkm")
FIRST, SECOND = KX[0], KX[1]
FIRST_TAG = f"{FIRST.arm}/{FIRST.condition}/{FIRST.seed}"


def _is_first(kw):
    return (kw["arm"], kw["seed"], kw["condition"]) == (
        FIRST.arm, FIRST.seed, FIRST.condition)


def _rec(**kw):
    base = dict(training_failure=False, pair_steps_done=TOTAL,
                last_checkpoint=f"ckpt_{TOTAL}.safetensors", wall_time_s=1.0,
                failure_reason=None)
    base.update(kw)
    return SimpleNamespace(**base)


class _Eval:
    S, R_intact = 0.1, 0.5

    def to_json(self):
        return json.dumps({"S": self.S})


class _Cross:
    def __init__(self, ckpt0, ckpt1, arm, cond, seed0, seed1):
        self.R_cross = 0.25
        self.d = {"arm": arm, "condition": cond, "seed_role0": seed0,
                  "seed_role1": seed1, "R_cross": 0.25,
                  "untrained": ckpt0 is None or ckpt1 is None}

    def to_json(self):
        return json.dumps(self.d)


def _campaign(tmp_path, train, eval_fn=None, gpu=None, archive=None,
              ckpts=True, mkdir=True, host="kxkm", cross_fn=None, **o):
    calls = {"train": [], "eval": [], "cross": []}

    def t(**kw):
        calls["train"].append(kw["arm"] + "/" + kw["condition"] + f"/{kw['seed']}")
        if mkdir:
            kw["out_dir"].mkdir(parents=True, exist_ok=True)
        if ckpts:
            (kw["out_dir"] / f"ckpt_{TOTAL}.safetensors").write_text("x")
        return train(len(calls["train"]), kw)

    def e(ckpt, arm, cond, seed, env_factory=None):
        calls["eval"].append((ckpt, arm))
        return (eval_fn or (lambda *a: _Eval()))(ckpt, arm, cond, seed)

    def x(ckpt0, ckpt1, arm, cond, seed0, seed1, env_factory=None):
        calls["cross"].append((ckpt0, ckpt1, arm, cond, seed0, seed1))
        return (cross_fn or (lambda *a: _Cross(*a)))(ckpt0, ckpt1, arm, cond, seed0, seed1)

    if "trial" not in o:
        o.setdefault("registration", guards.make_context_for_tests())
    c = rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host=host, total_pair_steps=TOTAL,
                               min_free_gb=8, **o),
                    train_fn=t, eval_fn=e, cross_fn=x, gpu_fn=gpu or (lambda: None),
                    archive_fn=archive, log=lambda *_: None)
    (tmp_path / "c").mkdir(exist_ok=True)
    return c, calls


def test_full_campaign_runs_all_and_resume_skips_done(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec())
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert len(calls["train"]) == 30 and len(calls["eval"]) == 30
    assert all(c.store.load(s)["status"] == q.DONE for s in KX)
    c2, calls2 = _campaign(tmp_path, lambda n, kw: _rec())
    assert c2.run() == rc.EXIT_AWAITING_SYNC
    assert calls2["train"] == [] and calls2["eval"] == []


def test_resume_after_interruption_restarts_running_from_scratch(tmp_path):
    first = FIRST
    c, calls = _campaign(tmp_path, lambda n, kw: _rec())
    c.pin({})
    st = c.store.load(first)
    st["status"] = q.RUNNING
    c.store.save(st)
    (c.dir / "runs" / first.run_id).mkdir(parents=True)
    (c.dir / "runs" / first.run_id / "partial").write_text("p")
    assert c.run() == rc.EXIT_AWAITING_SYNC
    s = c.store.load(first)
    assert s["status"] == q.DONE and s["infra_failures"] == 1  # counted
    assert (c.dir / "runs" / f"{first.run_id}.failed-1" / "partial").exists()


def _boom_first(n, kw):
    if _is_first(kw):
        raise OSError("disk")
    return _rec()


def test_infra_restart_capped_at_two_then_training_failure(tmp_path):
    c, calls = _campaign(tmp_path, _boom_first)
    code = c.run()
    first = FIRST
    assert calls["train"].count(FIRST_TAG) == 3  # 1 + 2 restarts
    s = c.store.load(first)
    assert s["status"] == q.TRAINING_FAILURE and s["infra_failures"] == 3
    assert s["infra_exhausted"] and s["eval_done"]
    assert not q.needs_training(s)
    # evaluated at the last finite checkpoint kept from the failed attempts
    ckpt = calls["eval"][0][0]
    assert ckpt is not None and ckpt.resolve().exists()
    assert code == rc.EXIT_AWAITING_SYNC
    c2, calls2 = _campaign(tmp_path, _boom_first)
    c2.run()
    assert calls2["train"] == [] and calls2["eval"] == []


def test_infra_exhausted_without_checkpoint_evaluates_init(tmp_path):
    c, calls = _campaign(tmp_path, _boom_first, ckpts=False)
    c.run()
    assert calls["eval"][0][0] is None
    s = c.store.load(FIRST)
    assert s["status"] == q.TRAINING_FAILURE and s["eval_done"]


def test_tmp_checkpoint_never_picked(tmp_path):
    def t(n, kw):
        for name in ("ckpt_100.safetensors", "ckpt_200.tmp.safetensors"):
            (kw["out_dir"] / name).write_text("x")
        if _is_first(kw):
            raise OSError("disk")
        return _rec()
    c, calls = _campaign(tmp_path, t, ckpts=False)
    c.run()
    assert calls["eval"][0][0].name == "ckpt_100.safetensors"
    files = rc.archive_files(c.run_dir(FIRST), None)
    assert not any("tmp" in f.name for f in files)


def test_exhausted_before_run_dir_created_still_evaluates(tmp_path):
    c, calls = _campaign(tmp_path, _boom_first, ckpts=False, mkdir=False)
    assert c.run() == rc.EXIT_AWAITING_SYNC
    s = c.store.load(FIRST)
    assert s["eval_done"] and s["eval_failures"] == 0
    assert calls["eval"][0][0] is None
    assert (c.run_dir(FIRST) / "eval.json").exists()


def test_exhausted_checkpoint_found_in_earlier_failed_dir(tmp_path):
    made = {"n": 0}

    def t(n, kw):
        made["n"] += 1
        if _is_first(kw):
            if made["n"] > 1:  # later attempts leave no checkpoint
                for f in kw["out_dir"].glob("ckpt_*"):
                    f.unlink()
            raise OSError("disk")
        return _rec()
    c, calls = _campaign(tmp_path, t)
    c.run()
    ckpt = calls["eval"][0][0]
    assert ckpt is not None and ckpt.resolve().exists()
    assert ".failed-1" in str(ckpt.resolve())


def test_infra_failure_then_success(tmp_path):
    def flaky(n, kw):
        if n == 1:
            raise RuntimeError("procgen stub in use")
        return _rec()
    c, calls = _campaign(tmp_path, flaky)
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert calls["train"][0] == calls["train"][1]
    assert c.store.load(FIRST)["infra_failures"] == 1


def test_training_failure_not_retried_and_evaluated_untrained(tmp_path):
    def tf(n, kw):
        if n == 1:
            return _rec(training_failure=True, pair_steps_done=8,
                        last_checkpoint=None, failure_reason="nan")
        return _rec()
    c, calls = _campaign(tmp_path, tf)
    assert c.run() == rc.EXIT_AWAITING_SYNC
    first = FIRST
    s = c.store.load(first)
    assert s["status"] == q.TRAINING_FAILURE and s["eval_done"]
    assert calls["train"].count(FIRST_TAG) == 1
    assert calls["eval"][0][0] is None  # untrained init evaluated


def test_eval_only_after_training_and_eval_retry_does_not_retrain(tmp_path):
    state = {"n": 0}

    def ev(ckpt, arm, cond, seed):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("eval crash")
        return _Eval()
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), eval_fn=ev)
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert calls["train"].count(FIRST_TAG) == 1
    assert c.store.load(FIRST)["eval_failures"] == 1


def test_gpu_guard_stops_without_state_change(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), gpu=lambda: 2.0)
    assert c.run() == rc.EXIT_GPU
    assert calls["train"] == []
    assert c.store.load(FIRST)["status"] == q.PENDING


def test_stop_file(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec())
    (c.dir / "STOP").write_text("")
    assert c.run() == rc.EXIT_STOP and calls["train"] == []


def test_archive_called_and_failure_nonfatal(tmp_path):
    got = []

    def arch(rd, files, target, run_id):
        got.append((run_id, sorted(f.name for f in files)))
        if len(got) == 1:
            raise RuntimeError("rsync down")
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), archive=arch,
                     archive_to="u@h:/p")
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert len(got) == 30
    assert not c.store.load(FIRST)["archived"]
    assert c.store.load(SECOND)["archived"]
    assert f"ckpt_{TOTAL}.safetensors" in got[1][1]


def test_pin_refuses_other_manifest(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec())
    c.pin({"manifest_sha256": "a", "commit": "b"})
    with pytest.raises(rc.GuardError):
        c.pin({"manifest_sha256": "other", "commit": "b"})


def test_pin_budget_and_trial_status(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), trial=True)
    c.pin({"manifest_sha256": "a"})
    c2, _ = _campaign(tmp_path, lambda n, kw: _rec(), trial=False,
                      registration=guards.make_context_for_tests())
    with pytest.raises(rc.GuardError, match="trial"):
        c2.pin({"manifest_sha256": "a"})
    c3, _ = _campaign(tmp_path, lambda n, kw: _rec(), trial=True)
    c3.o.total_pair_steps = TOTAL * 2
    with pytest.raises(rc.GuardError, match="total_pair_steps"):
        c3.pin({"manifest_sha256": "a"})


def test_unpinned_existing_state_refused(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec())
    c.store.save(c.store.load(FIRST))
    with pytest.raises(rc.GuardError, match="unpinned"):
        c.pin({})


def test_run_pins_budget_automatically(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec())
    c.run()
    meta = json.loads((c.dir / "campaign.json").read_text())
    assert meta["total_pair_steps"] == TOTAL and meta["trial"] is False


def test_main_refuses_without_freeze_tag_and_trains_nothing(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(rc, "_default_train", lambda **kw: called.append(kw))
    code = rc.main(["--campaign-dir", str(tmp_path / "c")])
    assert code == rc.EXIT_GUARD and called == []
    assert not (tmp_path / "c").exists()


def test_dry_run_trains_nothing_and_estimates(tmp_path, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(rc, "_default_train", lambda **kw: called.append(kw))
    thr = tmp_path / "t.json"
    thr.write_text(json.dumps({"results": {
        "gtm": {"pair_steps_per_s": 1000.0,
                "eval_proxy": {"seconds_per_model_2x200": 600.0}},
        "nocomm": {"pair_steps_per_s": 2000.0,
                   "eval_proxy": {"seconds_per_model_2x200": 300.0}}}}))
    code = rc.main(["--campaign-dir", str(tmp_path / "c"), "--dry-run",
                    "--throughput-json", str(thr)])
    out = capsys.readouterr().out
    assert code == 0 and called == []
    assert "60 runs" in out and "WOULD REFUSE" in out and "Estimated duration" in out
    assert not (tmp_path / "c").exists()
    e = rc.estimate(json.loads(thr.read_text()))
    # 12 gtm runs at 50M/1000/3600+600/3600 h, 48 others at nocomm rate
    gtm_h = 50e6 / 1000 / 3600 + 600 / 3600
    oth_h = 50e6 / 2000 / 3600 + 300 / 3600
    assert e["total_hours"] == pytest.approx(12 * gtm_h + 48 * oth_h)


def test_gpu_free_parsing_and_missing_smi(monkeypatch):
    monkeypatch.setattr(rc.platform, "system", lambda: "Linux")
    def ok(*a, **k):
        return SimpleNamespace(returncode=0, stdout="16384\n", stderr="")

    assert rc.gpu_free_gb(ok) == pytest.approx(16.0)

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    with pytest.raises(rc.GuardError):
        rc.gpu_free_gb(missing)
    monkeypatch.setattr(rc.platform, "system", lambda: "Darwin")
    assert rc.gpu_free_gb(missing) is None


# ---- hosts (seed -> host block factor, 2026-10-23) --------------------

def test_kxkm_campaign_touches_only_its_own_runs(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), host="kxkm")
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert len(calls["train"]) == 30 and len(calls["eval"]) == 30
    assert {int(t.rsplit("/", 1)[1]) for t in calls["train"]} == {73, 101, 131}
    # the other host's runs were never touched (no status file written)
    assert not any(c.store.path(s).exists() for s in q.runs_for_host("macm1"))


def test_macm1_trains_its_runs_and_never_evaluates(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), host="macm1")
    assert c.run() == rc.EXIT_OK
    assert len(calls["train"]) == 30 and calls["eval"] == []
    assert {int(t.rsplit("/", 1)[1]) for t in calls["train"]} == {0, 17, 42}
    for s in q.runs_for_host("macm1"):
        st = c.store.load(s)
        assert st["status"] == q.TRAINED and not st["eval_done"]
        assert st["host"] == "macm1"
    assert not any(c.store.path(s).exists() for s in q.runs_for_host("kxkm"))


def test_evaluation_refused_on_macm1(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), host="macm1")
    spec = q.runs_for_host("macm1")[0]
    st = c.store.load(spec)
    st.update(status=q.TRAINED, last_checkpoint=None)
    with pytest.raises(rc.GuardError, match="kxkm"):
        c.evaluate(spec, st)
    assert calls["eval"] == []


def test_options_reject_unknown_host(tmp_path):
    with pytest.raises(rc.GuardError):
        rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host="grosmac"))


def test_pin_records_host_and_refuses_other_host(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), host="kxkm")
    c.pin({})
    assert json.loads((c.dir / "campaign.json").read_text())["host"] == "kxkm"
    c2, _ = _campaign(tmp_path, lambda n, kw: _rec(), host="macm1")
    with pytest.raises(rc.GuardError, match="host"):
        c2.pin({})


def _sync_fixture(tmp_path):
    """macM1 campaign dir with its 30 runs trained (fake checkpoints)."""
    c, _ = _campaign(tmp_path / "mac", lambda n, kw: _rec(), host="macm1")
    assert c.run() == rc.EXIT_OK
    return c


def test_sync_stages_trained_macm1_runs_for_kxkm(tmp_path):
    mac = _sync_fixture(tmp_path)
    sent = []

    def fake_rsync(src, target, jump):
        sent.append((sorted(p.name for p in src.rglob("*") if p.is_file()),
                     target, jump))

    done = rc.sync_runs(mac.dir, "u@kxkm:/camp", jump="electron@es",
                        rsync_fn=fake_rsync)
    assert len(done) == 30 and all(r.host == "macm1" for r in done)
    assert all(mac.store.load(s)["synced"] for s in q.runs_for_host("macm1"))
    # per run: the run dir (checkpoint) first, then the status file
    assert any(f"ckpt_{TOTAL}.safetensors" in names for names, _, _ in sent)
    assert all(j == "electron@es" for _, _, j in sent)
    # idempotent: nothing left to send
    assert rc.sync_runs(mac.dir, "u@kxkm:/camp", jump="j", rsync_fn=fake_rsync) == []


def test_sync_skips_untrained_and_failed_rsync_stays_unsynced(tmp_path):
    c, _ = _campaign(tmp_path / "mac", lambda n, kw: _rec(), host="macm1")
    c.pin({})
    first = q.runs_for_host("macm1")[0]
    st = c.store.load(first)
    st["status"] = q.RUNNING
    c.store.save(st)

    def boom(src, target, jump):
        raise RuntimeError("ssh down")

    assert rc.sync_runs(c.dir, "u@h:/p", jump="j", rsync_fn=boom) == []
    assert not c.store.load(first)["synced"]


def test_sync_requires_a_jump_host(tmp_path, monkeypatch, capsys):
    argv = ["--campaign-dir", str(tmp_path), "--to", "u@h:/p"]
    seen = []
    monkeypatch.setattr(rc, "sync_runs",
                        lambda d, to, *, jump: seen.append(jump) or [])
    monkeypatch.delenv("N10C_JUMP", raising=False)
    with pytest.raises(SystemExit) as e:
        rc.sync_main(argv)
    assert e.value.code == 2 and "N10C_JUMP" in capsys.readouterr().err
    assert seen == []
    monkeypatch.setenv("N10C_JUMP", "u@env")
    assert rc.sync_main(argv) == rc.EXIT_OK
    assert rc.sync_main([*argv, "--jump", "u@cli"]) == rc.EXIT_OK
    assert seen == ["u@env", "u@cli"]


def test_kxkm_evaluates_synced_macm1_runs_but_never_trains_them(tmp_path):
    mac = _sync_fixture(tmp_path)
    kx, calls = _campaign(tmp_path / "kx", lambda n, kw: _rec(), host="kxkm")
    # simulate the sync landing on KXKM: status files + checkpoints
    for s in q.runs_for_host("macm1")[:3]:
        st = mac.store.load(s)
        rd = kx.run_dir(s)
        rd.mkdir(parents=True)
        (rd / st["last_checkpoint"]).write_text("x")
        kx.store.save(dict(st, synced_from="macm1", synced=False))
    assert kx.run() == rc.EXIT_AWAITING_SYNC
    trained = {int(t.rsplit("/", 1)[1]) for t in calls["train"]}
    assert trained == {73, 101, 131}  # never trains macM1 seeds
    assert len(calls["eval"]) == 30 + 3
    evaluated = [s for s in q.runs_for_host("macm1") if kx.store.load(s)["eval_done"]]
    assert len(evaluated) == 3  # the other 27 await sync


def test_entry_points_are_guarded_by_main_check():
    import pathlib
    import re

    root = pathlib.Path(rc.__file__).resolve().parents[1]
    bad = []
    for f in root.rglob("*.py"):
        src = f.read_text()
        if re.search(r"^def main\(", src, re.M) and \
                not re.search(r'^if __name__ == "__main__":', src, re.M):
            bad.append(str(f.relative_to(root)))
    assert bad == []


def test_main_requires_host_and_sync_needs_args(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(rc, "_default_train", lambda **kw: called.append(kw))
    assert rc.main(["--campaign-dir", str(tmp_path / "c")]) == rc.EXIT_GUARD
    assert called == []
    with pytest.raises(SystemExit):
        rc.main(["sync"])  # missing required args


def test_dry_run_with_host_lists_only_that_host(tmp_path, capsys):
    code = rc.main(["--campaign-dir", str(tmp_path / "c"), "--dry-run",
                    "--host", "macm1"])
    out = capsys.readouterr().out
    assert code == 0 and "30 runs" in out and "s73" not in out and "s0" in out


# ---- freeze-tag guards (mandatory tag; DOI optional metadata) ---------

TAG = "n10c-freeze-20261024"
DOI = "10.17605/OSF.IO/A1B2C"
REL = "experiments/procgen_multiagent_gtm_comm/manifest/stage2-manifest.md"
AMEND = guards.AMENDMENT_PATH


def amendment_text(tag=TAG, status=None):
    st = status or (f"**Status:** FROZEN by tag {tag} (stage 1 + stage 2 manifest); "
                    "OSF registration to follow")
    return f"# Amendment\n\n{st}\n**Amends:** x\n\nfinal text\n"


def _frozen_repo(tmp_path, *, status=None, annotated=True, msg_sha=None, tag=TAG,
                 tag_before_manifest=False, with_amendment=True, amend_status=None):
    """Repo with origin (bare), code commit, manifest commit, freeze tag."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    repo = tmp_path / "frepo"
    repo.mkdir()

    def g(*a, check=True):
        return subprocess.run(["git", "-C", str(repo), *a], check=check,
                              capture_output=True, text=True).stdout.strip()
    g("init", "-q")
    g("config", "user.email", "t@t")
    g("config", "user.name", "t")
    g("remote", "add", "origin", str(origin))
    (repo / "code.py").write_text("x = 1\n")
    if with_amendment:
        (repo / AMEND).parent.mkdir(parents=True)
        (repo / AMEND).write_text(amendment_text(tag, amend_status))
    g("add", ".")
    g("commit", "-q", "-m", "code")
    md = repo / "experiments" / "procgen_multiagent_gtm_comm" / "manifest"
    m = md / "stage2-manifest.md"
    text = f"# Manifest\n**{status or f'Status: FROZEN (tag {tag})'}**\n"
    sha = hashlib.sha256(text.encode()).hexdigest()
    msg = f"freeze\n\nmanifest: {REL}\nmanifest-sha256: {msg_sha or sha}"

    def tag_it():
        if annotated:
            g("tag", "-a", tag, "-m", msg)
        else:
            g("tag", tag)
        g("push", "-q", "origin", "HEAD:refs/heads/main", f"refs/tags/{tag}")
    if tag_before_manifest:
        tag_it()
    md.mkdir(parents=True)
    m.write_text(text)
    g("add", ".")
    g("commit", "-q", "-m", "manifest")
    if not tag_before_manifest:
        tag_it()
    return repo, m, sha, tag, g


SWH = "swh:1:rev:" + "ab" * 20


def _fkw(repo, m, sha, tag, **over):
    return dict(repo=repo, manifest=m, manifest_sha256=sha, manifest_doi=None,
                expect_commit=None, freeze_tag=tag, swhid=SWH) | over


def _probs(kw):
    return rc.guard_problems(**kw)


def test_freeze_tag_mode_passes(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    assert _probs(_fkw(repo, m, sha, tag)) == []
    # manifest path / sha / commit are all optional hints
    assert _probs(_fkw(repo, None, None, tag)) == []


def test_freeze_tag_passes_with_docs_only_descendant(tmp_path):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs" / "n.md").write_text("n")
    g("add", ".")
    g("commit", "-q", "-m", "docs")
    assert _probs(_fkw(repo, m, sha, tag)) == []
    (repo / "code.py").write_text("x = 2\n")
    g("commit", "-q", "-am", "code2")
    assert any("code changed" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_freeze_tag_is_mandatory_doi_alone_never_enough(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    kw = _fkw(repo, m, sha, None, manifest_doi=DOI)
    assert any("freeze-tag" in p and "mandatory" in p for p in _probs(kw))
    assert not any("DOI" in p and "missing" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_doi_is_optional_supplementary_metadata(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    assert _probs(_fkw(repo, m, sha, tag, manifest_doi=None)) == []
    assert _probs(_fkw(repo, m, sha, tag, manifest_doi=DOI)) == []  # no conflict
    assert any("DOI" in p for p in _probs(_fkw(repo, m, sha, tag, manifest_doi="x")))
    assert rc.normalize_doi("https://doi.org/" + DOI) == DOI
    for bad in ("10.17605/OSF.IO/XXXXX", "10.17605/OSF.IO/AAAAA", "not-a-doi", ""):
        assert rc.normalize_doi(bad) is None


@pytest.mark.parametrize("name", ["n10c-freeze-t", "freeze-20261024", "n10c-freeze-2026",
                                  "n10c-freeze-20261340", "n10c-freeze-20261024-b",
                                  "N10C-freeze-20261024"])
def test_tag_name_must_follow_the_registered_convention(tmp_path, name):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    assert any("freeze tag name" in p for p in _probs(_fkw(repo, m, sha, name)))
    assert not guards.valid_tag_name(name)
    assert guards.valid_tag_name("n10c-freeze-20261024")


def test_swhid_required_and_format_checked(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    assert any("swhid" in p for p in _probs(_fkw(repo, m, sha, tag, swhid=None)))
    for bad in ("not-a-swhid", "swh:1:cnt:" + "ab" * 20, "swh:1:rev:" + "ab" * 19,
                "swh:1:rev:" + "AB" * 20, "swh:2:rev:" + "ab" * 20):
        assert any("swhid" in p for p in _probs(_fkw(repo, m, sha, tag, swhid=bad)))
    for ok in ("swh:1:rev:" + "ab" * 20, "swh:1:snp:" + "01" * 20,
               "swh:1:dir:" + "ab" * 20 + ";origin=https://github.com/x/y"):
        assert _probs(_fkw(repo, m, sha, tag, swhid=ok)) == []


def test_freeze_tag_negatives(tmp_path):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    kw = _fkw(repo, m, sha, tag)
    assert any("does not exist" in p for p in _probs({**kw, "freeze_tag": "n10c-freeze-20250101"}))
    assert any("SHA-256 mismatch" in p for p in _probs({**kw, "manifest_sha256": "0" * 64}))
    assert any("tag commit" in p for p in _probs({**kw, "expect_commit": "1" * 40}))
    assert _probs({**kw, "expect_commit": g("rev-parse", "HEAD")}) == []
    (repo / "dirty.txt").write_text("d")
    assert any("dirty" in p for p in _probs(kw))


def test_freeze_lightweight_tag_refused(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, annotated=False)
    assert any("lightweight" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_freeze_tag_message_sha_mismatch_refused(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, msg_sha="a" * 64)
    assert any("tag message" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_manifest_absent_from_the_tagged_tree_refused(tmp_path):
    # tag created BEFORE the manifest commit: a later commit supplies the file
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, tag_before_manifest=True)
    assert m.exists()
    probs = _probs(_fkw(repo, m, sha, tag))
    assert any("not in the tagged commit" in p for p in probs)


def test_amendment_absent_from_the_tagged_tree_refused(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, with_amendment=False)
    assert any("amendment" in p for p in _probs(_fkw(repo, m, sha, tag)))


@pytest.mark.parametrize("status", [
    "**Status:** DRAFT — not yet frozen or registered (committed by a frozen git tag)",
    "**Status:** FROZEN by tag n10c-freeze-20250101 (stage 1 + stage 2 manifest)",
    "**Status:** DRAFT FROZEN by tag n10c-freeze-20261024",
    "**Status:** registered on OSF",
])
def test_draft_or_wrong_tag_amendment_status_refused(tmp_path, status):
    # frozen manifest + non-final amendment status at the tag
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, amend_status=status)
    assert any("amendment" in p and "Status" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_final_amendment_status_accepted(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    assert _probs(_fkw(repo, m, sha, tag)) == []


def test_docs_commit_cannot_alter_the_tagged_documents(tmp_path):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    (repo / AMEND).write_text(amendment_text() + "changed after the tag\n")
    g("commit", "-q", "-am", "docs: edit amendment")
    assert any("amendment differs" in p for p in _probs(_fkw(repo, m, sha, tag)))
    g("checkout", "-q", "HEAD~1", "--", AMEND)
    g("commit", "-q", "-am", "docs: restore")
    assert _probs(_fkw(repo, m, sha, tag)) == []
    m.write_text(m.read_text() + "edited\n")
    g("commit", "-q", "-am", "manifest: edit")
    assert any("manifest differs" in p for p in _probs(_fkw(repo, m, sha, tag)))


def test_manifest_path_must_be_the_tagged_one(tmp_path):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    other = m.with_name("other.md")
    other.write_bytes(m.read_bytes())
    g("add", ".")
    g("commit", "-q", "-m", "manifest: copy")
    assert any("tagged manifest path" in p for p in _probs(_fkw(repo, other, sha, tag)))


def test_freeze_manifest_status_must_name_the_tag(tmp_path):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, status="Status: FROZEN (tag other)")
    assert any("FROZEN" in p for p in _probs(_fkw(repo, m, sha, tag)))
    repo2, m2, sha2, tag2, _ = _frozen_repo(tmp_path / "d", status="Status: DRAFT")
    assert any("DRAFT" in p for p in _probs(_fkw(repo2, m2, sha2, tag2)))


def test_context_is_only_issued_by_the_guards(tmp_path):
    with pytest.raises(rc.GuardError):
        guards.RegistrationContext(
            tag=TAG, commit="0" * 40, swhid=SWH, manifest_path=REL,
            manifest_sha256="0" * 64, amendment_sha256="0" * 64)
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    ctx = guards.issue_context(**_fkw(repo, m, sha, tag),
                               push_time_fn=lambda r, t: "2026-10-24T10:00:00Z")
    pins = ctx.pins()
    assert pins["freeze_tag"] == tag and pins["swhid"] == SWH
    assert pins["freeze_commit"] == g("rev-parse", "refs/tags/" + tag + "^{commit}")
    assert pins["manifest_sha256"] == sha and pins["tag_push_time"] == "2026-10-24T10:00:00Z"
    assert pins["amendment_sha256"] == hashlib.sha256(
        (repo / AMEND).read_bytes()).hexdigest()
    assert pins["tag_push_time_note"] is None
    # push time not obtainable: the record says where to take it from
    ctx2 = guards.issue_context(**_fkw(repo, m, sha, tag), push_time_fn=lambda r, t: None)
    assert ctx2.tag_push_time is None and "GitHub" in ctx2.tag_push_time_note
    with pytest.raises(rc.GuardError):
        guards.issue_context(**_fkw(repo, m, sha, tag, swhid=None))


def test_github_push_time_from_events(tmp_path):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    g("remote", "set-url", "origin", "git@github.com:hypneum-lab/nerve-wml.git")
    events = [{"type": "PushEvent", "payload": {"ref": "refs/heads/x"}, "created_at": "A"},
              {"type": "PushEvent", "payload": {"ref": f"refs/tags/{tag}"},
               "created_at": "2026-10-24T09:00:00Z"}]
    calls = []

    def fake(cmd, **k):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps(events), stderr="")

    assert guards.github_push_time(repo, tag, run=fake) == "2026-10-24T09:00:00Z"
    assert "repos/hypneum-lab/nerve-wml/events" in calls[0][2]
    assert guards.github_push_time(repo, "n10c-freeze-20250101", run=fake) is None
    boom = SimpleNamespace(returncode=1, stdout="", stderr="no gh")
    assert guards.github_push_time(repo, tag, run=lambda *a, **k: boom) is None
    g("remote", "set-url", "origin", str(tmp_path / "origin.git"))
    assert guards.github_push_time(repo, tag, run=fake) is None  # not GitHub


@pytest.mark.parametrize("variant", ["missing", "lightweight", "sha", "dirty", "noswhid"])
def test_main_freeze_negatives_call_nothing(tmp_path, monkeypatch, variant):
    kw = {"annotated": variant != "lightweight",
          "msg_sha": "b" * 64 if variant == "sha" else None}
    repo, m, sha, tag, _ = _frozen_repo(tmp_path, **kw)
    if variant == "dirty":
        (repo / "x.txt").write_text("x")
    called = []
    monkeypatch.setattr(rc, "REPO", repo)
    monkeypatch.setattr(rc, "_default_train", lambda **k: called.append("t"))
    monkeypatch.setattr(rc, "_default_eval", lambda *a, **k: called.append("e"))
    argv = ["--campaign-dir", str(tmp_path / "c"), "--host", "kxkm",
            "--manifest", str(m), "--manifest-sha256", sha,
            "--freeze-tag", "n10c-freeze-20250101" if variant == "missing" else tag]
    if variant != "noswhid":
        argv += ["--swhid", SWH]
    assert rc.main(argv) == rc.EXIT_GUARD
    assert called == [] and not (tmp_path / "c").exists()


def test_main_without_tag_refuses_even_with_a_valid_doi(tmp_path, monkeypatch):
    repo, m, sha, tag, _ = _frozen_repo(tmp_path)
    called = []
    monkeypatch.setattr(rc, "REPO", repo)
    monkeypatch.setattr(rc.Campaign, "run", lambda self: called.append(1) or 0)
    argv = ["--campaign-dir", str(tmp_path / "c"), "--host", "kxkm",
            "--manifest", str(m), "--manifest-sha256", sha,
            "--manifest-doi", DOI, "--swhid", SWH]
    assert rc.main(argv) == rc.EXIT_GUARD and called == []


def test_main_freeze_mode_pins_tag_commit_swhid_and_push_time_record(tmp_path, monkeypatch):
    repo, m, sha, tag, g = _frozen_repo(tmp_path)
    called = []
    monkeypatch.setattr(rc, "REPO", repo)
    monkeypatch.setattr(rc.Campaign, "run", lambda self: called.append(1) or 0)
    argv = ["--campaign-dir", str(tmp_path / "c"), "--host", "macm1",
            "--manifest", str(m), "--manifest-sha256", sha,
            "--freeze-tag", tag, "--swhid", SWH]
    assert rc.main(argv) == 0 and called == [1]
    meta = json.loads((tmp_path / "c" / "campaign.json").read_text())
    assert meta["freeze_tag"] == tag and meta["swhid"] == SWH
    assert meta["freeze_commit"] == g("rev-parse", "HEAD") and meta["host"] == "macm1"
    assert meta["manifest_sha256"] == sha and meta["manifest_doi"] is None
    assert len(meta["amendment_sha256"]) == 64
    assert meta["tag_push_time"] is None and "GitHub" in meta["tag_push_time_note"]
    assert rc.main(argv[:-1] + ["not-a-swhid"]) == rc.EXIT_GUARD
    # a restart may add the DOI / push time later, but never change the tag
    assert rc.main(argv + ["--manifest-doi", DOI]) == 0
    meta = json.loads((tmp_path / "c" / "campaign.json").read_text())
    assert meta["manifest_doi"] == DOI


# ---- execution boundary of the campaign -------------------------------

def test_registered_campaign_needs_a_registration_context(tmp_path):
    with pytest.raises(rc.GuardError, match="RegistrationContext"):
        rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host="kxkm"))


def test_trial_is_limited_to_the_development_budget(tmp_path):
    with pytest.raises(rc.GuardError, match="trial"):
        rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host="kxkm", trial=True,
                               total_pair_steps=2_000_000))
    rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host="kxkm", trial=True,
                           total_pair_steps=1_000_000))


def test_run_pins_the_provenance_of_the_context_never_an_empty_dict(tmp_path):
    ctx = guards.make_context_for_tests(swhid=SWH, tag=TAG)
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), registration=ctx)
    c.run()
    meta = json.loads((c.dir / "campaign.json").read_text())
    assert meta["freeze_tag"] == TAG and meta["swhid"] == SWH
    assert meta["amendment_sha256"] and meta["manifest_sha256"]


def test_default_functions_carry_the_registration_context(tmp_path):
    ctx = guards.make_context_for_tests()
    c = rc.Campaign(rc.Options(campaign_dir=tmp_path / "c", host="kxkm",
                               registration=ctx))
    for fn in (c.train_fn, c.eval_fn, c.cross_fn):
        assert fn.keywords["registration"] is ctx


# ---- per-host registered implementation settings (single source) ------

def test_host_settings_are_the_registered_values():
    from experiments.procgen_multiagent_gtm_comm.harness import codes

    assert codes.HOST_SETTINGS == {
        "kxkm": {"micro_batch_pairs": 512, "clear_cache": True, "n_workers": 8},
        "macm1": {"micro_batch_pairs": None, "clear_cache": False, "n_workers": 1},
    }
    assert set(codes.HOST_SETTINGS) == set(codes.HOSTS)


@pytest.mark.parametrize("host", ["kxkm", "macm1"])
def test_train_run_receives_exactly_the_host_settings(tmp_path, host):
    from experiments.procgen_multiagent_gtm_comm.harness import codes

    seen = []

    def train(n, kw):
        seen.append({k: kw[k] for k in ("micro_batch_pairs", "clear_cache", "n_workers")})
        assert not ({"micro_batch_pairs", "clear_cache", "n_workers"} - set(kw))
        return _rec()

    c, calls = _campaign(tmp_path, train, host=host)
    assert c.run() == (rc.EXIT_OK if host == "macm1" else rc.EXIT_AWAITING_SYNC)
    assert len(seen) == 30
    assert all(s == codes.HOST_SETTINGS[host] for s in seen)


def test_host_settings_recorded_in_status_file(tmp_path):
    from experiments.procgen_multiagent_gtm_comm.harness import codes

    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), host="kxkm")
    assert c.run() == rc.EXIT_AWAITING_SYNC
    for s in KX:
        assert c.store.load(s)["train_settings"] == codes.HOST_SETTINGS["kxkm"]


@pytest.mark.parametrize("key", ["micro_batch_pairs", "clear_cache", "n_workers"])
def test_registered_run_refuses_setting_override(tmp_path, key):
    called = []
    with pytest.raises(rc.GuardError, match=key):
        c, _ = _campaign(tmp_path, lambda n, kw: called.append(1) or _rec(),
                         train_kwargs={key: 3})
        c.run()
    assert called == []


def test_trial_run_may_override_settings(tmp_path):
    seen = []
    c, _ = _campaign(tmp_path, lambda n, kw: seen.append(kw["n_workers"]) or _rec(),
                     trial=True, train_kwargs={"n_workers": 2})
    c.run()
    assert set(seen) == {2}


def test_campaign_and_manifest_agree_on_host_settings():
    pytest.importorskip("mlx.core")  # manifest.py needs MLX; harness venv only
    from experiments.procgen_multiagent_gtm_comm.harness import codes, manifest

    assert set(manifest.HOST_TRAIN_SETTINGS) == set(codes.HOST_SETTINGS)
    for host, st in codes.HOST_SETTINGS.items():
        m = manifest.HOST_TRAIN_SETTINGS[host]
        assert m["n_workers"] == str(st["n_workers"])
        assert m["clear_cache"] == ("on" if st["clear_cache"] else "off")
        mb = st["micro_batch_pairs"]
        assert m["micro_batch_pairs"] == ("none (full minibatch)" if mb is None else str(mb))


# ---- cross-seed cross-play probe in the campaign (KXKM only) ----------

def _full_kx(tmp_path, **kw):
    """KXKM campaign whose 30 macM1 runs were synced in (trained, ckpts)."""
    mac = _sync_fixture(tmp_path)
    kx, calls = _campaign(tmp_path / "kx", lambda n, k: _rec(), host="kxkm", **kw)
    for s in q.runs_for_host("macm1"):
        st = mac.store.load(s)
        rd = kx.run_dir(s)
        rd.mkdir(parents=True)
        (rd / st["last_checkpoint"]).write_text("x")
        kx.store.save(dict(st, synced_from="macm1", synced=False))
    return kx, calls


def test_cross_probe_runs_for_every_complete_cell_in_fixed_pairing(tmp_path):
    pytest.importorskip("mlx.core")  # evaluate.py needs MLX; harness venv only
    from experiments.procgen_multiagent_gtm_comm.harness.evaluate import cross_pairs

    kx, calls = _full_kx(tmp_path)
    assert kx.run() == rc.EXIT_OK
    assert len(calls["eval"]) == 60
    # 10 cells (6 registered + 4 closed arms) x 6 seed pairs
    assert len(calls["cross"]) == 60
    cells = {(a, c) for _, _, a, c, _, _ in calls["cross"]}
    assert len(cells) == 10
    for arm, cond in cells:
        got = [(s0, s1) for _, _, a, c, s0, s1 in calls["cross"] if (a, c) == (arm, cond)]
        assert got == cross_pairs()
    # role 0 / role 1 checkpoints come from their own seed's run directory
    ck0, ck1, arm, cond, s0, s1 = calls["cross"][0]
    run0 = q.RunSpec(arm, s0, cond).run_id
    run1 = q.RunSpec(arm, s1, cond).run_id
    assert ck0.parent.name == run0 and ck1.parent.name == run1


def test_cross_probe_waits_until_every_seed_of_the_cell_is_evaluated(tmp_path):
    kx, calls = _campaign(tmp_path, lambda n, k: _rec(), host="kxkm")
    assert kx.run() == rc.EXIT_AWAITING_SYNC  # macM1 seeds never synced
    assert calls["cross"] == []


def test_cross_probe_partial_cell_is_skipped(tmp_path):
    kx, calls = _full_kx(tmp_path)
    victim = q.RunSpec("gtm", 0, "registered")
    kx.store.path(victim).unlink()  # one macM1 run not synced
    assert kx.run() == rc.EXIT_AWAITING_SYNC
    cells = {(a, c) for _, _, a, c, _, _ in calls["cross"]}
    assert ("gtm", "registered") not in cells and len(cells) == 9


def test_cross_probe_never_runs_on_macm1(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, k: _rec(), host="macm1")
    assert c.run() == rc.EXIT_OK
    assert calls["cross"] == []
    with pytest.raises(rc.GuardError, match="kxkm"):
        c.cross_pass()


def test_cross_probe_recorded_and_resumable(tmp_path):
    kx, calls = _full_kx(tmp_path)
    assert kx.run() == rc.EXIT_OK
    f = kx.dir / "cross_status" / "registered-gtm.json"
    st = json.loads(f.read_text())
    assert st["done"] is True and len(st["pairs"]) == 6
    assert st["pairs"]["0-17"]["done"] and st["pairs"]["0-17"]["R_cross"] == 0.25
    assert st["pairs"]["131-0"]["seed_role1"] == 0
    rec = json.loads((kx.dir / "cross" / "registered-gtm-s0-s17.json").read_text())
    assert rec["seed_role0"] == 0 and rec["seed_role1"] == 17
    # a restart repeats nothing
    n = len(calls["cross"])
    kx2, calls2 = _campaign(tmp_path / "kx", lambda n, k: _rec(), host="kxkm")
    kx2.dir = kx.dir
    kx2.store = kx.store
    kx2.cross_store = type(kx.cross_store)(kx.dir / "cross_status")
    assert kx2.run() == rc.EXIT_OK and calls2["cross"] == [] and n == 60


def test_cross_probe_failure_retried_then_flagged_and_done_pairs_kept(tmp_path):
    attempts = []

    def flaky(ckpt0, ckpt1, arm, cond, seed0, seed1):
        if (arm, cond, seed0) == ("gtm", "registered", 42):
            attempts.append(1)
            raise RuntimeError("boom")
        return _Cross(ckpt0, ckpt1, arm, cond, seed0, seed1)

    kx, calls = _full_kx(tmp_path, cross_fn=flaky)
    assert kx.run() == rc.EXIT_PROBLEMS
    assert len(attempts) == q.MAX_EVAL_ATTEMPTS
    st = json.loads((kx.dir / "cross_status" / "registered-gtm.json").read_text())
    assert st["done"] is False
    assert st["pairs"]["42-73"]["failures"] == q.MAX_EVAL_ATTEMPTS
    assert st["pairs"]["42-73"]["done"] is False
    assert all(p["done"] for k, p in st["pairs"].items() if k != "42-73")


def test_cross_probe_untrained_checkpoint_passed_as_none(tmp_path):
    kx, calls = _full_kx(tmp_path)
    victim = q.RunSpec("dial", 101, "closed")
    kx.pin({})
    st = kx.store.load(victim)  # kxkm run: training failure, no finite checkpoint
    st.update(status=q.TRAINING_FAILURE, last_checkpoint=None, eval_done=True,
              archived=True)
    kx.store.save(st)
    kx.run()
    hits = [c for c in calls["cross"] if c[2:4] == ("dial", "closed")]
    by = {(c[4], c[5]): c for c in hits}
    assert by[(101, 131)][0] is None and by[(101, 131)][1] is not None
    assert by[(73, 101)][1] is None
    rec = json.loads((kx.dir / "cross" / "closed-dial-s101-s131.json").read_text())
    assert rec["untrained"] is True


# ---- archive: macM1 pushes, KXKM is pulled by electron-server ----------

def test_kxkm_without_push_target_marks_archive_via_pull(tmp_path):
    got = []
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), host="kxkm",
                     archive=lambda *a: got.append(a))
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert got == []  # nothing pushed from KXKM
    for s in KX:
        st = c.store.load(s)
        assert st["archive_via"] == "pull" and st["archived"] is False
        assert not q.needs_archive(st)  # a missing push is not a failure


def test_macm1_never_archives_before_kxkm_evaluation(tmp_path):
    # macM1 runs are evaluated (hence archived) from the KXKM copy, which the
    # electron-server pull covers; macM1 itself has nothing to push.
    got = []
    c, _ = _campaign(tmp_path, lambda n, kw: _rec(), host="macm1",
                     archive=lambda *a: got.append(a), archive_to="u@h:/p")
    assert c.run() == rc.EXIT_OK
    assert got == []
    assert "archive_via" not in c.store.load(q.runs_for_host("macm1")[0])


def _pull_fixture(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    (src / "status").mkdir(parents=True)
    for rid, done in (("registered-gtm-s73", True), ("registered-mlp-s73", False)):
        (src / "runs" / rid).mkdir(parents=True)
        (src / "runs" / rid / "run.json").write_text("{}")
        (src / "runs" / rid / "eval.json").write_text("{}")
        (src / "runs" / rid / "ckpt_64.safetensors").write_text("x")
        (src / "runs" / rid / "ckpt_32.safetensors").write_text("y")
        (src / "status" / f"{rid}.json").write_text(json.dumps(
            {"run_id": rid, "eval_done": done, "last_checkpoint": "ckpt_64.safetensors"}))
    (src / "cross").mkdir()
    (src / "cross" / "registered-gtm-s73-s101.json").write_text("{}")
    return src, dest


def _pull(src, dest):
    import os
    import pathlib
    script = pathlib.Path(rc.__file__).parent / "pull_archive.sh"
    env = dict(os.environ, KXKM_SRC=str(src), DEST=str(dest), LOG=str(dest / "pull.log"))
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)


def test_pull_archive_copies_completed_runs_only_and_is_idempotent(tmp_path):
    src, dest = _pull_fixture(tmp_path)
    r = _pull(src, dest)
    assert r.returncode == 0, r.stderr
    d = dest / "registered-gtm-s73"
    assert (d / "run.json").exists() and (d / "eval.json").exists()
    assert (d / "ckpt_64.safetensors").exists()
    assert not (d / "ckpt_32.safetensors").exists()  # last checkpoint only
    assert not (dest / "registered-mlp-s73").exists()  # not evaluated yet
    assert (dest / "cross" / "registered-gtm-s73-s101.json").exists()
    assert (dest / "pull.log").read_text().strip()
    assert _pull(src, dest).returncode == 0  # idempotent


# ---- archive: status-selected checkpoint, digests, provenance (item 9) ----

def _exhausted_campaign(tmp_path):
    """First KXKM run exhausted; its checkpoint lives in <run>.failed-N/."""
    made = {"n": 0}

    def t(n, kw):
        made["n"] += 1
        if _is_first(kw):
            if made["n"] > 1:  # later attempts leave no checkpoint
                for f in kw["out_dir"].glob("ckpt_*"):
                    f.unlink()
            raise OSError("disk")
        return _rec()
    c, calls = _campaign(tmp_path, t)
    c.pin({"freeze_tag": TAG})
    c.run()
    return c, calls


def test_status_records_checkpoint_digest(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec())
    c.run()
    st = c.store.load(SECOND)
    ck = c.run_dir(SECOND) / st["last_checkpoint"]
    assert st["last_checkpoint_sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()


def test_archive_files_include_the_status_selected_failed_dir_checkpoint(tmp_path):
    c, _ = _exhausted_campaign(tmp_path)
    st = c.store.load(FIRST)
    assert st["last_checkpoint"].startswith("../") and ".failed-" in st["last_checkpoint"]
    files = rc.archive_files(c.run_dir(FIRST), st["last_checkpoint"])
    sel = rc.resolve_checkpoint(c.run_dir(FIRST), st["last_checkpoint"])
    assert sel in files and sel.parent.name.endswith(".failed-1")
    assert rc.archive_name(c.run_dir(FIRST), sel) == f"failed-1__{sel.name}"
    assert st["last_checkpoint_sha256"] == hashlib.sha256(sel.read_bytes()).hexdigest()


def test_missing_status_selected_checkpoint_is_an_archive_failure_not_silent(tmp_path):
    c, _ = _campaign(tmp_path, lambda n, kw: _rec())
    c.pin({})
    st = c.store.load(FIRST)
    st.update(status=q.DONE, eval_done=True, last_checkpoint="../gone.failed-1/ckpt_1.safetensors")
    c.store.save(st)
    with pytest.raises(FileNotFoundError):
        rc.archive_files(c.run_dir(FIRST), st["last_checkpoint"])
    got = []
    c.archive_fn = lambda *a: got.append(a)
    c.o.archive_to = "u@h:/p"
    c.archive(FIRST, st)
    assert got == [] and not c.store.load(FIRST)["archived"]


def _run_rsync_archive(c, spec, commands, stage_log, fail_verify=False):
    def runner(cmd, **kw):
        commands.append((cmd, kw))
        if cmd[0] == "rsync" and cmd[-1].endswith(f"{spec.run_id}/"):
            stage = cmd[-2].rstrip("/")
            sd = pathlib.Path(stage)
            stage_log.update({p.name: p.resolve() for p in sd.iterdir()})
            stage_log["PROV"] = json.loads((sd / "PROVENANCE.json").read_text())
        rc_ = 1 if (fail_verify and cmd[0] == "ssh") else 0
        return SimpleNamespace(returncode=rc_, stdout="", stderr="bad")

    st = c.store.load(spec)
    files = rc.archive_files(c.run_dir(spec), st["last_checkpoint"])
    rc.rsync_archive(c.run_dir(spec), files, "u@h:/arch", spec.run_id, runner=runner)


def test_rsync_archive_transfers_status_checkpoint_with_digest_and_provenance(tmp_path):
    c, _ = _exhausted_campaign(tmp_path)
    cmds, stage = [], {}
    _run_rsync_archive(c, FIRST, cmds, stage)
    sel = rc.resolve_checkpoint(c.run_dir(FIRST), c.store.load(FIRST)["last_checkpoint"])
    assert stage[f"failed-1__{sel.name}"] == sel  # staged under the provenance name
    prov = stage["PROV"]
    assert prov["status_last_checkpoint"].startswith("../")
    assert prov["files"][f"failed-1__{sel.name}"]["sha256"] == hashlib.sha256(
        sel.read_bytes()).hexdigest()
    assert prov["freeze"]["freeze_tag"] == TAG and prov["status"] == q.TRAINING_FAILURE
    assert "--checksum" in cmds[0][0] and cmds[0][0][-1] == f"u@h:/arch/{FIRST.run_id}/"
    # remote digest verification, then campaign.json + attempts.jsonl
    assert cmds[1][0][0] == "ssh" and "sha256sum -c" in cmds[1][0][-1]
    assert f"{prov['recorded_checkpoint_sha256']}  failed-1__{sel.name}" in cmds[1][1]["input"]
    assert cmds[2][0][0] == "rsync" and cmds[2][0][-1] == "u@h:/arch/_campaign/"
    sent = [p.rsplit("/", 1)[-1] for p in cmds[2][0] if p.endswith((".json", ".jsonl"))]
    assert sorted(sent) == ["attempts.jsonl", "campaign.json"]


def test_rsync_archive_fails_on_remote_digest_mismatch(tmp_path):
    c, _ = _exhausted_campaign(tmp_path)
    with pytest.raises(RuntimeError, match="verification"):
        _run_rsync_archive(c, FIRST, [], {}, fail_verify=True)


def test_rsync_archive_refuses_checkpoint_changed_since_training(tmp_path):
    c, _ = _exhausted_campaign(tmp_path)
    sel = rc.resolve_checkpoint(c.run_dir(FIRST), c.store.load(FIRST)["last_checkpoint"])
    sel.write_text("corrupted")
    with pytest.raises(RuntimeError, match="differs"):
        _run_rsync_archive(c, FIRST, [], {})


def test_evaluation_verifies_the_checkpoint_digest(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec())
    c.pin({})
    spec = FIRST
    c.train(spec, c.store.load(spec))
    st = c.store.load(spec)
    (c.run_dir(spec) / st["last_checkpoint"]).write_text("tampered")
    c.evaluate(spec, st)
    assert calls["eval"] == [] and c.store.load(spec)["eval_failures"] == 1
    assert not c.store.load(spec)["eval_done"]


def test_pull_archive_resolves_failed_dir_checkpoint_and_verifies_digest(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    rid = "registered-gtm-s73"
    (src / "status").mkdir(parents=True)
    (src / "runs" / rid).mkdir(parents=True)
    fd = src / "runs" / f"{rid}.failed-2"
    fd.mkdir()
    (fd / "ckpt_5.safetensors").write_text("weights")
    (src / "runs" / rid / "run.json").write_text("{}")
    (src / "runs" / rid / "eval.json").write_text("{}")
    sha = hashlib.sha256(b"weights").hexdigest()
    st = {"run_id": rid, "eval_done": True, "status": "training_failure",
          "last_checkpoint": f"../{rid}.failed-2/ckpt_5.safetensors",
          "last_checkpoint_sha256": sha}
    (src / "status" / f"{rid}.json").write_text(json.dumps(st))
    (src / "campaign.json").write_text('{"freeze_tag": "t"}')
    (src / "attempts.jsonl").write_text("{}\n")
    r = _pull(src, dest)
    assert r.returncode == 0, r.stdout + r.stderr
    d = dest / rid
    assert (d / "failed-2__ckpt_5.safetensors").read_text() == "weights"
    prov = json.loads((d / "PROVENANCE.json").read_text())
    assert prov["sha256"] == sha and prov["status_last_checkpoint"] == st["last_checkpoint"]
    assert (dest / "_campaign" / "campaign.json").exists()
    assert (dest / "_campaign" / "attempts.jsonl").exists()
    assert not list(d.glob(".fetch-*"))
    # a corrupted source copy is refused: nothing stored, non-zero exit
    (fd / "ckpt_5.safetensors").write_text("garbage")
    (d / "failed-2__ckpt_5.safetensors").unlink()
    r2 = _pull(src, dest)
    assert r2.returncode != 0 and "SHA-256" in (dest / "pull.log").read_text()
    assert not (d / "failed-2__ckpt_5.safetensors").exists()


def test_pull_archive_missing_checkpoint_is_reported_not_pulled(tmp_path):
    src, dest = _pull_fixture(tmp_path)
    (src / "runs" / "registered-gtm-s73" / "ckpt_64.safetensors").unlink()
    r = _pull(src, dest)
    assert r.returncode != 0
    assert "could not fetch" in (dest / "pull.log").read_text()
    assert "pulled registered-gtm-s73" not in (dest / "pull.log").read_text()


def test_pull_archive_does_not_self_copy_status_files(tmp_path):
    src, dest = _pull_fixture(tmp_path)
    assert "cp -f" not in (pathlib.Path(rc.__file__).parent
                           / "pull_archive.sh").read_text()
    assert _pull(src, dest).returncode == 0


# ---- freeze_prepare: deterministic freeze commit (round 2) -------------

def test_freeze_prepare_rewrites_status_lines_on_a_temp_copy(tmp_path):
    from experiments.procgen_multiagent_gtm_comm.campaign import freeze_prepare as fp

    repo, m, sha, tag, g = _frozen_repo(tmp_path, amend_status="**Status:** DRAFT — not yet")
    new_tag = "n10c-freeze-20261101"

    def fake_manifest(out, t):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# M\n**Status: FROZEN (tag {t})**\n")

    res = fp.prepare(repo, new_tag, "stage2-manifest-frozen.md", write_manifest=fake_manifest)
    amend = (repo / AMEND).read_text()
    assert (f"**Status:** FROZEN by tag {new_tag} (stage 1 + stage 2 manifest); "
            "OSF registration to follow") in amend
    assert "DRAFT" not in amend and amend.count("**Status:**") == 1
    assert guards.amendment_status_problem(amend, new_tag) is None
    out = repo / res["manifest"]
    assert res["manifest_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert f"manifest: {res['manifest']}" in res["tag_message"]
    # deterministic: a second run changes nothing
    again = fp.prepare(repo, new_tag, "stage2-manifest-frozen.md", write_manifest=fake_manifest)
    assert again == res
    # the prepared tree passes the guards once committed and tagged
    g("add", ".")
    g("commit", "-q", "-m", "freeze")
    g("tag", "-a", new_tag, "-m", res["tag_message"])
    g("push", "-q", "origin", f"refs/tags/{new_tag}")
    kw = _fkw(repo, repo / res["manifest"], res["manifest_sha256"], new_tag)
    assert _probs(kw) == []


def test_freeze_prepare_refuses_bad_inputs(tmp_path):
    from experiments.procgen_multiagent_gtm_comm.campaign import freeze_prepare as fp

    with pytest.raises(ValueError):
        fp.rewrite_amendment_status("**Status:** DRAFT\n", "bad-tag")
    with pytest.raises(ValueError):
        fp.rewrite_amendment_status("no status here\n", TAG)
    with pytest.raises(ValueError):
        fp.rewrite_amendment_status("**Status:** a\n**Status:** b\n", TAG)
    repo, *_ = _frozen_repo(tmp_path)
    with pytest.raises(ValueError, match="DRAFT"):
        fp.prepare(repo, TAG, "stage2-manifest-DRAFT.md")
    with pytest.raises(ValueError, match="not a valid frozen"):
        fp.prepare(repo, TAG, "x.md", write_manifest=lambda o, t: o.write_text("Status: DRAFT"))


# ---- completion = 60 evaluations + 10 cross-play cells (round 2) --------

def test_cross_pass_is_false_when_no_cell_is_ready(tmp_path):
    kx, calls = _campaign(tmp_path, lambda n, k: _rec(), host="kxkm")
    assert kx.cross_pass() is False  # Codex: used to return True
    assert set(kx.cross_summary.values()) == {"awaiting_sync"}
    assert len(kx.cross_summary) == 10 and calls["cross"] == []


def test_awaiting_sync_is_not_complete_and_is_reported(tmp_path):
    events = []
    kx, calls = _campaign(tmp_path, lambda n, k: _rec(), host="kxkm")
    kx.log = events.append
    assert kx.run() == rc.EXIT_AWAITING_SYNC != rc.EXIT_OK
    last = json.loads(events[-1])
    assert last["state"] == "finished" and last["evaluations_required"] == 60
    assert last["evaluations_done"] == 30 and len(last["awaiting_sync"]) == 30
    assert last["cross_cells_done"] == 0 and last["cross_cells_required"] == 10


def test_complete_requires_all_60_evaluations_and_10_cells(tmp_path):
    events = []
    kx, calls = _full_kx(tmp_path)
    kx.log = events.append
    assert kx.run() == rc.EXIT_OK
    last = json.loads(events[-1])
    assert last["state"] == "complete" and last["evaluations_done"] == 60
    assert last["cross_cells_done"] == 10 and last["awaiting_sync"] == []
    assert kx.cross_pass() is True


def test_exhausted_macm1_evaluation_makes_the_campaign_fail_not_succeed(tmp_path):
    # Codex: a synced macM1 evaluation exhausting its retries left cross-play
    # incomplete while KXKM returned success
    def bad_eval(ckpt, arm, cond, seed):
        if (arm, cond, seed) == ("gtm", "registered", 0):
            raise RuntimeError("eval boom")
        return _Eval()

    kx, calls = _full_kx(tmp_path, eval_fn=bad_eval)
    assert kx.run() == rc.EXIT_PROBLEMS
    assert kx.cross_summary["registered-gtm"] in ("unresolved", "pending_eval")
    assert kx.cross_pass() is False
    assert not any(a == "gtm" and c == "registered" for _, _, a, c, _, _ in calls["cross"])


# ---- cross-play re-verifies both checkpoint digests (round 2) -----------

def test_cross_records_both_checkpoint_digests_in_the_pair_result(tmp_path):
    kx, calls = _full_kx(tmp_path)
    assert kx.run() == rc.EXIT_OK
    for pair_file in ("registered-gtm-s0-s17", "registered-gtm-s131-s0"):
        rec = json.loads((kx.dir / "cross" / f"{pair_file}.json").read_text())
        assert rec["sha256_role0"] == hashlib.sha256(b"x").hexdigest()
        assert rec["sha256_role1"] == hashlib.sha256(b"x").hexdigest()
    st = json.loads((kx.dir / "cross_status" / "registered-gtm.json").read_text())
    assert st["pairs"]["0-17"]["sha256_role0"] and st["pairs"]["0-17"]["sha256_role1"]


def test_cross_refuses_a_checkpoint_changed_after_self_play(tmp_path):
    kx, calls = _full_kx(tmp_path)
    kx.pin({})
    for s in q.build_queue():  # evaluations already done by a previous process
        stt = kx.store.load(s)
        stt.update(status=q.DONE, eval_done=True, archived=True,
                   last_checkpoint_sha256=hashlib.sha256(b"x").hexdigest())
        kx.store.save(stt)
    spec = q.RunSpec("gtm", 17, "registered")
    (kx.run_dir(spec) / kx.store.load(spec)["last_checkpoint"]).write_text("changed")
    assert kx.run() == rc.EXIT_PROBLEMS
    st = json.loads((kx.dir / "cross_status" / "registered-gtm.json").read_text())
    assert st["pairs"]["0-17"]["failures"] == q.MAX_EVAL_ATTEMPTS  # role 1 = seed 17
    assert st["pairs"]["17-42"]["failures"] == q.MAX_EVAL_ATTEMPTS  # role 0 = seed 17
    assert st["pairs"]["42-73"]["done"] and kx.cross_summary["registered-gtm"] == "pairs_failed"
    assert not any(17 in (c[4], c[5]) for c in calls["cross"]
                   if (c[2], c[3]) == ("gtm", "registered"))


# ---- recorded digest is mandatory for a selected checkpoint (round 3) ----

def test_verify_checkpoint_requires_a_valid_recorded_digest(tmp_path):
    (tmp_path / "ckpt_1.safetensors").write_text("w")
    good = hashlib.sha256(b"w").hexdigest()
    rc.verify_checkpoint(tmp_path, "ckpt_1.safetensors", good)
    rc.verify_checkpoint(tmp_path, None, None)  # explicit untrained init
    for bad in (None, "", "abc", "Z" * 64, good.upper(), good[:-1]):
        with pytest.raises(RuntimeError, match="digest"):
            rc.verify_checkpoint(tmp_path, "ckpt_1.safetensors", bad)
    with pytest.raises(RuntimeError, match="differs"):
        rc.verify_checkpoint(tmp_path, "ckpt_1.safetensors", "0" * 64)


def test_evaluation_refuses_a_checkpoint_without_recorded_digest(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec())
    c.pin({})
    c.train(FIRST, c.store.load(FIRST))
    st = c.store.load(FIRST)
    st["last_checkpoint_sha256"] = None
    c.evaluate(FIRST, st)
    assert calls["eval"] == [] and c.store.load(FIRST)["eval_failures"] == 1


def test_untrained_init_needs_no_digest(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(training_failure=True, pair_steps_done=8,
                                                       last_checkpoint=None, failure_reason="nan"))
    assert c.run() == rc.EXIT_AWAITING_SYNC
    assert calls["eval"][0][0] is None and c.store.load(FIRST)["eval_done"]


def test_cross_play_refuses_a_missing_recorded_digest(tmp_path):
    kx, calls = _full_kx(tmp_path)
    kx.pin({})
    for s in q.build_queue():
        stt = kx.store.load(s)
        stt.update(status=q.DONE, eval_done=True, archived=True)
        if s.seed == 17 and (s.arm, s.condition) == ("gtm", "registered"):
            stt["last_checkpoint_sha256"] = None
        kx.store.save(stt)
    assert kx.run() == rc.EXIT_PROBLEMS
    assert not any(17 in (c[4], c[5]) for c in calls["cross"]
                   if (c[2], c[3]) == ("gtm", "registered"))


def test_training_that_leaves_no_checkpoint_file_is_an_infra_failure(tmp_path):
    c, calls = _campaign(tmp_path, lambda n, kw: _rec(), ckpts=False)
    c.pin({})
    st = c.store.load(FIRST)
    c.train(FIRST, st)
    assert c.store.load(FIRST)["status"] == q.INFRA_FAILED
