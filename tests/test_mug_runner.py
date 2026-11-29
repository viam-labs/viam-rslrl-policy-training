from types import SimpleNamespace

import pytest
from mjlab.rl.runner import MjlabOnPolicyRunner

from mug_push.task.runner import MugPushRunner


def _save(tmp_path, monkeypatch, ema):
    def fake_save(self, path, infos=None):  # stands in for checkpoint + ONNX export
        open(path, "w").close()
        self._get_export_paths(path)[2].touch()

    monkeypatch.setattr(MjlabOnPolicyRunner, "save", fake_save)
    r = object.__new__(MugPushRunner)  # skip __init__: no env needed for the best-checkpoint decision
    r.ema, r.current_learning_iteration = ema, 7
    r.save(str(tmp_path / "model_7.pt"))
    return tmp_path / "best.json"


def test_zero_success_never_becomes_best(tmp_path, monkeypatch):
    assert not _save(tmp_path, monkeypatch, 0.0).exists()


def test_positive_success_becomes_best(tmp_path, monkeypatch):
    assert '"iteration": 7' in _save(tmp_path, monkeypatch, 0.1).read_text()


def _watcher(ever_succeeded, fail_fast_iters=500):
    r = object.__new__(MugPushRunner)
    r.ever_succeeded, r.fail_fast_iters = ever_succeeded, fail_fast_iters
    return r


def test_fail_fast_raises_at_its_iteration_when_nothing_succeeded():
    with pytest.raises(RuntimeError, match="fail fast"):
        _watcher(False)._fail_fast(500)
    _watcher(False)._fail_fast(499)  # not yet
    _watcher(True)._fail_fast(500)
    _watcher(False, fail_fast_iters=0)._fail_fast(500)  # off


def test_fail_fast_agrees_across_ranks(monkeypatch):
    """Multi-GPU: only rank 0 collects episode stats, so rank 1 alone never sees a success. v7's 1000-iteration
    run died at iteration 500 that way (rank 1 raised, rank 0 hung in the next all-reduce for NCCL's 10 min).
    Every rank must take the decision together: rank 1 learns of rank 0's success through the all-reduce."""
    import torch.distributed as dist

    calls = []

    def all_reduce(t, op=None):  # rank 0 (which saw a success) joins this reduction
        calls.append(op)
        t.fill_(max(float(t), 1.0))

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    r = _watcher(False)  # rank 1
    r._fail_fast(500)
    assert calls == [dist.ReduceOp.MAX] and r.ever_succeeded
    r._fail_fast(501)  # one collective, at the check iteration only: ranks must make the same calls
    assert len(calls) == 1


def _timed(limit_s, started_s_ago, tmp_path, monkeypatch):
    import time

    saved = []
    monkeypatch.setattr(MugPushRunner, "save", lambda self, path, infos=None: saved.append(path))
    r = object.__new__(MugPushRunner)
    r.time_limit_s, r._t0 = limit_s, time.monotonic() - started_s_ago
    r.logger = SimpleNamespace(log_dir=str(tmp_path))
    return r, saved


def test_time_limit_saves_then_stops(tmp_path, monkeypatch):
    from mug_push.task.runner import TimeLimitReached

    r, saved = _timed(60, 61, tmp_path, monkeypatch)
    with pytest.raises(TimeLimitReached):
        r._check_time(12)
    assert saved == [str(tmp_path / "model_12.pt")]


def test_time_limit_off_or_not_reached(tmp_path, monkeypatch):
    for limit, ago in ((0, 10_000), (60, 30)):
        r, saved = _timed(limit, ago, tmp_path, monkeypatch)
        r._check_time(12)
        assert saved == []
