import pytest

from pilot import core

BUDGET = """
[viam]
profile = "pilot"
org_id = "16518049-9dd3-479f-9644-c5d112aa42d8"
dataset_id = "6581c38d39e1f5ebd5bc0e0f"
model_name = "mug-push-sac-pilot"
script = "16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train"
version = 15
container_id = "e30ec691-a333-4d65-a8df-e3e7b18dc316"

[job]
fixed_args = { algo = "pair", time_limit_min = 110, job_limit_min = 130, sac_network = "residual" }
length_min = 130

[session]
a100_hours = 13
max_jobs_running = 2
launch_window_h = 4.5
sessions_per_24h = 2
retries_per_seed = 1

[args]
seed = { min = 1, max = 10 }

[paths]
pilot_worktree = "%(t)s/pilot"

[dry_run]
fixture = "%(t)s/fixture"
"""


@pytest.fixture
def budget(tmp_path, monkeypatch):
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "budget.toml").write_text(BUDGET % {"t": tmp_path})
    monkeypatch.setenv("EXP_HOME", str(exp))
    return core.budget()
