"""Use the native execute25 server and worker with the frozen x100 selections."""

import functools
import json
import os
import runpy
import sys
from pathlib import Path

E = Path(__file__).resolve().parents[2]
SOURCE = E / "eval/exec25_oldscene_20261111"
role = sys.argv.pop(1)
if role not in ("worker", "serve"):
    raise ValueError(role)
sys.path.insert(0, str(SOURCE))
import common50 as native

job = native.JOB
(native.HERE / "logs").mkdir(exist_ok=True)
native.MODE = "EXPANDED_BN_ADAPTIVE_HORIZON_JUDGMENT_EXEC25"
native.contract = functools.lru_cache(maxsize=1)(lambda: json.loads(Path(job["historical_contract"]).read_text()))
native.BASE = Path(job["historical_contract"]).parent
original_identity = native.identity


def source_check():
    contract = native.contract()
    assert native.sha(job["historical_contract"]) == job["historical_contract_sha256"]
    assert (contract["action_horizon"], contract["execute_steps"], contract["denoise_steps"]) == (50, 50, 10)
    assert contract["noise_contract"] == job["noise_contract"]
    assert (job["horizon"], job["execute_steps"], job["denoise_steps"]) == (50, 25, 10)
    panel = contract["panels"][job["task"]]
    assert native.sha(panel["path"]) == panel["sha256"]
    registered = [dict(episode=i, **v) for i, v in enumerate(json.loads(Path(panel["path"]).read_text())["accepted"])]
    assert registered == panel["scenes"]
    return json.loads((native.HERE / "official_launcher_ready.json").read_text())


def selections(stage):
    assert stage == "all"
    panel = native.contract()["panels"][job["task"]]["scenes"]
    return [dict(task=job["task"], **panel[ep]) for ep in job["episodes"]]


def identity(scene, registration):
    result = original_identity(scene, registration)
    result.update(comparison_scope="adaptive_horizon_judgment_x100", replicate=0)
    return result


def existing(scene, registration, verify_hashes=False):
    path = native.episode_dir(scene) / "result.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    expected = identity(scene, registration)
    expected.pop("actual_host")
    assert row["complete"] and all(row.get(k) == v for k, v in expected.items()), path
    return row


native.identity = identity
native.existing = existing
native.selections = selections
native.source_check = source_check
runpy.run_path(str(SOURCE / (role + ".py")), run_name="__main__")
