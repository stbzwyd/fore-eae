"""Freeze the LIBERO-Plus task registry, prompts, physical scenes and trial-zero states."""
import collections
import contextlib
import datetime as dt
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PLUS = WORKSPACE / "fore/benchmarks/LIBERO-plus"
SOURCE = PLUS / "libero/libero"
OUT = HERE / "eval_plus"
SIZES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}


def save(path, value, frozen=False):
    data = json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    if frozen and path.exists():
        if data != path.read_bytes():
            raise RuntimeError(f"Frozen panel content changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(data)
            tmp = Path(out.name)
        tmp.chmod(0o664)
        tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def configure():
    folder = OUT / "libero_config"
    config = dict(benchmark_root=SOURCE, bddl_files=SOURCE/"bddl_files", init_states=SOURCE/"init_files",
                  assets=SOURCE/"assets", datasets=HERE/"data")
    save(folder / "config.yaml", {k:str(v) for k,v in config.items()}, frozen=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(folder)
    sys.path.insert(0, str(PLUS))


def allow_numpy_states():
    """Allow the NumPy arrays used in the released torch .pruned_init files."""
    import numpy as np
    import torch
    return torch.serialization.safe_globals([
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        type(np.dtype(np.float64)), type(np.dtype(np.float32)),
    ])


def build():
    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import bddl_utils
    if Path(benchmark.__file__).resolve().parent != SOURCE/"benchmark":
        raise RuntimeError(f"Wrong implementation: {benchmark.__file__}")
    classes = SOURCE / "benchmark/task_classification.json"
    labels = json.loads(classes.read_text())
    rows = []
    changed_prompt = collections.Counter()
    categories = collections.Counter()
    states_per_file = collections.Counter()
    # Upstream maps many variants onto the same base .pruned_init. Bound memory and
    # keep its filename-to-state mapping by delegating to get_task_init_states.
    original_load = torch.load
    torch.load = functools.lru_cache(maxsize=32)(original_load)

    @functools.lru_cache(maxsize=256)
    def bddl_info(path):
        return (hashlib.sha256(path.read_bytes()).hexdigest(),
                bddl_utils.get_problem_info(str(path))["language_instruction"])

    try:
        for name, expected in SIZES.items():
            with contextlib.redirect_stdout(io.StringIO()):
                suite = benchmark.get_benchmark_dict()[name]()
            by_name = {label["name"]: label for label in labels[name]}
            if len(by_name) != expected or suite.n_tasks != expected:
                raise ValueError(f"{name}: classification or registry size disagrees with {expected}")
            for index in range(expected):
                task = suite.get_task(index)
                label = by_name.pop(task.name)
                # The official wrapper resolves virtual view/initstate/noise BDDL
                # paths internally. Preserve the original task name for execution.
                physical_name = (task.name.split("_view_")[0] if "_view_" in task.name and
                                 "_initstate_" in task.name else task.name) + ".bddl"
                physical_path = SOURCE/"bddl_files"/task.problem_folder/physical_name
                bddl_sha, bddl_prompt = bddl_info(physical_path)
                with allow_numpy_states():
                    all_states = suite.get_task_init_states(index)
                initial = np.asarray(all_states[0])
                if initial.ndim != 1 or not initial.size or not np.isfinite(initial).all():
                    raise ValueError(f"Malformed trial-zero init state: {name}/{index}")
                state_sha = hashlib.sha256(initial.tobytes()).hexdigest()
                if not isinstance(bddl_prompt, str) or not bddl_prompt.strip():
                    raise ValueError(f"Missing BDDL prompt: {physical_path}")
                row = dict(suite=name, task_index=index, task=task.name, prompt=task.language,
                           bddl_prompt=bddl_prompt, category=label["category"],
                           difficulty_level=label["difficulty_level"], classification_id=label["id"],
                           initial_state_sha256=[state_sha], physical_bddl=physical_name, bddl_sha256=bddl_sha)
                categories[row["category"]] += 1
                states_per_file[len(all_states)] += 1
                changed_prompt[name] += int(task.language.strip().lower() != bddl_prompt.strip().lower())
                rows.append(row)
            print(f"{name}: {expected} variants frozen", flush=True)
    finally:
        torch.load = original_load
    digest = save(OUT/"scenes.json", rows, frozen=True)
    receipt = dict(status="READY", count=len(rows), scenes_sha256=digest, suites=SIZES, categories=categories,
                   init_state_counts=dict(sorted(states_per_file.items())), trial_index=0, trials_per_variant=1,
                   prompt_source="released Plus task.language, unchanged; separate bddl_prompt records physical task wording",
                   normalized_registry_bddl_prompt_differences=changed_prompt,
                   classification_sha256=hashlib.sha256(classes.read_bytes()).hexdigest(),
                   repo_commit=subprocess.check_output(["git", "-C", str(PLUS), "rev-parse", "HEAD"], text=True).strip(),
                   utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save(OUT/"PANEL_READY.json", receipt)


if __name__ == "__main__":
    try:
        configure()
        build()
    except Exception:
        save(OUT / "PANEL_ERROR.json", dict(status="ERROR", traceback=traceback.format_exc(),
                                            utc=dt.datetime.now(dt.timezone.utc).isoformat()))
        raise
