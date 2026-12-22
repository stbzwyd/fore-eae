#!/usr/bin/env python3
"""Paired policy flow-matching error probe on held-out rendered scenes.

Every instruction shares the same true expert action block and Monte Carlo noise/time draws.
These are flow-matching errors, not normalized action log probabilities.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
import eae_config
from ck_heldout_eval import KINDS, samples


def atomic_write(path, value):
    """Publish complete artifacts in one rename, avoiding stale/zero pages when reading an active NFS file."""
    payload = value.encode("utf-8")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if path.read_bytes() != payload:
        raise IOError(f"artifact read-back differs from the in-memory result: {path}")


def summarize(rows, bootstrap_draws=2000):
    import numpy as np

    result = dict(samples=len(rows), scenes=len({(r["task"], r["episode"]) for r in rows}))
    for kind in KINDS:
        groups = collections.defaultdict(list)
        for row in rows:
            error = row.get(f"e_cf_{kind}")
            if error is not None:
                groups[row["task"], row["episode"]].append(
                    np.log(max(error, 1e-12)) - np.log(max(row["e_true"], 1e-12)))
        if not groups:
            result[kind] = dict(n=0, scenes=0, acc=None, median_logratio=None, ratio2=None, ci95=None)
            continue
        scene_values = [np.asarray(g) for g in groups.values()]
        values = np.concatenate(scene_values)
        rng = np.random.default_rng(0)
        draws = np.empty((bootstrap_draws, 3))
        for i in range(bootstrap_draws):
            boot = np.concatenate([scene_values[j] for j in rng.integers(len(scene_values), size=len(scene_values))])
            draws[i] = [np.mean(boot > 0), np.median(boot), np.mean(boot > np.log(2.0))]
        result[kind] = dict(
            n=len(values), scenes=len(groups), acc=float(np.mean(values > 0)),
            median_logratio=float(np.median(values)), ratio2=float(np.mean(values > np.log(2.0))),
            ci95={name: np.quantile(draws[:, i], [.025, .975]).tolist()
                  for i, name in enumerate(("acc", "median_logratio", "ratio2"))},
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=("base", "check", "check_qlora"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--shot-stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="limit scenes for the registered smoke check")
    args = parser.parse_args()
    if args.draws < 1 or args.shot_stride < 1:
        parser.error("--draws and --shot-stride must be positive")
    if args.out.exists() or args.out.with_suffix(".rows.jsonl").exists():
        parser.error("output exists; select a fresh output name")
    eae_config.prepare_imports()
    import jax
    import jax.numpy as jnp
    import numpy as np
    import eae_serve
    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils

    _, cfg = eae_config.build_config(variant=args.variant, exp_name="fm_probe")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint, sample_kwargs={"num_steps": 10})
    evaluate = nnx_utils.module_jit(policy._model.flow_errors)
    scene_files = sorted(args.data.glob("*/episode*.json"))
    metadata_files = [path for path in scene_files if path.name.count(".") == 1]
    missing_npz = [path for path in metadata_files if not path.with_suffix(".npz").is_file()]
    source_coverage = dict(
        normal_metadata=len(metadata_files),
        error_files=[str(path.relative_to(args.data)) for path in scene_files if path.name.endswith(".error.json")],
        missing_npz=[str(path.relative_to(args.data)) for path in missing_npz],
    )
    scenes = [path for path in metadata_files if path.with_suffix(".npz").is_file()]
    if not scenes:
        raise FileNotFoundError(f"no held-out scene JSON files found below {args.data}")
    if args.limit:
        scenes = scenes[:args.limit]
    source_coverage["selected_scenes"] = len(scenes)
    print(json.dumps(dict(source_coverage=source_coverage)), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    row_path = args.out.with_suffix(".rows.jsonl")
    rows, started = [], time.monotonic()
    # Pad prompt slots for one compiled batch shape. Missing kinds are never included in the statistics.
    prompts_per_sample = 1 + len(KINDS)
    for path in scenes:
        meta = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as archive:
            data = dict(archive)
        scene_samples = samples(meta, data, cfg.model)
        for sample in scene_samples:
            if sample["shot"] % args.shot_stride:
                continue
            images = [data[c][sample["shot"]] for c in ("head", "left", "right")]
            state = data["qpos"][sample["frame"]]
            prompts = sample["prompts"] + [sample["prompts"][0]] * (prompts_per_sample-len(sample["prompts"]))
            transformed = [policy._input_transform(dict(
                eae_serve.raw_observation(images, state, prompt), actions=sample["chunks"][0].copy()))
                for prompt in prompts]
            actions = np.asarray(transformed[0]["actions"], np.float32)
            if not all(np.array_equal(actions, np.asarray(item["actions"], np.float32)) for item in transformed):
                raise ValueError("prompt unexpectedly changed the transformed expert action block")
            inputs = jax.tree.map(lambda *x: jnp.asarray(np.repeat(np.stack(x), args.draws, axis=0)), *transformed)
            rng = np.random.default_rng(np.random.SeedSequence(
                [meta["seed"], meta["episode"], sample["frame"], 7]))
            time_draws = (rng.beta(1.5, 1, size=args.draws)*.999 + .001).astype(np.float32)
            noise = rng.standard_normal((args.draws, *actions.shape)).astype(np.float32)
            n = prompts_per_sample * args.draws
            error = np.asarray(evaluate(
                _model.Observation.from_dict(inputs),
                jnp.asarray(np.broadcast_to(actions, (n, *actions.shape))),
                jnp.asarray(np.tile(noise, (prompts_per_sample, 1, 1))),
                jnp.asarray(np.tile(time_draws, prompts_per_sample)),
            )).reshape(prompts_per_sample, args.draws).mean(axis=1)
            if not np.isfinite(error).all():
                raise FloatingPointError(f"nonfinite flow error: {path}, frame {sample['frame']}")
            row = dict(task=meta["task"], episode=meta["episode"], seed=meta["seed"],
                       frame=sample["frame"], step=sample["step"], prompt=sample["prompts"][0],
                       e_true=float(error[0]), **{f"e_cf_{kind}": None for kind in KINDS},
                       **{f"cf_{kind}_prompt": None for kind in KINDS})
            for i, kind in enumerate(sample["kinds"][1:], 1):
                row[f"e_cf_{kind}"] = float(error[i])
                row[f"cf_{kind}_prompt"] = sample["prompts"][i]
            rows.append(row)
        print(json.dumps(dict(task=meta["task"], episode=meta["episode"], samples=len(rows),
                              elapsed_s=round(time.monotonic()-started, 2))), flush=True)
    result = dict(checkpoint=str(args.checkpoint), variant=args.variant, data=str(args.data),
                  draws=args.draws, shot_stride=args.shot_stride, scene_limit=args.limit,
                  source_coverage=source_coverage,
                  error_definition="mean((v_t-u_t)^2); not normalized log likelihood",
                  all=summarize(rows),
                  tasks={task: summarize([r for r in rows if r["task"] == task])
                         for task in sorted({r["task"] for r in rows})},
                  elapsed_s=time.monotonic()-started)
    atomic_write(row_path, "".join(json.dumps(row) + "\n" for row in rows))
    atomic_write(args.out, json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
