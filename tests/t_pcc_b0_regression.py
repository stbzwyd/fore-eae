#!/usr/bin/env python3
"""Targeted real-B0 P1/P3 regression; no gradient, optimizer, P4 or P5 run."""
import argparse
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pcc_tests", ROOT / "tests/t_pcc.py")
pcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcc)

P3_CRITERION = "pc_frac==0 and max_abs_diff<=1e-6 (Claude 14:46, cross-graph ULP)"


def p3_check(max_abs_diff, pc_frac):
    return dict(passed=bool(pc_frac == 0 and max_abs_diff <= 1e-6),
                max_loss_diff=float(max_abs_diff), pc_frac=float(pc_frac), criterion=P3_CRITERION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation/g4_ns03/b0_regression.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite prior regression result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _, config = pcc.eae_config.build_config(variant="check", exp_name="t_pcc_b0_sg_regression")
    assert config.model.ck_pc_sg_true is True
    model = config.model.create(pcc.jax.random.key(1))
    assert model.ck_pc_sg_true is True
    base_path = (pcc.eae_config.CONTROL / "checkpoints/pi05_aloha_full_base" /
                 "robotwin2_clean50x50_seed42_50k/30000/params")
    base = pcc._model.restore_params(str(base_path), restore_type=pcc.np.ndarray)
    state = pcc.nnx.state(model)
    merged = pcc.weight_loaders._merge_params(base, state.to_pure_dict(), missing_regex=".*lora.*|fs_.*|ck_.*")
    state.replace_by_pure_dict(pcc.jax.tree.map(pcc.jnp.asarray, merged))
    pcc.nnx.update(model, state)
    del base, merged, state
    observations, actions = pcc.random_batch(config.model)
    evaluate = pcc.nnx_utils.module_jit(model.compute_loss_and_metrics, static_argnames=("train",))
    zero_kind = dataclasses.replace(observations, ck_labels=observations.ck_labels.at[:, 5].set(0))
    baseline_loss, baseline_metrics = evaluate(pcc.RNG, zero_kind, actions, train=False)
    checks = {"default_sg_true": {"passed": model.ck_pc_sg_true is True}}
    for kind in (1, 2, 3):
        changed = dataclasses.replace(observations, ck_labels=observations.ck_labels.at[:, 5].set(kind))
        loss, metrics = evaluate(pcc.RNG, changed, actions, train=False)
        exact = bool(pcc.jnp.array_equal(loss, baseline_loss) and metrics.keys() == baseline_metrics.keys()
                     and all(pcc.jnp.array_equal(metrics[k], baseline_metrics[k]) for k in metrics))
        checks[f"P1_disabled_kind_{kind}_equal"] = dict(
            passed=exact, max_loss_diff=float(pcc.jnp.max(pcc.jnp.abs(loss - baseline_loss))))
        print(f"P1_disabled_kind_{kind}_equal", checks[f"P1_disabled_kind_{kind}_equal"], flush=True)
    model.ck_pc_w = 1.0
    evaluate_pc = pcc.nnx_utils.module_jit(model.compute_loss_and_metrics, static_argnames=("train",))
    masked = dataclasses.replace(observations, ck_labels=observations.ck_labels.at[:, 5].set(4))
    masked_loss, masked_metrics = evaluate_pc(pcc.RNG, masked, actions, train=False)
    checks["P3_other_step_masked"] = p3_check(
        float(pcc.jnp.max(pcc.jnp.abs(masked_loss - baseline_loss))),
        float(masked_metrics["pc_frac"]))
    print("P3_other_step_masked", checks["P3_other_step_masked"], flush=True)
    sources = ["code/pi05/src/openpi/models/pi0.py", "code/pi05/src/openpi/models/pi0_config.py",
               "tests/t_pcc.py", "tests/t_pcc_b0_regression.py"]
    result = dict(status="PASS" if all(v["passed"] for v in checks.values()) else "FAIL",
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), checks=checks,
                  scope="Real immutable B0 weights; targeted default-True P1/P3 only; no P4/P5 or optimizer",
                  devices=[str(device) for device in pcc.jax.devices()], baseline_params=str(base_path),
                  source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
                  p5_original_result_sha256=hashlib.sha256((ROOT / "tests/t_pcc_results.json").read_bytes()).hexdigest())
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    with temporary.open("x") as stream:
        json.dump(result, stream, indent=2); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, output)
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
