#!/usr/bin/env python3
"""CPU-only P7 and local default-graph compatibility; never loads policy weights.

This supplements, rather than reruns or overwrites, the original full-model P1–P6.
Run with CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu.
"""
import ast
import datetime
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pcc_tests", ROOT / "tests/t_pcc.py")
pcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcc)
jax, jnp, pi0 = pcc.jax, pcc.jnp, pcc.pi0


def main():
    if any(device.platform != "cpu" for device in jax.devices()):
        raise RuntimeError("This test must run exclusively on CPU")
    backup = ROOT / "scratch/pre_sg_true_20261024/code/pi05/src/openpi/models/pi0.py"
    old_tree = ast.parse(backup.read_text())
    old_class = next(node for node in old_tree.body if isinstance(node, ast.ClassDef) and node.name == "Pi0")
    method = next(node for node in old_class.body if isinstance(node, ast.FunctionDef) and node.name == "_pc_from_velocities")
    namespace = dict(functools=functools, jax=jax, jnp=jnp,
                     _mean_flow_error=pi0._mean_flow_error, CF_KIND_CODES=pi0.CF_KIND_CODES)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(backup), "exec"), namespace)
    old_reducer = namespace["_pc_from_velocities"]
    checks = {"P7_true_side_gradients": pcc.p7_true_side_gradients()}
    checks["default_sg_true"] = {"passed": pi0.pi0_config.Pi0Config().ck_pc_sg_true is True}
    current_tree = ast.parse((ROOT / "code/pi05/src/openpi/models/pi0.py").read_text())
    current_class = next(node for node in current_tree.body if isinstance(node, ast.ClassDef) and node.name == "Pi0")
    for name in ("compute_loss_and_metrics", "_pc_loss"):
        old_node = next(n for n in old_class.body if isinstance(n, ast.FunctionDef) and n.name == name)
        new_node = next(n for n in current_class.body if isinstance(n, ast.FunctionDef) and n.name == name)
        checks[f"P1_source_unchanged_{name}"] = {"passed": ast.dump(old_node) == ast.dump(new_node)}

    labels = jnp.array([[1, 0, 0, 1, 1, kind] for kind in (0, 1, 2, 3, 4, 5, 6, 9)], jnp.float32)
    shape = (8, 3, 32)
    values = jnp.arange(8 * 3 * 32, dtype=jnp.float32).reshape(shape)
    for dtype in (jnp.float32, jnp.bfloat16):
        true, cf, target = (x.astype(dtype) for x in (jnp.sin(values) * .3, jnp.cos(values) * .2, jnp.sin(values * .3) * .1))
        for dims, supplied in ((0, False), (0, True), (14, False)):
            cfg = SimpleNamespace(ck_pc_action_dims=dims, ck_pc_ratio=1.0,
                                  ck_pc_sg_true=True, ck_pc_codes=(1, 2, 3, 5))
            def call(reducer, v, alternative):
                e_true = jnp.mean(jnp.mean(jnp.square(v - target), axis=-1), axis=-1) if supplied else None
                return reducer(cfg, labels, v, alternative, target, e_true=e_true)
            old = lambda v, alternative: call(old_reducer, v, alternative)
            new = lambda v, alternative: call(pi0.Pi0._pc_from_velocities, v, alternative)
            old_result, new_result = old(true, cf), new(true, cf)
            equal_values = all(bool(jnp.array_equal(a, b)) for a, b in zip(jax.tree.leaves(old_result), jax.tree.leaves(new_result)))
            old_grad = jax.grad(lambda v, c: jnp.sum(old(v, c)[0]), argnums=(0, 1))(true, cf)
            new_grad = jax.grad(lambda v, c: jnp.sum(new(v, c)[0]), argnums=(0, 1))(true, cf)
            equal_grad = all(bool(jnp.array_equal(a, b)) for a, b in zip(old_grad, new_grad))
            equal_graph = str(jax.make_jaxpr(old)(true, cf)) == str(jax.make_jaxpr(new)(true, cf))
            checks[f"default_legacy_{jnp.dtype(dtype).name}_dims{dims}_supplied{supplied}"] = dict(
                passed=equal_values and equal_grad and equal_graph,
                values_bitwise_equal=equal_values, gradients_bitwise_equal=equal_grad, jaxpr_equal=equal_graph)
    for sg_true in (True, False):
        cfg = SimpleNamespace(ck_pc_action_dims=14, ck_pc_ratio=1.0,
                              ck_pc_sg_true=sg_true, ck_pc_codes=(1, 2, 3, 5))
        masked = labels.at[:, 5].set(4)
        pc, metrics = pi0.Pi0._pc_from_velocities(cfg, masked, true, cf, target)
        fm = jnp.mean(jnp.square(true - target), axis=-1)
        checks[f"P3_local_mask_sg{sg_true}"] = dict(passed=bool(
            jnp.array_equal(pc, jnp.zeros_like(pc)) and metrics["pc_frac"] == 0
            and jnp.array_equal(fm + pc[:, None], fm)))
    files = ["code/pi05/src/openpi/models/pi0.py", "code/pi05/src/openpi/models/pi0_config.py",
             "tests/t_pcc.py", "tests/t_pcc_sg_cpu.py"]
    result = dict(status="PASS" if all(v["passed"] for v in checks.values()) else "FAIL",
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), checks=checks,
                  scope="P7 production reducer and CPU local P1/P3 compatibility only; full-model P1/P3 not rerun",
                  devices=[str(device) for device in jax.devices()],
                  source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                  old_model_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),
                  p5_original_result_sha256=hashlib.sha256((ROOT / "tests/t_pcc_results.json").read_bytes()).hexdigest())
    out = ROOT / "tests/t_pcc_sg_cpu_results.json"
    temporary = out.with_suffix(f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        json.dump(result, stream, indent=2); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, out)
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
