#!/usr/bin/env python3
"""EAE training launcher: the official pi05_aloha_full_base recipe on the forked OpenPI in ../code/pi05.

Only the model's foresight fields (and, for stage A, the freeze filter) differ from the B0 control run
(20261019_pi05_control_confirmation). Dataset, base weights and norm stats are read from that run, never written.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import functools
import hashlib
import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

TRAINING = Path(__file__).resolve().parent
RUN = TRAINING.parent
CODE = RUN / "code"
POLICY = CODE / "pi05"
CONTROL = RUN.parent / "20261019_pi05_control_confirmation"
CONFIG_NAME = "pi05_aloha_full_base"
REPO_ID = "fore/robotwin2_clean50x50_official_pi05"
FEATURES = RUN / "features" / "siglip_base_meanpool"
SHM_FEATURES = Path("/dev/shm/eae_features/siglip_base_meanpool")
OFFSETS = (10, 20, 30, 40, 50)
STEPS = RUN / "eval" / "step_annotations" / "clean50"  # captions.json + index.json (eval/step_captions.py)

# variant -> Pi0Config foresight overrides
VARIANTS = {
    "base": {},
    "eae": dict(fs_offsets=OFFSETS),
    "dreg": dict(fs_offsets=OFFSETS, fs_nce_w=0.0),
    "agnostic": dict(fs_offsets=OFFSETS, fs_nce_w=0.0, fs_negatives=(), fs_action_conditioned=False),
    # same objectives with a GELU MLP head on the query outputs (more readout capacity when the policy is frozen)
    "eae_mlp": dict(fs_offsets=OFFSETS, fs_head_hidden=2048),
    "agnostic_mlp": dict(fs_offsets=OFFSETS, fs_nce_w=0.0, fs_negatives=(), fs_action_conditioned=False, fs_head_hidden=2048),
    # step check tokens (instruction score, step progress, step done)
    "check": dict(ck_queries=4),
    # + rank-16 LoRA on the action expert acting only on the check queries (policy tokens untouched)
    "check_qlora": dict(ck_queries=4, ck_lora_rank=16),
}


def prepare_imports() -> None:
    os.environ["HF_LEROBOT_HOME"] = str(CONTROL / "official_data" / "lerobot")
    os.environ["HF_DATASETS_CACHE"] = str(CONTROL / "official_data" / "hf_datasets_cache")
    sys.path.insert(0, str(TRAINING / "dependencies"))
    for path in (POLICY / "scripts", POLICY / "packages" / "openpi-client" / "src", POLICY / "src"):
        sys.path.insert(0, str(path))
    imported = sys.modules.get("openpi.training.config")
    if imported is not None and not Path(imported.__file__).resolve().is_relative_to(POLICY):
        raise RuntimeError(f"Wrong OpenPI already imported: {imported.__file__}")


def source_receipt() -> dict:
    if not (CODE / ".git").exists():
        # H20 mirrors intentionally exclude .git. Verify an exported A100
        # receipt against every shipped code file before using its provenance.
        manifest_path = TRAINING / "g4_source_receipt.json"
        manifest = json.loads(manifest_path.read_text())
        for relative, expected in manifest["files"].items():
            path = CODE / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Mirrored source does not match A100 receipt: {relative}")
        return dict(manifest["source"], portable_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    head = subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(CODE), "diff", "HEAD"], text=True)
    return {"fork_head": head, "fork_uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "fork_dirty": bool(diff), "upstream_revision": "264b426e778b37ed390ca88f11bfdc4a025824df"}


def features_dir() -> Path:
    """Prefer the shared-memory copy (page cache shared by all loader workers)."""
    if (SHM_FEATURES / "complete.json").is_file():
        return SHM_FEATURES
    if not (FEATURES / "complete.json").is_file():
        raise FileNotFoundError(f"Foresight features not complete: {FEATURES}")
    return FEATURES


def build_config(*, variant: str, exp_name: str, fsdp_devices: int = 4, steps: int = 30_000,
                 stage: str = "B", resume: bool = False, init_params: str | None = None,
                 overrides: dict | None = None, schedule: dict | None = None, seed: int | None = None):
    from openpi.training import config as upstream_config
    import flax.nnx as nnx
    import openpi.shared.nnx_utils as nnx_utils

    original = next(c for c in upstream_config._CONFIGS if c.name == CONFIG_NAME)
    model = dataclasses.replace(original.model, **VARIANTS[variant], **(overrides or {}))
    params_path = init_params or str(CONTROL / "assets" / "pi05_base_official_jax" / "params")
    extra = {}
    if stage == "A":
        # frozen policy: only the foresight / check queries and output heads train
        if not model.fs_offsets and not model.ck_queries:
            raise ValueError("Stage A needs a foresight or step check variant")
        # top-level fs_*/ck_* modules only: ".*(fs|ck)_.*" also matched SigLIP's MlpBlock_0 ("...ck_0/..."), which then
        # trained; plus the check-only LoRA (lora_a/lora_b, *_lora_a/*_lora_b in the action expert; nothing else has LoRA)
        extra["freeze_filter"] = nnx.Not(nnx_utils.PathRegex("(fs|ck)_.*|PaliGemma/llm/.*lora.*"))
        extra["ema_decay"] = None
    actual = dataclasses.replace(
        original,
        model=model,
        data=dataclasses.replace(original.data, repo_id=REPO_ID),
        weight_loader=dataclasses.replace(original.weight_loader, params_path=params_path),
        exp_name=exp_name,
        # norm stats are read from the B0 run's assets (identical data and transforms)
        assets_base_dir=str(CONTROL / "assets" / "official_training"),
        checkpoint_base_dir=str(RUN / "checkpoints"),
        wandb_enabled=False,
        num_workers=8,
        fsdp_devices=fsdp_devices,
        num_train_steps=steps,
        lr_schedule=dataclasses.replace(original.lr_schedule, **(schedule or {})),
        overwrite=False,
        resume=resume,
        **extra,
    )
    if seed is not None:
        actual = dataclasses.replace(actual, seed=seed)
    upstream_config._CONFIGS_DICT[CONFIG_NAME] = actual
    return original, actual


def install_loader_compatibility() -> None:
    """Same shim as the B0 launcher: drop train.py's redundant num_workers keyword."""
    from openpi.training import data_loader

    original = data_loader.create_data_loader
    if getattr(original, "_robotwin_redundant_workers_shim", False):
        return
    if "num_workers" in inspect.signature(original).parameters:
        raise RuntimeError("Loader API unexpectedly changed")

    @functools.wraps(original)
    def create_data_loader(config, *, num_workers=None, **kwargs):
        if num_workers is not None and num_workers != config.num_workers:
            raise ValueError("Loader num_workers differs from config.num_workers")
        return original(config, **kwargs)

    create_data_loader._robotwin_redundant_workers_shim = True
    data_loader.create_data_loader = create_data_loader


def import_script(name: str):
    source = POLICY / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def smoke_config(config, steps: int):
    from openpi.training import config as upstream_config

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    actual = dataclasses.replace(
        config, num_train_steps=steps, log_interval=1, save_interval=10_000,
        exp_name=f"smoke_{config.exp_name}_{stamp}",
        checkpoint_base_dir=str(RUN / "validation" / "checkpoints"), resume=False, overwrite=False,
    )
    upstream_config._CONFIGS_DICT[CONFIG_NAME] = actual
    return actual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inspect", "train"), default="inspect")
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--stage", choices=("A", "B"), default="B")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=None, help="TrainConfig.seed (default: the recipe's)")
    parser.add_argument("--fsdp-devices", type=int, default=4)
    parser.add_argument("--init-params", default=None, help="params dir; default is the pi05 base")
    parser.add_argument("--override", action="append", default=[], help="model field=json value")
    parser.add_argument("--schedule", action="append", default=[], help="lr schedule field=json value")
    parser.add_argument("--smoke-steps", type=int, default=0, help="short real-data run in validation/")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cf-demos", default=None, help="training/build_cf_demos.py output mixed into the data")
    parser.add_argument("--cf-episodes", default=None, help="inclusive CF demonstration episode range lo-hi")
    parser.add_argument("--cf-fraction", type=float, default=0.25, help="share of samples drawn from --cf-demos")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    prepare_imports()
    overrides = {k: json.loads(v) for k, v in (o.split("=", 1) for o in args.override)}
    overrides = {k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()}
    schedule = {k: json.loads(v) for k, v in (o.split("=", 1) for o in args.schedule)}
    original, actual = build_config(variant=args.variant, exp_name=args.exp_name, fsdp_devices=args.fsdp_devices,
                                    steps=args.steps, stage=args.stage, resume=args.resume,
                                    init_params=args.init_params, overrides=overrides, schedule=schedule, seed=args.seed)
    if actual.model.fs_offsets:
        os.environ["EAE_FEATURES_DIR"] = str(features_dir())
    if actual.model.ck_queries:
        os.environ.setdefault("EAE_STEPS_DIR", str(STEPS))
        os.environ.setdefault("EAE_LOWDIM", str(FEATURES / "lowdim.npz"))
    if args.cf_demos:
        os.environ["EAE_CF_DEMOS"] = str(Path(args.cf_demos).resolve())
        os.environ["EAE_CF_FRACTION"] = str(args.cf_fraction)
    if args.cf_episodes:
        import re

        matched = re.fullmatch(r"(\d+)-(\d+)", args.cf_episodes)
        if matched is None or int(matched[1]) > int(matched[2]):
            parser.error("--cf-episodes must be lo-hi with 0 <= lo <= hi")
        if not args.cf_demos:
            parser.error("--cf-episodes requires --cf-demos")
        os.environ["EAE_CF_EPISODES"] = args.cf_episodes
    if args.smoke_steps:
        actual = smoke_config(actual, args.smoke_steps)
    install_loader_compatibility()
    train = import_script("train")
    receipt = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "argv": sys.argv,
        "source": source_receipt(), "variant": args.variant, "stage": args.stage,
        "model": repr(actual.model), "freeze_filter": repr(actual.freeze_filter),
        "ema_decay": actual.ema_decay, "params_path": actual.weight_loader.params_path,
        "checkpoint_dir": str(actual.checkpoint_dir), "features_dir": os.environ.get("EAE_FEATURES_DIR"),
        "steps_dir": os.environ.get("EAE_STEPS_DIR"), "lowdim": os.environ.get("EAE_LOWDIM"),
        "cf_demos": os.environ.get("EAE_CF_DEMOS"), "cf_fraction": os.environ.get("EAE_CF_FRACTION"),
        "cf_episodes": os.environ.get("EAE_CF_EPISODES"),
        "num_train_steps": actual.num_train_steps, "batch_size": actual.batch_size, "seed": actual.seed,
        "lr_schedule": repr(actual.lr_schedule), "fsdp_devices": actual.fsdp_devices,
    }
    receipts = RUN / "launch_receipts"
    receipts.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = receipts / f"{stamp}_{actual.exp_name}_{args.mode}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)
    if args.mode == "train":
        if actual.checkpoint_dir.exists() and not actual.resume:
            raise FileExistsError(f"Refusing to overwrite {actual.checkpoint_dir}; pass --resume")
        train.main(actual)


if __name__ == "__main__":
    main()
