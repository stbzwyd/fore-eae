"""Compile a real train step from shapes, without loading data or weights."""
import argparse
import dataclasses
import functools
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import craft_queue

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['original', 'memory', 'serial'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    locks = craft_queue.acquire([args.gpu])
    if not locks:
        raise RuntimeError('Requested card is occupied; no compile launched')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), JAX_PLATFORMS='cuda',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='8',
                      OPENBLAS_NUM_THREADS='1')
    import launch
    import jax
    import jaxtyping
    from openpi.training import sharding
    cfg = launch.configure('full', smoke=20)
    if args.variant in ['memory', 'serial']:
        from craft_memory_20261101 import CraftMemoryConfig
        cfg = dataclasses.replace(cfg, model=CraftMemoryConfig(**dataclasses.asdict(cfg.model)))
    trainer = launch.eae_config.import_script('train')
    if args.variant == 'serial':
        from craft_serial_grad_20261101 import install
        install(trainer)
    mesh = sharding.make_mesh(1)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng = jax.random.key(42)
    print('SHAPES', args.variant, flush=True)
    state, state_sharding = trainer.init_train_state(cfg, rng, mesh, resume=True)
    batch = cfg.model.inputs_spec(batch_size=8)
    step = jax.jit(functools.partial(trainer.train_step, cfg),
                   in_shardings=(replicated, state_sharding, data),
                   out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    started = time.monotonic()
    print('COMPILING', args.variant, flush=True)
    # Shape-only lowering reconstructs TrainState with JAX ArgInfo values.
    # The runtime typechecker rejects these diagnostic placeholders. Normal
    # training retains its typechecks; only this allocation probe disables them.
    jaxtyping.config.update('jaxtyping_disable', True)
    try:
        with sharding.set_mesh(mesh):
            compiled = step.lower(rng, state, batch).compile()
    finally:
        jaxtyping.config.update('jaxtyping_disable', False)
    memory = compiled.memory_analysis()
    fields = {name: getattr(memory, name) for name in dir(memory)
              if name.endswith('_size_in_bytes')}
    result = dict(status='COMPILED', variant=args.variant, batch=8,
                  compile_s=time.monotonic()-started, memory=fields,
                  note='Compiler allocation estimate; actual 20-step GPU smoke still required.')
    with output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)
    del compiled
    for handle in locks:
        handle.close()

if __name__ == '__main__':
    main()
