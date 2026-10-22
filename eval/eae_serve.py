"""Policy server for EAE experiments: official transforms + checkpoint, optionally returning foresight outputs.

Ops (payload key `op`):
  infer : actions (50, 14) absolute joint targets; with --foresight also `pred` (offsets, cams, dim) standardized
          foresight for the sampled chunk and `z` (cams, dim) frozen base-SigLIP features of the current frame.
  encode: `z` only, for the current images (used every monitor interval during execution).
  check : noise (n, 50, 32) -> n chunks `actions` (n, 50, 14) from one shared prefix pass and, for step check
          variants, their `check` (n, 3) = [instruction score, step progress, step done within the executed part]
          (zeros without check tokens).
  score : actions (n, 50, 14) absolute joint targets -> check (n, 3) under the supplied lang.
          score_layout='heldout' reproduces ck_heldout_eval's BF16 (batch=5, candidates=5) layout;
          default 'native' uses one observation and all n candidates, as the online check op does.
"""
import argparse
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "training"))
import eae_config  # noqa: E402

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def raw_observation(images, state, lang):
    import numpy as np

    out = {}
    for name, image in zip(("cam_high", "cam_left_wrist", "cam_right_wrist"), images, strict=True):
        image = np.asarray(image)
        assert image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8
        out[name] = np.transpose(image, (2, 0, 1))
    state = np.asarray(state)
    assert state.shape == (14,) and np.isfinite(state).all()
    return dict(state=state, images=out, prompt=lang)


class EaeAdapter:
    def __init__(self, policy, encoder, foresight, mlp=None):
        import jax

        from openpi.shared import nnx_utils

        self.policy = policy
        self.model = policy._model
        self.encoder = encoder
        self.foresight = foresight
        self.sample = policy._sample_actions
        self.predict = nnx_utils.module_jit(self.model.predict_effects) if foresight and mlp is None else None
        self.mlp = mlp
        self.rng = jax.random.key(0)
        self.sample_check = nnx_utils.module_jit(self.model.sample_and_check)
        self.score_chunks = nnx_utils.module_jit(self.model.check_chunks)

    def _observation(self, image, state, lang):
        import jax
        import jax.numpy as jnp
        import numpy as np

        from openpi.models import model as _model

        inputs = self.policy._input_transform(raw_observation(image, state, lang))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        return inputs, _model.Observation.from_dict(inputs)

    def _encode(self, observation):
        import numpy as np

        return np.asarray(self.encoder(observation))[0]

    def predict_action(self, image, state, lang, noise=None, op="infer", actions=None, score_layout="native"):
        import jax.numpy as jnp
        import numpy as np

        started = time.monotonic()
        inputs, observation = self._observation(image, state, lang)
        if op == "encode":
            return dict(z=self._encode(observation).astype(np.float32), wall_s=time.monotonic() - started)
        if op == "score":
            import jax

            if not self.model.ck_queries:
                raise ValueError("op=score requires check tokens")
            # msgpack_numpy decodes arrays as read-only views. DeltaActions mutates its
            # input, so own writable storage here and keep the caller's absolute targets intact.
            actions = np.array(actions, dtype=np.float32, copy=True)
            if actions.ndim != 3 or actions.shape[1:] != (50, 14) or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("actions must be finite absolute joint targets of shape (n, 50, 14), n >= 1")
            transformed = np.stack([self.policy._input_transform(
                dict(raw_observation(image, state, lang), actions=a))["actions"] for a in actions]).astype(np.float32)
            if score_layout == "native":
                out = np.asarray(self.score_chunks(observation, jnp.asarray(transformed)[None]))[0]
            elif score_layout == "heldout":
                # The historical evaluator uses P=C=5. BF16 GEMM rounding depends on batch
                # shape; duplicate independent examples to reproduce it without changing weights
                # or rounding scores. This diagnostic mode is not used by online E5 rollouts.
                repeated = jax.tree.map(lambda x: jnp.repeat(x, 5, axis=0), observation)
                outputs = []
                for start in range(0, len(transformed), 5):
                    group = transformed[start:start+5]
                    padded = np.concatenate([group, np.repeat(group[-1:], 5-len(group), axis=0)])
                    scored = self.score_chunks(repeated, jnp.asarray(np.broadcast_to(padded, (5, *padded.shape))))
                    outputs.append(np.asarray(scored)[0, :len(group)])
                out = np.concatenate(outputs)
            else:
                raise ValueError("score_layout must be 'native' or 'heldout'")
            check = np.concatenate([out[:, :1], np.asarray(jax.nn.sigmoid(out[:, 1:]))], axis=1).astype(np.float32)
            return dict(check=check, score_layout=score_layout, wall_s=time.monotonic() - started)
        if op == "check":
            import jax

            noise = np.asarray(noise)
            assert noise.ndim == 3 and noise.shape[1:] == (50, 32) and noise.dtype == np.float32
            actions, out = self.sample_check(observation, jnp.asarray(noise)[None])
            state = np.asarray(inputs["state"][0])
            chunks = [self.policy._output_transform({"state": state, "actions": np.asarray(a)})["actions"] for a in actions[0]]
            out = np.asarray(out[0])
            check = np.concatenate([out[:, :1], np.asarray(jax.nn.sigmoid(out[:, 1:]))], axis=1).astype(np.float32)
            return dict(actions=np.stack(chunks), check=check, noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
                        wall_s=time.monotonic() - started)
        assert op == "infer", op
        noise = np.asarray(noise)
        assert noise.shape == (50, 32) and noise.dtype == np.float32
        actions = self.sample(self.rng, observation, num_steps=10, noise=jnp.asarray(noise)[None])
        outputs = {"state": np.asarray(inputs["state"][0]), "actions": np.asarray(actions[0])}
        result = dict(actions=np.asarray(self.policy._output_transform(outputs)["actions"]),
                      noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest())
        if self.foresight:
            result["z"] = self._encode(observation).astype(np.float32)
            if self.mlp is None:
                result["pred"] = np.asarray(self.predict(observation, actions))[0].astype(np.float32)
            else:
                result["pred"] = self.mlp(result["z"], result["actions"], np.asarray(state))
        result["wall_s"] = time.monotonic() - started
        return result


def make_encoder():
    """Frozen base-SigLIP mean-pooled features, identical to training/precompute_fs.py."""
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import numpy as np

    from openpi.models import model as _model

    _, cfg = eae_config.build_config(variant="base", exp_name="serve")
    params = _model.restore_params(cfg.weight_loader.params_path, restore_type=np.ndarray)
    model = cfg.model.load(params)
    graphdef, state = nnx.split(model.PaliGemma.img)
    state = jax.device_put(state)
    del model, params

    @jax.jit
    def encode(state, images):
        module = nnx.merge(graphdef, state)
        out = []
        for key in CAMERAS:
            tokens, _ = module(images[key], train=False)
            out.append(jnp.mean(tokens.astype(jnp.float32), axis=1))
        return jnp.stack(out, axis=1)

    return lambda observation: encode(state, {k: observation.images[k] for k in CAMERAS})


def load_mlp(path):
    """Bolt-on baseline (training/mlp_baseline.py) on CPU: (z_t, absolute chunk, raw state) -> standardized Δz."""
    import numpy as np
    import torch

    import mlp_baseline

    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = mlp_baseline.ForesightMLP(len(blob["offsets"]))
    model.load_state_dict(blob["model"]); model.eval()

    def predict(z, actions, state):
        rel = mlp_baseline.relative_chunk(np.asarray(actions, np.float32), np.asarray(state, np.float32), blob["scale"])
        with torch.no_grad():
            out = model(torch.from_numpy(z[None]), torch.from_numpy(rel[None].astype(np.float32)))
        return out[0].numpy().astype(np.float32)

    return predict, blob["offsets"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=tuple(eae_config.VARIANTS), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--mlp", type=Path, default=None, help="bolt-on MLP baseline (with --variant base)")
    args = parser.parse_args()
    eae_config.prepare_imports()
    _, cfg = eae_config.build_config(variant=args.variant, exp_name="serve")
    from openpi.policies import policy_config

    policy = policy_config.create_trained_policy(cfg, args.checkpoint, sample_kwargs={"num_steps": 10})
    mlp, offsets = load_mlp(args.mlp) if args.mlp else (None, list(cfg.model.fs_offsets))
    foresight = bool(offsets)
    encoder = make_encoder() if foresight else None
    sys.path.insert(0, str(eae_config.RUN.parents[2] / "starvla"))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    import websockets.asyncio.server

    metadata = dict(checkpoint=str(args.checkpoint), variant=args.variant, foresight=foresight,
                    offsets=list(offsets), mlp=str(args.mlp) if args.mlp else None, horizon=50, denoise_steps=10,
                    check=bool(cfg.model.ck_queries),
                    visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))

    class Server(WebsocketPolicyServer):
        async def run(self):
            async with websockets.asyncio.server.serve(self._handler, self._host, self._port, compression=None,
                                                      max_size=None, ping_timeout=None) as server:
                args.ready.write_text(json.dumps(dict(ready=True, pid=os.getpid(), metadata=metadata)))
                await server.serve_forever()

    Server(EaeAdapter(policy, encoder, foresight, mlp), host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
