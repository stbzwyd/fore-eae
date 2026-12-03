"""Serve the four-task Dobot CR5A policies over the OpenPI WebSocket protocol."""

import argparse
import dataclasses
import logging
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Checkpoint step directory containing params/ and assets/.")
    parser.add_argument("--arm", choices=("dual", "pi05", "pi0"), default="dual",
                        help="Model architecture (default: dual).")
    parser.add_argument("--host", default="0.0.0.0", help="Address to bind (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="WebSocket port (default: 8000).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

# Select the implementation shipped in this checkout even if another OpenPI is installed.
REPO_ROOT = Path(__file__).resolve().parents[2]
OPENPI = REPO_ROOT / "code/pi05"
sys.path[:0] = [str(OPENPI / "src"), str(OPENPI / "packages/openpi-client/src"),
                str(REPO_ROOT / "training/loss_variants")]

import jax
import jax.numpy as jnp
import numpy as np

from craft_model_20261031 import BASE_FIELDS, CraftObservation, CraftPi0Config, install_observation_adapter
from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.policies.policy_config import create_trained_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config

ASSET_ID = "fore/lab_dobot_cr5a_four_tasks"
# Fixed hemisphere used for every state and action during training. Order is wxyz.
QUATERNION_REFERENCE = (-0.0001127143477788195, -0.7062282562255859,
                        0.7079814076423645, -0.0019945160020142794)


def rgb_image(value):
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f"Expected a 3-D RGB image, got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three RGB channels, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Floating RGB images must contain finite values in [0, 1]")
        return np.rint(image * 255).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"Unsupported RGB dtype {image.dtype}")
    return image


def lab_inputs(data):
    head = rgb_image(data["images"]["head"])
    wrist = rgb_image(data["images"]["left"])
    state = np.array(data["state"], dtype=np.float32, copy=True)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 8D TCP state [x, y, z, qw, qx, qy, qz, width]")
    if np.dot(state[3:7], QUATERNION_REFERENCE) < 0:
        state[3:7] *= -1
    return {
        "image": {"base_0_rgb": head, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": np.zeros_like(head)},
        "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
        "state": state,
        "prompt": data["prompt"],
    }


def lab_outputs(data):
    return {"actions": np.asarray(data["actions"])[..., :8]}


@dataclasses.dataclass(frozen=True)
class StateOnlyPrompt:
    tokenizer: transforms.TokenizePrompt

    def __call__(self, data):
        # The state branch sees the same normalized TCP state without the task text.
        state_only = self.tokenizer({"prompt": "", "state": data["state"]})
        return dict(data, craft_state_tokenized_prompt=state_only["tokenized_prompt"],
                    craft_state_tokenized_prompt_mask=state_only["tokenized_prompt_mask"])


@dataclasses.dataclass(frozen=True)
class LabBottleneckConfig(CraftPi0Config):
    def inputs_spec(self, *, batch_size=1):
        native, actions = Pi0Config.inputs_spec(self, batch_size=batch_size)
        shape = (batch_size, self.max_token_len)
        return CraftObservation(
            **{key: getattr(native, key) for key in BASE_FIELDS},
            craft_state_tokenized_prompt=jax.ShapeDtypeStruct(shape, dtype=jnp.int32),
            craft_state_tokenized_prompt_mask=jax.ShapeDtypeStruct(shape, dtype=jnp.bool_),
        ), actions


@dataclasses.dataclass(frozen=True)
class LabBaselineConfig(Pi0Config):
    def load(self, params, *, remove_extra_params=False):
        # A baseline server must reject a dual checkpoint instead of discarding its query weights.
        return super().load(params, remove_extra_params=remove_extra_params)


@dataclasses.dataclass(frozen=True)
class LabDataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        model_transforms = config.ModelTransformFactory()(model_config)
        if isinstance(model_config, LabBottleneckConfig):
            inputs = []
            for transform in model_transforms.inputs:
                if isinstance(transform, transforms.TokenizePrompt):
                    inputs.append(StateOnlyPrompt(transform))
                inputs.append(transform)
            model_transforms = dataclasses.replace(model_transforms, inputs=inputs)
        # create_trained_policy loads normalization statistics from the supplied step directory.
        return config.DataConfig(repo_id=ASSET_ID, asset_id=ASSET_ID,
                                 use_quantile_norm=model_config.pi05,
                                 data_transforms=transforms.Group(inputs=[lab_inputs], outputs=[lab_outputs]),
                                 model_transforms=model_transforms)


def load_policy(arm, checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    for required in (checkpoint / "params/_METADATA", checkpoint / "assets" / ASSET_ID / "norm_stats.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Expected a Dobot checkpoint step directory; missing {required}")
    if arm == "dual":
        install_observation_adapter()
        model = LabBottleneckConfig(pi05=True, discrete_state_input=True, craft_fm_only=True,
                                    action_dim=32, action_horizon=50)
    elif arm in ("pi0", "pi05"):
        model = LabBaselineConfig(pi05=arm == "pi05", action_dim=32, action_horizon=50)
    else:
        raise ValueError(f"Unknown model architecture {arm!r}")
    settings = config.TrainConfig(
        name=f"lab_{arm}", model=model, data=LabDataConfig(repo_id=ASSET_ID),
        policy_metadata={"arm": arm, "fps": 30, "action_horizon": 50, "action_dimensions": 8,
                         "action_space": "absolute_tcp_xyz_quaternion_wxyz_gripper_width"},
    )
    return create_trained_policy(settings, checkpoint, sample_kwargs={"num_steps": 10})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    policy = load_policy(args.arm, args.checkpoint)
    logging.info("Serving %s on %s:%d", args.arm, args.host, args.port)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()
