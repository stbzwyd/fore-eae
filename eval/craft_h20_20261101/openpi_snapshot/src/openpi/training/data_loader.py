from collections.abc import Iterator, Sequence
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)

# Keep these codes aligned with models.pi0.CF_KIND_CODES without importing pi0 here.
_CF_KIND_CODES = {"arm": 1, "object": 2, "motion": 3, "other_step": 4, "late": 9}


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class ForesightTargetDataset(TransformedDataset[T_co]):
    """Adds EAE foresight targets keyed by the raw LeRobot global frame `index` (dropped by the repack transform).

    `features_dir` holds features.npy (frames, cameras, dim; frozen base SigLIP, mean-pooled), episode_end.npy (last
    global frame of each frame's episode) and delta_stats.npz (per offset/camera/dim mean and std of the change).
    """

    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn], offsets, features_dir: str):
        super().__init__(dataset, transforms)
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._features_dir = features_dir
        self._features = None

    def _load(self):
        # Opened lazily so every spawned worker maps the shared file itself.
        self._features = np.load(os.path.join(self._features_dir, "features.npy"), mmap_mode="r")
        self._episode_end = np.load(os.path.join(self._features_dir, "episode_end.npy"))
        stats = np.load(os.path.join(self._features_dir, "delta_stats.npz"))
        if not np.array_equal(stats["offsets"], self._offsets):
            raise ValueError(f"Foresight stats offsets {stats['offsets']} != model offsets {self._offsets}")
        self._mean = stats["mean"].astype(np.float32)
        self._std = stats["std"].astype(np.float32)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        if self._features is None:
            self._load()
        item = self._dataset[index]
        frame = int(item["index"])
        result = self._transform(item)
        future = frame + self._offsets
        end = self._episode_end[frame]
        rows = self._features[np.concatenate([[frame], np.minimum(future, end)])].astype(np.float32)
        result["fs_target"] = (rows[1:] - rows[:1] - self._mean) / self._std
        result["fs_valid"] = (future <= end).astype(np.float32)
        return result

    def __len__(self) -> int:
        return len(self._dataset)


class StepCheckDataset(TransformedDataset[T_co]):
    """Adds step check inputs (Pi0 ck_* fields) keyed by the raw LeRobot global frame `index`.

    `steps_dir` holds captions.json ("task/i" -> steps: start, end, caption, counterfactuals; frames of the episode,
    which are its LeRobot frames) and index.json ("task/i" -> lerobot_episode, lerobot_start). `lowdim` is
    lowdim.npz (state, action, episode per global frame). Per sample:
      - a frame inside an annotated step gets, with probability ck_step_prompt_prob, the step caption as prompt,
        labels (progress within the step, step ends within ck_done_within actions) and one counterfactual caption
        (kind drawn uniformly, then caption);
      - the other chunk is the action chunk of a random frame of another step of the episode (unannotated
        episodes: a frame at least one horizon away), with its arm joints shifted to start from the current state
        (deltas are taken w.r.t. the current state; grippers stay absolute). It goes through the same transforms
        as the true chunk by stacking the two along time.
    Labels: [step prompt, progress, done, counterfactual valid, other chunk valid, counterfactual kind].
    Draws use fresh OS entropy.
    """

    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn], model_config,
                 steps_dir: str, lowdim: str):
        super().__init__(dataset, transforms)
        self._tokenize = next(t for t in transforms if isinstance(t, _transforms.TokenizePrompt))
        self._horizon = model_config.action_horizon
        self._prob = model_config.ck_step_prompt_prob
        self._done_within = model_config.ck_done_within
        self._gripper = list(model_config.fs_gripper_dims)
        self._cf_kinds = tuple(model_config.ck_cf_kinds)
        self._pc_min_remaining = model_config.ck_pc_min_remaining
        self._steps_dir, self._lowdim = steps_dir, lowdim
        self._state = None

    def _load(self):
        import json

        data = np.load(self._lowdim)
        self._state, self._action, episode = data["state"], data["action"], data["episode"]
        self._ep_start = np.searchsorted(episode, episode, side="left")
        self._ep_end = np.searchsorted(episode, episode, side="right")
        captions = json.loads(open(os.path.join(self._steps_dir, "captions.json")).read())
        index = json.loads(open(os.path.join(self._steps_dir, "index.json")).read())["episodes"]
        self._step_of = np.full(len(episode), -1, dtype=np.int64)
        self._steps, self._siblings = [], []
        for key, steps in captions.items():
            start = index[key]["lerobot_start"]
            end = self._ep_end[start]
            if self._ep_start[start] != start or episode[start] != index[key]["lerobot_episode"]:
                raise ValueError(f"{key}: step index does not match lowdim episode layout")
            ids = []
            for step in steps:
                lo, hi = start + step["start"], min(start + step["end"], end)
                if hi <= lo:
                    continue
                pools = {}
                for cf in step["counterfactuals"]:
                    pools.setdefault(cf["kind"], []).append(cf["caption"])
                ids.append(len(self._steps))
                self._step_of[lo:hi] = len(self._steps)
                self._steps.append(dict(lo=lo, hi=hi, caption=step["caption"], pools=pools))
            self._siblings += [ids] * len(ids)

    def _other_frame(self, rng, frame, step):
        if step >= 0:
            others = [s for s in self._siblings[step] if s != step]
            if not others:
                return None
            other = self._steps[others[rng.integers(len(others))]]
            return int(rng.integers(other["lo"], other["hi"]))
        lo, hi = self._ep_start[frame], self._ep_end[frame]
        for _ in range(10):
            j = int(rng.integers(lo, hi))
            if abs(j - frame) >= self._horizon:
                return j
        return None

    def __getitem__(self, index: SupportsIndex) -> T_co:
        if self._state is None:
            self._load()
        rng = np.random.default_rng()
        item = dict(self._dataset[index])
        true = np.asarray(item["action"], dtype=np.float32)
        labels = np.zeros(6, dtype=np.float32)
        counterfactual = other = None
        cf = item.pop("cf_check", None)
        if cf is not None:
            # CfDemoDataset segment: the prompt already is its step caption; labels and other chunk come with it
            labels[:3] = 1.0, cf["progress"], cf["done"]
            counterfactual, other = cf["negative"], cf["other"]
            labels[3], labels[4] = counterfactual is not None, other is not None
            labels[5] = cf.get("kind", 6 if counterfactual is not None else 0)
        else:
            frame = int(item["index"])
            step = int(self._step_of[frame])
            if step >= 0 and rng.random() < self._prob:
                s = self._steps[step]
                item["prompt"] = s["caption"]
                labels[:3] = 1.0, (frame - s["lo"]) / (s["hi"] - s["lo"]), float(s["hi"] - frame <= self._done_within)
                if s["pools"]:
                    kinds = sorted(k for k in s["pools"] if not self._cf_kinds or k in self._cf_kinds)
                    if kinds:
                        kind = kinds[rng.integers(len(kinds))]
                        pool = s["pools"][kind]
                        counterfactual = pool[rng.integers(len(pool))]
                        labels[3], labels[5] = 1.0, _CF_KIND_CODES.get(kind, 8)
                        if self._pc_min_remaining and s["hi"] - frame < self._pc_min_remaining:
                            # Preserve the check-head negative; only the PCC kind becomes ineligible.
                            labels[5] = _CF_KIND_CODES["late"]
            j = self._other_frame(rng, frame, step)
            if j is not None:
                other = self._action[np.minimum(np.arange(j, j + len(true)), self._ep_end[frame] - 1)].copy()
                joints = np.ones(other.shape[-1], dtype=bool)
                joints[self._gripper] = False
                other[:, joints] += self._state[frame, joints] - self._state[j, joints]
                labels[4] = 1.0
        if other is None:
            other = np.zeros_like(true)
        item["action"] = np.concatenate([true, other], axis=0)
        result = self._transform(item)
        actions = result["actions"]
        result["actions"], result["ck_other_actions"] = actions[: len(true)], actions[len(true) :]
        if counterfactual is not None:
            tokens = self._tokenize({"prompt": counterfactual, "state": result["state"][: true.shape[-1]]})
            cf_tokens, cf_mask = tokens["tokenized_prompt"], tokens["tokenized_prompt_mask"]
        else:
            cf_tokens = np.zeros_like(result["tokenized_prompt"])
            cf_mask = np.zeros_like(result["tokenized_prompt_mask"])
        result["ck_cf_tokenized_prompt"], result["ck_cf_tokenized_prompt_mask"] = cf_tokens, cf_mask
        result["ck_labels"] = labels
        return result

    def __len__(self) -> int:
        return len(self._dataset)


class CfDemoDataset(Dataset):
    """Expert step segments packed by training/build_cf_demos.py (followed true / counterfactual step captions of
    eval/cf_expert.py), as raw LeRobot items: three 240x320 cameras (CHW uint8, the eval resolution), state = qpos,
    action chunk = the next qpos (collect convention action[t] = qpos[t+1]), held at the segment's last frame, and
    prompt = the step caption. `cf_check` (popped by StepCheckDataset, dropped by the repack transform otherwise)
    carries the step progress / done labels, one negative caption (a caption of the same step this segment does not
    follow) and the chunk of another segment from the same start state at the same step time, its arm joints shifted
    to start from the current state (grippers absolute). Draws use fresh OS entropy.
    """

    CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")

    def __init__(self, path: str, action_horizon: int, done_within: int, gripper_dims,
                 sibling_negative: bool = False, sibling_min_diff: float = 0.01):
        import json

        self._path, self._horizon, self._done_within = path, action_horizon, done_within
        self._gripper = list(gripper_dims)
        self._sibling_negative = sibling_negative
        self._sibling_min_diff = sibling_min_diff
        self._segments = json.loads(open(os.path.join(path, "segments.json")).read())
        self._state = np.load(os.path.join(path, "state.npy"))
        episodes = os.environ.get("EAE_CF_EPISODES")
        self._episode_range = None
        if episodes is not None:
            import re

            matched = re.fullmatch(r"(\d+)-(\d+)", episodes)
            if matched is None or int(matched[1]) > int(matched[2]):
                raise ValueError(f"EAE_CF_EPISODES must be lo-hi with 0 <= lo <= hi: {episodes!r}")
            lo, hi = self._episode_range = (int(matched[1]), int(matched[2]))
            self._segments = [s for s in self._segments if lo <= s["episode"] <= hi]
            if not self._segments:
                raise ValueError(f"EAE_CF_EPISODES={episodes} selected no CF segments")
            self._frames = np.concatenate([np.arange(s["lo"], s["hi"], dtype=np.int64) for s in self._segments])
        else:
            # Identity mapping preserves the original unfiltered frame indices.
            self._frames = np.arange(len(self._state), dtype=np.int64)
        self._seg_of = np.zeros(len(self._state), dtype=np.int64)
        self._groups = {}
        for i, s in enumerate(self._segments):
            self._seg_of[s["lo"] : s["hi"]] = i
            self._groups.setdefault(s["group"], []).append(i)
        for group, ids in self._groups.items():
            if len({self._segments[i]["episode"] for i in ids}) != 1:
                raise ValueError(f"CF sibling group spans multiple episodes: {group}")
        self._images = None

    def _chunk(self, s, t):
        return self._state[np.minimum(np.arange(s["lo"] + t + 1, s["lo"] + t + 1 + self._horizon), s["hi"] - 1)]

    def __getitem__(self, index: SupportsIndex) -> dict:
        if self._images is None:
            # opened lazily so every spawned worker maps the file itself
            self._images = np.load(os.path.join(self._path, "images.npy"), mmap_mode="r")
        rng = np.random.default_rng()
        frame = int(self._frames[index.__index__()])
        s = self._segments[self._seg_of[frame]]
        t = frame - s["lo"]
        item = {f"observation.images.{name}": np.ascontiguousarray(self._images[frame, c].transpose(2, 0, 1))
                for c, name in enumerate(self.CAMERAS)}
        item.update({"observation.state": self._state[frame].copy(), "action": self._chunk(s, t), "prompt": s["caption"]})
        negative = s["negatives"][rng.integers(len(s["negatives"]))] if s["negatives"] else None
        other = None
        kind = 6 if negative is not None else 0
        siblings = [i for i in self._groups[s["group"]] if self._segments[i] is not s]
        if siblings:
            o = self._segments[siblings[rng.integers(len(siblings))]]
            u = min(t, o["hi"] - o["lo"] - 1)
            other = self._chunk(o, u)
            joints = np.ones(other.shape[-1], dtype=bool)
            joints[self._gripper] = False
            other[:, joints] += self._state[frame, joints] - self._state[o["lo"] + u, joints]
            if self._sibling_negative:
                own = self._chunk(s, t)
                diff = float(np.abs(other[:, joints] - own[:, joints]).mean())
                negative = o["caption"]
                kind = 5 if diff > self._sibling_min_diff and o["caption"] != s["caption"] else 7
                if kind == 7:
                    # Equivalent actions/captions must not be contradictory check-head negatives.
                    negative = None
        item["cf_check"] = dict(progress=t / (s["hi"] - s["lo"]), done=float(s["hi"] - frame <= self._done_within),
                                negative=negative, other=other, kind=kind)
        return item

    def __len__(self) -> int:
        return len(self._frames)


class MixtureDataset(Dataset):
    """`base` followed by `extra` repeated so that extra makes up `fraction` of the indices."""

    def __init__(self, base: Dataset, extra: Dataset, fraction: float):
        if not 0 < fraction < 1:
            raise ValueError(f"Mixture fraction must be in (0, 1): {fraction}")
        self._base, self._extra = base, extra
        self._len = int(round(len(base) / (1 - fraction)))

    def __getitem__(self, index: SupportsIndex) -> dict:
        i = index.__index__()
        n = len(self._base)
        return self._base[i] if i < n else self._extra[(i - n) % len(self._extra)]

    def __len__(self) -> int:
        return self._len


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    cf_demos = os.environ.get("EAE_CF_DEMOS")
    if cf_demos:
        extra = CfDemoDataset(cf_demos, action_horizon, model_config.ck_done_within, model_config.fs_gripper_dims,
                              sibling_negative=model_config.ck_sibling_negative,
                              sibling_min_diff=model_config.ck_sibling_min_diff)
        dataset = MixtureDataset(dataset, extra, float(os.environ["EAE_CF_FRACTION"]))

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        filter_dict_path=data_config.filter_dict_path,
    )


def transform_dataset(
    dataset: Dataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    model_config: _model.BaseModelConfig | None = None,
) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    transforms = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    offsets = getattr(model_config, "fs_offsets", ())
    if getattr(model_config, "ck_queries", 0) and data_config.repo_id != "fake":
        if offsets:
            raise NotImplementedError("Foresight targets and step check inputs together are not wired up.")
        steps_dir, lowdim = os.environ.get("EAE_STEPS_DIR"), os.environ.get("EAE_LOWDIM")
        if not steps_dir or not lowdim:
            raise ValueError("Step check training requires EAE_STEPS_DIR and EAE_LOWDIM.")
        return StepCheckDataset(dataset, transforms, model_config, steps_dir, lowdim)
    if offsets and data_config.repo_id != "fake":
        features_dir = os.environ.get("EAE_FEATURES_DIR")
        if not features_dir:
            raise ValueError("EAE foresight training requires EAE_FEATURES_DIR.")
        return ForesightTargetDataset(dataset, transforms, offsets, features_dir)
    return TransformedDataset(dataset, transforms)


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, model_config=model_config)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
