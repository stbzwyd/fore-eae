"""Opt-in CE auxiliary over existing annotated base frames, main FM unchanged."""
import dataclasses
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fixed_text_ce_20261027 import pack_fixed, fixed_subtask_ce


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_dataset_from_loader(original):
    """Reuse the already initialized raw base object, not a second LeRobot load."""
    transformed = original._data_loader.torch_loader.dataset
    dataset = transformed._dataset
    if not hasattr(dataset, '_base') or not hasattr(dataset, '_extra'):
        raise ValueError('Expected unchanged push base/CF mixture')
    return dataset._base


def annotated_frames(steps_dir, lowdim, base_length):
    episode = np.load(lowdim)['episode']
    if len(episode) != base_length:
        raise ValueError('CE base and step lowdim lengths disagree')
    ends = np.searchsorted(episode, episode, side='right')
    starts = np.searchsorted(episode, episode, side='left')
    captions = json.loads((Path(steps_dir) / 'captions.json').read_text())
    index = json.loads((Path(steps_dir) / 'index.json').read_text())['episodes']
    lookup = np.full(base_length, -1, np.int32)
    labels = []
    for key, steps in captions.items():
        start = index[key]['lerobot_start']
        if start != starts[start] or int(episode[start]) != index[key]['lerobot_episode']:
            raise ValueError('CE step index does not match the original base layout: ' + key)
        for step in steps:
            lo, hi = start + step['start'], min(start + step['end'], int(ends[start]))
            if hi <= lo:
                continue
            lookup[lo:hi] = len(labels)
            labels.append(dict(key=key, caption=step['caption'], lo=lo, hi=hi))
    eligible = np.flatnonzero(lookup >= 0)
    if not len(eligible):
        raise ValueError('No executed base steps available for CE')
    return eligible, lookup, labels


class AnnotatedBaseStream:
    """Additional fixed-size image/text forward; not claimed as main-batch CE."""
    def __init__(self, original, *, batch_size, seed, sharding, trace_dir,
                 steps_dir, lowdim, question_slots=192, answer_slots=32):
        from openpi import transforms
        from openpi.models.tokenizer import PaligemmaTokenizer
        if batch_size < 1 or batch_size % jax.device_count():
            raise ValueError('CE batch must be divisible by the GPU count')
        self.dataset = base_dataset_from_loader(original)
        self.frames, self.lookup, self.labels = annotated_frames(steps_dir, lowdim, len(self.dataset))
        self.batch_size, self.sharding = batch_size, sharding
        self.rng = np.random.default_rng(seed)
        self.order, self.cursor, self.epoch = np.arange(len(self.frames)), len(self.frames), -1
        self.count = 0
        config = original.data_config()
        self.transform = transforms.compose([
            *config.repack_transforms.inputs, *config.data_transforms.inputs,
            transforms.Normalize(config.norm_stats, use_quantiles=config.use_quantile_norm),
            *config.model_transforms.inputs])
        self.tokenizer = PaligemmaTokenizer()._tokenizer
        self.question_slots, self.answer_slots = question_slots, answer_slots
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace = (trace_dir / 'ce_fetched_batches.jsonl').open('x', buffering=1)
        receipt = dict(aux_source='Independent annotated ORIGINAL BASE frames already in main mixture; CF excluded only from CE',
                       eligible_frames=len(self.frames), labels=len(self.labels), base_frames=len(self.dataset),
                       batch_size=batch_size, question_slots=question_slots, answer_slots=answer_slots,
                       seed=seed, step_captions_sha256=sha(Path(steps_dir)/'captions.json'),
                       step_index_sha256=sha(Path(steps_dir)/'index.json'),
                       exposure='Extra image/text forwards and label exposure; main 64 FM examples unchanged. Trace counts fetched batches, not optimizer updates.',
                       native_bos=self.tokenizer.bos_id(), native_eos=self.tokenizer.eos_id(),
                       native_tokenizer_sha256=hashlib.sha256(self.tokenizer.serialized_model_proto()).hexdigest())
        with (trace_dir / 'CE_STREAM.json').open('x') as f:
            json.dump(receipt, f, indent=2)

    def _index(self):
        if self.cursor == len(self.order):
            self.rng.shuffle(self.order)
            self.cursor, self.epoch = 0, self.epoch + 1
        frame = int(self.frames[self.order[self.cursor]])
        self.cursor += 1
        return frame

    def next(self):
        from openpi.models.model import Observation
        frames = [self._index() for _ in range(self.batch_size)]
        rows, tasks, captions = [], [], []
        for frame in frames:
            item = dict(self.dataset[frame])
            if int(item['index']) != frame:
                raise ValueError('CE frame lookup differs from base global index')
            tasks.append(str(item['prompt']))
            captions.append(self.labels[int(self.lookup[frame])]['caption'])
            rows.append(self.transform(item))
        stacked = jax.tree.map(lambda *xs: np.stack(xs), *rows)
        obs = Observation.from_dict(stacked)
        batch = pack_fixed(self.tokenizer, tasks, np.asarray(obs.state), captions,
                           question_slots=self.question_slots, answer_slots=self.answer_slots)
        self.trace.write(json.dumps(dict(fetched_batch=self.count, epoch=self.epoch, frames=frames,
                                        target_tokens=int(batch.target_valid.sum()))) + '\n')
        self.count += 1
        value = (obs, batch)
        if self.sharding is None:
            return jax.tree.map(jnp.asarray, value)
        return jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.sharding, x), value)


class AugmentedLoader:
    def __init__(self, original, stream):
        self.original, self.stream = original, stream

    def data_config(self):
        return self.original.data_config()

    def __iter__(self):
        for main in self.original:
            yield dict(main=main, text=self.stream.next())


def text_auxiliary_loss(model, observation, text_batch, rng, *, train=True):
    from openpi.models import model as base
    observation = base.preprocess_observation(rng, observation, train=train)
    embeddings, masks = [], []
    for name, image in observation.images.items():
        tokens, _ = model.PaliGemma.img(image, train=False)
        embeddings.append(tokens)
        masks.append(jnp.broadcast_to(observation.image_masks[name][:, None], tokens.shape[:2]))
    return fixed_subtask_ce(model.PaliGemma.llm, text_batch,
                            jnp.concatenate(embeddings, axis=1), jnp.concatenate(masks, axis=1))


def joint_loss(model, rng, main, text, *, ce_weight):
    obs, actions = main
    original, metrics = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    ce, ce_metrics = text_auxiliary_loss(model, *text, jax.random.fold_in(rng, 33017), train=True)
    return jnp.mean(original) + ce_weight * ce, dict(metrics, **ce_metrics, text_ce_weight=jnp.asarray(ce_weight))


def install(train_module, *, ce_weight, ce_batch_size, trace_dir, steps_dir, lowdim,
            question_slots=192, answer_slots=32):
    if ce_weight <= 0:
        raise ValueError('E3 exploration requires a positive CE weight')
    original_create = train_module._data_loader.create_data_loader
    def create(config, **kwargs):
        original = original_create(config, **kwargs)
        stream = AnnotatedBaseStream(original, batch_size=ce_batch_size, seed=config.seed + 33017,
                                     sharding=kwargs.get('sharding'), trace_dir=trace_dir,
                                     steps_dir=steps_dir, lowdim=lowdim,
                                     question_slots=question_slots, answer_slots=answer_slots)
        return AugmentedLoader(original, stream)
    train_module._data_loader.create_data_loader = create
    nnx, optax, nnx_utils = train_module.nnx, train_module.optax, train_module.nnx_utils
    def step(config, rng, state, batch):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        def loss_fn(model, rng, main, text):
            return joint_loss(model, rng, main, text, ce_weight=ce_weight)
        diff_state = nnx.DiffState(0, config.trainable_filter)
        train_rng = jax.random.fold_in(rng, state.step)
        (loss, metrics), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
            model, train_rng, batch['main'], batch['text'])
        params = state.params.filter(config.trainable_filter)
        updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
        nnx.update(model, optax.apply_updates(params, updates))
        new_params = nnx.state(model)
        new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
        if state.ema_decay is not None:
            new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params, new_params))
        kernels = nnx.state(model, nnx.All(nnx.Param,
            nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
            lambda _, x: x.value.ndim > 1))
        return new_state, dict(loss=loss, grad_norm=optax.global_norm(grads),
                               param_norm=optax.global_norm(kernels), **metrics)
    train_module.train_step = step
