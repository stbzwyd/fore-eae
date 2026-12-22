"""Small real training pack for full-size50-step wiring smoke, not a dataset benchmark."""
import io
import json
from pathlib import Path
import numpy as np


def read_raw(pack_path, dataset_root):
    import pyarrow.parquet as pq
    from PIL import Image
    with np.load(pack_path, allow_pickle=False) as source:
        p = {k: source[k] for k in source.files}
    n = len(p['global_indices'])
    if p['actions'].shape != (n, 50, 14) or p['state'].shape != (n, 14):
        raise ValueError('Expected raw state14 and action50x14')
    if p['current_features'].shape != (n, 3, 2048) or p['future_features'].shape != (n, 3, 2048):
        raise ValueError('Expected frozen three-camera feature targets')
    if p['future_valid'].shape != (n,):
        raise ValueError('Same-episode future mask missing')
    if any(not str(x).strip() for x in p['captions']):
        raise ValueError('Smoke uses nonempty original task prompts')
    cameras = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
    items = [None]*n
    for episode in sorted(set(map(int, p['lerobot_episode']))):
        path = Path(dataset_root)/f'data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet'
        cols = ['observation.images.'+c for c in cameras]
        table = pq.read_table(path, columns=cols+['observation.state', 'action', 'index'])
        states = np.asarray(table['observation.state'].to_pylist(), np.float32)
        actions = np.asarray(table['action'].to_pylist(), np.float32)
        for i in np.flatnonzero(p['lerobot_episode'] == episode):
            frame = int(p['frame_in_episode'][i])
            if int(table['index'][frame].as_py()) != int(p['global_indices'][i]):
                raise ValueError('Global/local frame mapping differs')
            if not np.array_equal(states[frame], p['state'][i]):
                raise ValueError('Raw state differs from real source parquet')
            chunk = actions[np.minimum(np.arange(frame, frame+50), len(actions)-1)]
            if not np.array_equal(chunk, p['actions'][i]):
                raise ValueError('Raw H50 actions differ from source parquet')
            row = {'observation.state': p['state'][i], 'action': p['actions'][i],
                   'prompt': str(p['captions'][i])}
            for c in cameras:
                encoded = table['observation.images.'+c][frame].as_py()
                if not isinstance(encoded, dict) or encoded.get('bytes') is None:
                    raise ValueError('Expected embedded original RGB bytes')
                row['observation.images.'+c] = np.asarray(Image.open(io.BytesIO(encoded['bytes'])).convert('RGB')).transpose(2, 0, 1)
            row['fs_target'] = (p['future_features'][i].astype(np.float32)-p['current_features'][i].astype(np.float32))[None]
            row['fs_valid'] = np.asarray([p['future_valid'][i]], np.float32)
            items[i] = row
    return items, p['global_indices']


class SmokeLoader:
    def __init__(self, config, pack, dataset_root, sharding, trace):
        import jax
        from openpi import transforms
        self.config, self.sharding = config, sharding
        self._data_config = dc = config.data.create(config.assets_dirs, config.model)
        transform = transforms.compose([*dc.repack_transforms.inputs, *dc.data_transforms.inputs,
            transforms.Normalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm),
            *dc.model_transforms.inputs])
        raw, self.indices = read_raw(pack, dataset_root)
        self.rows = []
        for row in raw:
            result = transform(row)
            result['fs_target'], result['fs_valid'] = row['fs_target'], row['fs_valid']
            self.rows.append(result)
        self.rng = np.random.default_rng(config.seed)
        self.order, self.cursor = np.arange(len(self.rows)), len(self.rows)
        self.trace = Path(trace).open('x', buffering=1)
        self.count = 0

    def data_config(self):
        return self._data_config

    def __iter__(self):
        import jax
        from openpi.models.model import Observation
        while True:
            chosen = []
            for _ in range(self.config.batch_size):
                if self.cursor == len(self.order):
                    self.rng.shuffle(self.order); self.cursor = 0
                chosen.append(int(self.order[self.cursor])); self.cursor += 1
            value = jax.tree.map(lambda *xs: np.stack(xs), *[self.rows[i] for i in chosen])
            result = (Observation.from_dict(value), value['actions'])
            result = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.sharding, x), result)
            self.trace.write(json.dumps(dict(returned_batch=self.count,
                global_indices=[int(self.indices[i]) for i in chosen]))+'\n')
            self.count += 1
            yield result
