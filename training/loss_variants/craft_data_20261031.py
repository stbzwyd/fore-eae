"""CRAFT training-only references, added after the unchanged StepCheck pipeline."""
from __future__ import annotations

from collections import Counter, defaultdict
import dataclasses
import json
from pathlib import Path
import re
import numpy as np

from openpi import transforms as tr
from openpi.training import data_loader as dl

NativeStepCheckDataset = dl.StepCheckDataset
KINDS = ('motion', 'arm', 'object')


def label(frames, task):
    return tuple((f['arm'], f['verb'], f.get('obj') if f.get('obj') not in (None, 'object')
                  else task+':object') for f in frames)


def arm_verb(tag):
    return tuple((a, v) for a, v, _ in tag)


def verb_pair(a, b):
    return '+'.join(v for _, v, _ in a)+'>'+'+'.join(v for _, v, _ in b)


@dataclasses.dataclass(frozen=True)
class StatePrompt:
    tokenizer: object

    def __call__(self, data):
        state = self.tokenizer({'prompt': '', 'state': data['state']})
        return dict(data, craft_state_tokenized_prompt=state['tokenized_prompt'],
                    craft_state_tokenized_prompt_mask=state['tokenized_prompt_mask'])


@dataclasses.dataclass(frozen=True)
class CraftDataFactory:
    base: object

    def create(self, assets_dirs, model_config):
        data = self.base.create(assets_dirs, model_config)
        inputs = []
        for transform in data.model_transforms.inputs:
            if isinstance(transform, tr.TokenizePrompt):
                inputs.append(StatePrompt(transform))
            inputs.append(transform)
        return dataclasses.replace(data, model_transforms=dataclasses.replace(data.model_transforms, inputs=inputs))


class CaptureDataset:
    """Retain exactly the raw item consumed by the parent (including its RNG)."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.last = None

    def __getitem__(self, index):
        self.last = self.dataset[index]
        return self.last

    def __len__(self):
        return len(self.dataset)


class CraftDataset(NativeStepCheckDataset):
    def __init__(self, dataset, transforms, model_config, steps_dir, lowdim):
        super().__init__(CaptureDataset(dataset), transforms, model_config, steps_dir, lowdim)
        self._raw = dataset
        self._heldout = model_config.craft_heldout_pairs
        self.audit_last = None
        self.pool_stats = Counter()

    def _load(self):
        super()._load()
        captions = json.loads((Path(self._steps_dir)/'captions.json').read_text())
        index = json.loads((Path(self._steps_dir)/'index.json').read_text())['episodes']
        self._records, self._by_label, self._by_av = [], defaultdict(list), defaultdict(list)
        self._base_records = {}
        caption_tags = defaultdict(set)
        source = self._raw._base if isinstance(self._raw, dl.MixtureDataset) else self._raw
        while isinstance(source, dl.TransformedDataset):
            source = source._dataset
        # This is the complete item['index'] column, not an assumed identity map.
        column = np.asarray(source.hf_dataset['index'], dtype=np.int64).reshape(-1)
        if len(set(column.tolist())) != len(column) or len(column) != len(source):
            raise ValueError('Ambiguous raw global frame mapping')
        self._frame_to_raw = np.full(len(self._state), -1, np.int64)
        if column.min() < 0 or column.max() >= len(self._state):
            raise ValueError('Raw frames outside training lowdim')
        self._frame_to_raw[column] = np.arange(len(column))
        self.pool_stats['mapped_base_frames'] = len(column)
        for key, steps in captions.items():
            task, ep = key.rsplit('/', 1)
            start = index[key]['lerobot_start']
            for s in steps:
                lo, hi = start+s['start'], min(start+s['end'], self._ep_end[start])
                if hi <= lo:
                    continue
                tag = label(s['frames'], task)
                rec = dict(s, lo=lo, hi=hi, task=task, episode='base/'+key, tag=tag, source='base')
                sid = int(self._step_of[lo])
                if sid < 0 or self._steps[sid]['caption'] != s['caption']:
                    raise ValueError('Step mapping diverges from native pipeline')
                self._base_records[sid] = rec
                self._insert(rec)
                for c in [s]+s['counterfactuals']:
                    caption_tags[(task, c['caption'])].add(label(c['frames'], task))
        if isinstance(self._raw, dl.MixtureDataset):
            extra = self._raw._extra
            self._cf_to_raw = {int(f): len(self._raw._base)+i for i, f in enumerate(extra._frames)}
            source_receipts = {}
            for s in extra._segments:
                seed = s.get('seed')
                if seed is None:
                    source_path = Path(self._steps_dir).parents[2]/'eval/results'/s['source']/s['task']/f"episode{s['episode']:03d}/result.json"
                    if str(source_path) not in source_receipts:
                        source_receipts[str(source_path)] = json.loads(source_path.read_text())
                    source_result = source_receipts[str(source_path)]
                    if source_result['task'] != s['task'] or source_result['episode'] != s['episode']:
                        raise ValueError('CF provenance identity mismatch')
                    seed = source_result['seed']
                if s.get('split', 'train') != 'train' or seed < 200000:
                    raise ValueError('Non-training CF reference')
                self.pool_stats['cf_seed_verified'] += 1
                tags = caption_tags.get((s['task'], s['caption']), set())
                if len(tags) == 1:
                    tag = next(iter(tags))
                else:
                    tag = self._parse_cf(s, caption_tags)
                if not tag:
                    self.pool_stats['cf_parse_failed'] += 1
                    continue
                self._insert(dict(s, tag=tag, episode='cf/'+s['task']+'/'+str(s['episode']), source='cf'))
                self.pool_stats['cf_parsed'] += 1
        self.pool_stats['reference_steps'] = len(self._records)

    def _parse_cf(self, s, caption_tags):
        # Parse the same caption templates using their annotation object names.
        m = re.fullmatch(r'(grasp|push|press|lift) (.+) with the (left|right) arm', s['caption'])
        if not m:
            return None
        verb, obj, arm = m.groups()
        for substitute in ('grasp', 'push', 'press', 'lift'):
            tags = caption_tags.get((s['task'], f'{substitute} {obj} with the {arm} arm'), set())
            if len(tags) == 1:
                old = next(iter(tags))
                if len(old) == 1:
                    return ((arm, verb, old[0][2]),)
        return None

    def _insert(self, rec):
        self._records.append(rec)
        self._by_label[rec['tag']].append(rec)
        self._by_av[arm_verb(rec['tag'])].append(rec)

    def _tokens(self, caption, result):
        d = self._tokenize({'prompt': caption, 'state': result['state'][:14]})
        return d['tokenized_prompt'], d['tokenized_prompt_mask']

    def _frame(self, rec, frame):
        ix = int(self._frame_to_raw[frame]) if rec['source'] == 'base' else self._cf_to_raw[frame]
        if ix < 0:
            raise ValueError('Reference frame missing from training dataset')
        raw = dict(self._raw[ix])
        if rec['source'] == 'base' and int(raw['index']) != frame:
            raise ValueError('Raw index verification failed')
        raw.pop('cf_check', None)
        raw['prompt'] = rec['caption']
        return self._transform(raw)

    def _different_episode(self, rec, anchor):
        # base and CF namespaces can share the same scene: conservatively exclude task/episode aliases.
        return rec['episode'].split('/', 1)[1] != anchor['episode'].split('/', 1)[1]

    def __getitem__(self, index):
        result = super().__getitem__(index)
        raw = self._dataset.last
        rng = np.random.default_rng()
        zt = np.zeros_like(result['tokenized_prompt']); zm = np.zeros_like(result['tokenized_prompt_mask'])
        h = self._horizon
        # All samples have the same pytree. Invalid placeholders never contribute to auxiliaries.
        result.update(craft_valid=np.float32(0), craft_neg_tokenized_prompt=np.stack([zt]*3),
                      craft_neg_tokenized_prompt_mask=np.stack([zm]*3), craft_neg_valid=np.zeros(3, np.float32),
                      craft_neg_kind=np.arange(3, dtype=np.int32), craft_cf_index=np.int32(0),
                      craft_ref_valid=np.float32(0), craft_ref_match=np.int32(0),
                      craft_ref_actions=np.zeros_like(result['actions']), craft_ref_tmask=np.zeros(h, np.float32),
                      craft_anchor_tmask=np.zeros(h, np.float32), craft_pres_tokenized_prompt=zt,
                      craft_pres_tokenized_prompt_mask=zm)
        for prefix in ('pos', 'ref'):
            result['craft_'+prefix+'_images'] = result['image']
            result['craft_'+prefix+'_image_masks'] = result['image_mask']
            result['craft_'+prefix+'_state'] = result['state']
        result.update(craft_pos_tokenized_prompt=zt, craft_pos_tokenized_prompt_mask=zm,
                      craft_ref_state_tokenized_prompt=result['craft_state_tokenized_prompt'],
                      craft_ref_state_tokenized_prompt_mask=result['craft_state_tokenized_prompt_mask'])
        self.audit_last = dict(valid=False, index=int(index), training=True)
        if 'cf_check' in raw or not result['ck_labels'][0]:
            return result
        frame = int(raw['index']); sid = int(self._step_of[frame]); anchor = self._base_records.get(sid)
        if anchor is None:
            return result
        progress = (frame-anchor['lo'])/(anchor['hi']-anchor['lo'])
        positives = [r for r in self._by_label[anchor['tag']] if self._different_episode(r, anchor)]
        # Candidate frame is chosen at the same relative phase, subject to < .2 quantization error.
        positives = [r for r in positives if abs(int(progress*(r['hi']-r['lo']))/(r['hi']-r['lo'])-progress) < .2]
        local = [r for r in positives if r['task'] == anchor['task']]
        positives = local or positives
        if not positives:
            return result
        p = positives[rng.integers(len(positives))]
        pf = min(p['hi']-1, p['lo']+int(progress*(p['hi']-p['lo'])))
        pos = self._frame(p, pf)
        result.update(craft_valid=np.float32(1), craft_pos_images=pos['image'], craft_pos_image_masks=pos['image_mask'],
                      craft_pos_state=pos['state'], craft_pos_tokenized_prompt=pos['tokenized_prompt'],
                      craft_pos_tokenized_prompt_mask=pos['tokenized_prompt_mask'],
                      craft_anchor_tmask=(frame+np.arange(h)<anchor['hi']).astype(np.float32))
        selected = {}
        for n, kind in enumerate(KINDS):
            pool = [c for c in anchor['counterfactuals'] if c['kind'] == kind
                    and verb_pair(anchor['tag'], label(c['frames'], anchor['task'])) not in self._heldout
                    and c['caption'] != anchor['caption']]
            if pool:
                c = pool[rng.integers(len(pool))]; selected[n] = c
                tokens, mask = self._tokens(c['caption'], result)
                result['craft_neg_tokenized_prompt'][n] = tokens
                result['craft_neg_tokenized_prompt_mask'][n] = mask
                result['craft_neg_valid'][n] = 1
        other = [self._steps[j]['caption'] for j in self._siblings[sid] if j != sid]
        pres = anchor['caption'] + (', then '+other[rng.integers(len(other))] if other else '')
        result['craft_pres_tokenized_prompt'], result['craft_pres_tokenized_prompt_mask'] = self._tokens(pres, result)
        audit = dict(valid=True, training=True, index=int(index), frame=frame, anchor_episode=anchor['episode'],
                     positive_episode=p['episode'], progress=progress, positive_progress=(pf-p['lo'])/(p['hi']-p['lo']),
                     negatives=[dict(kind=KINDS[n], pair=verb_pair(anchor['tag'], label(c['frames'], anchor['task'])))
                                for n, c in selected.items()], ref_match=0)
        if selected:
            n = int(rng.choice(list(selected))); c = selected[n]; tag = label(c['frames'], anchor['task'])
            result['craft_cf_index'] = np.int32(n)
            refs = self._by_label.get(tag, []); match = 1
            if not refs and KINDS[n] == 'motion':
                refs = self._by_av.get(arm_verb(tag), []); match = 2
            different = [r for r in refs if self._different_episode(r, anchor)]
            refs = different or refs
            audit['cf_pair'] = verb_pair(anchor['tag'], tag)
            if refs:
                ref = refs[rng.integers(len(refs))]
                rf = int(rng.integers(ref['lo'], max(ref['lo']+1, ref['lo']+int(.6*(ref['hi']-ref['lo'])))))
                r = self._frame(ref, rf)
                result.update(craft_ref_valid=np.float32(1), craft_ref_match=np.int32(match),
                              craft_ref_images=r['image'], craft_ref_image_masks=r['image_mask'], craft_ref_state=r['state'],
                              craft_ref_state_tokenized_prompt=r['craft_state_tokenized_prompt'],
                              craft_ref_state_tokenized_prompt_mask=r['craft_state_tokenized_prompt_mask'],
                              craft_ref_actions=r['actions'], craft_ref_tmask=(rf+np.arange(h)<ref['hi']).astype(np.float32))
                audit.update(ref_match=match, ref_episode=ref['episode'], ref_source=ref['source'], ref_frame=rf)
        self.audit_last = audit
        return result


def install_data_adapter():
    dl.StepCheckDataset = CraftDataset

