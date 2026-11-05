"""Frozen language intervention; never changes observation, state or noise."""
import hashlib
import json
from pathlib import Path

CONDITIONS = ('original', 'empty', 'wrong')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    value = json.loads(Path(path).read_text())
    if value['protocol'] != 'blind_prompt_20261105_v1' or len(value['scenes']) != 80:
        raise ValueError('Unexpected prompt intervention panel')
    return value


def intervene(request, condition, task, manifest):
    if condition not in CONDITIONS:
        raise ValueError('Unknown prompt condition')
    if condition == 'original':
        return request
    # Keep images, proprioception and explicit policy noise byte-identical.
    # State tokenization happens later in the existing policy input transform.
    out = dict(request)
    out['lang'] = '' if condition == 'empty' else manifest['wrong_map'][task]['language']
    return out


def scene_key(scene):
    return scene['task'], scene['episode']


def bind_scene(scene, manifest, condition):
    expected = next((x for x in manifest['scenes'] if scene_key(x) == scene_key(scene)), None)
    if expected is None or any(scene.get(k) != expected[k] for k in ('seed', 'language')):
        raise ValueError('Native E1 scene differs from the frozen panel')
    return dict(scene, prompt_condition=condition,
                requested_language=intervene({'lang': scene['language']}, condition, scene['task'], manifest)['lang'],
                wrong_task=manifest['wrong_map'][scene['task']]['target_task'] if condition == 'wrong' else None)
