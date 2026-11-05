"""Run unchanged E1 simulation, replacing only client request language."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from _runtime_imports import prepare
prepare()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from protocol import bind_scene, intervene, load_manifest, scene_key, sha


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--prompt-manifest', type=Path, required=True)
    p.add_argument('--prompt-condition', choices=('original', 'empty', 'wrong'), required=True)
    own, native_args = p.parse_known_args()
    manifest = load_manifest(own.prompt_manifest)
    import numpy as np
    import eae_run as native
    sys.path.insert(0, str(native.OFFICIAL))
    import run_native
    original_load = run_native.load_runtime
    original_scenes = native.scenes
    state = {'scene': None, 'spec': None, 'checked': False}
    video_keys = {(x['task'], x['episode']) for x in manifest['video_scenes']}

    class JsonProxy:
        def __getattr__(self, name): return getattr(json, name)
        def loads(self, text, *a, **kw):
            value = json.loads(text, *a, **kw)
            if isinstance(value, dict) and 'checkpoint' in value and 'tasks' in value and 'out' in value:
                state['spec'] = value
            return value

    def scenes(tasks, episodes, panel_dir=None):
        for scene in original_scenes(tasks, episodes, panel_dir):
            scene = bind_scene(scene, manifest, own.prompt_condition)
            state['scene'] = scene
            # Retain videos for ten fixed scene IDs under wrong prompts in
            # every model, allowing qualitative comparisons on the same IDs.
            state['spec']['video'] = own.prompt_condition == 'wrong' and scene_key(scene) in video_keys
            yield scene

    def load_runtime(*a, **kw):
        ev, video, official = original_load(*a, **kw)
        Base = ev.WebsocketClientPolicy
        class Client:
            def __init__(self, *args, **kwargs): self.base = Base(*args, **kwargs)
            def __getattr__(self, name): return getattr(self.base, name)
            def predict_action(self, request):
                scene = state['scene']
                sent = intervene(request, own.prompt_condition, scene['task'], manifest)
                if own.prompt_condition == 'original' and not state['checked']:
                    # Explicit noise fixes policy sampling. Compare an actual
                    # native request against the wrapper's pass-through, not
                    # a mocked output. No action from the check is executed.
                    direct = self.base.predict_action(request)
                    wrapped = self.base.predict_action(sent)
                    if not direct.get('ok') or not wrapped.get('ok'):
                        raise RuntimeError('Original request identity probe failed at server')
                    aa = np.asarray(direct['data']['actions'])
                    bb = np.asarray(wrapped['data']['actions'])
                    delta = float(np.max(np.abs(aa-bb)))
                    passed = aa.shape == bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all() and delta <= 1e-6
                    receipt = dict(status='PASS' if passed else 'FAIL', max_abs_diff=delta,
                        identical_request_object=sent is request, task=scene['task'], episode=scene['episode'],
                        noise_sha256=hashlib.sha256(np.asarray(request['noise']).tobytes()).hexdigest(),
                        manifest_sha256=sha(own.prompt_manifest), tested='real first action chunk, same explicit noise')
                    out = Path(state['spec']['out'])/scene['task']/f"episode{scene['episode']:03d}"
                    native.atomic(out/'ORIGINAL_IDENTITY.json', receipt)
                    if not passed: raise RuntimeError('Original wrapper changed first action chunk')
                    state['checked'] = True
                    return wrapped
                return self.base.predict_action(sent)
        class EvalProxy:
            WebsocketClientPolicy = Client
            def __getattr__(self, name): return getattr(ev, name)
        return EvalProxy(), video, official

    native.json = JsonProxy()
    native.scenes = scenes
    run_native.load_runtime = load_runtime
    sys.argv = [str(HERE/'worker.py'), *native_args]
    native.main()


if __name__ == '__main__': main()
