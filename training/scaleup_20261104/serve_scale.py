"""Serve either new scale-up arm via existing EAE protocol, ordinary sampling.

--interface raw_prefix|bottleneck is consumed here; remaining flags match
eval/eae_serve.py. Both arms reject op=score. E0 uses --select first.
"""
import argparse
import dataclasses
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'training/loss_variants'))
from craft_model_20261031 import add_craft_to_train_config, install_observation_adapter
from scale_model import ScaleModelConfig


def install(interface):
    original = eae_config.build_config
    def build(*args, **kwargs):
        native, cfg = original(*args, **kwargs)
        cfg = add_craft_to_train_config(cfg, base_init=False, craft_fm_only=True)
        model = ScaleModelConfig(**dataclasses.asdict(cfg.model), scale_interface=interface)
        model = dataclasses.replace(model, ck_nce_w=0., ck_progress_w=0., ck_done_w=0., ck_pc_w=0.)
        cfg = dataclasses.replace(cfg, model=model)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return native, cfg
    eae_config.build_config = build
    install_observation_adapter()


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--interface', choices=['raw_prefix', 'bottleneck'], required=True)
    args, rest = p.parse_known_args()
    install(args.interface)
    sys.path.insert(0, str(ROOT/'eval'))
    import eae_serve
    old = eae_serve.EaeAdapter.predict_action
    def predict_action(self, image, state, lang, noise=None, op='infer', **kwargs):
        if op == 'score':
            raise ValueError('Scale-up pure FM has no trained checker; use ordinary sampling')
        result = old(self, image, state, lang, noise=noise, op=op, **kwargs)
        if isinstance(result, dict):
            result['trained_check_head'] = False
            result['scale_interface'] = args.interface
        return result
    eae_serve.EaeAdapter.predict_action = predict_action
    # The old server equates ck_queries(data switch) with a trained checker.
    # Correct only this new service's public metadata, without editing it.
    sys.path.insert(0, str(eae_config.RUN.parents[2]/'starvla'))
    from deployment.model_server.tools import websocket_policy_server as websocket
    original_server = websocket.WebsocketPolicyServer
    class ScaleServer(original_server):
        def __init__(self, *values, **kwargs):
            metadata = kwargs.get('metadata')
            if metadata is not None:
                metadata.update(check=False, trained_check_head=False,
                                scale_interface=args.interface, training_objective='FM_only')
            super().__init__(*values, **kwargs)
    websocket.WebsocketPolicyServer = ScaleServer
    sys.argv = [sys.argv[0], *rest]
    eae_serve.main()


if __name__ == '__main__':
    main()
