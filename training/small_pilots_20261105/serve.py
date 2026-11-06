"""Pilot-specific EAE server; --arm m2|weighted plus existing eae_serve flags."""
import argparse
import dataclasses
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
# H20's old code/pi05 mirror predates the accepted evaluation snapshot. Use
# exactly the same OpenPI source as the FM/split-query comparison services.
snapshot = ROOT/'eval/craft_h20_20261101/openpi_snapshot'
if (HERE/'openpi_source').is_dir():
    eae_config.POLICY = HERE/'openpi_source'
elif snapshot.is_dir():
    eae_config.POLICY = snapshot
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'training/loss_variants'))
from craft_model_20261031 import add_craft_to_train_config, install_observation_adapter
from pilot_model import CompressionOnlyConfig


def install(arm):
    original = eae_config.build_config
    def build(*args, **kwargs):
        native, cfg = original(*args, **kwargs)
        cfg = add_craft_to_train_config(cfg, base_init=False, craft_fm_only=True)
        cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,ck_nce_w=0.,ck_progress_w=0.,ck_done_w=0.,ck_pc_w=0.))
        if arm in ('m2','c'):
            cfg = dataclasses.replace(cfg, model=CompressionOnlyConfig(**dataclasses.asdict(cfg.model)))
        elif arm=='p':
            sys.path.insert(0,str(ROOT/'training/scaleup_20261104'))
            from scale_model import ScaleModelConfig
            cfg=dataclasses.replace(cfg,model=ScaleModelConfig(**dataclasses.asdict(cfg.model),scale_interface='raw_prefix'))
        elif arm=='s':
            sys.path.insert(0,str(ROOT/'training/sep2x2_20261105'))
            from seponly_model import SeparationOnlyConfig,SeparationDataFactory
            cfg=dataclasses.replace(cfg,model=SeparationOnlyConfig(**dataclasses.asdict(cfg.model)),data=SeparationDataFactory(cfg.data))
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return native, cfg
    eae_config.build_config = build
    install_observation_adapter()
    if arm=='s':
        sys.path.insert(0,str(ROOT/'training/sep2x2_20261105'))
        from seponly_model import install_observation_adapter as install_sep
        install_sep()


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--arm', choices=['m2', 'weighted'], required=True)
    a, rest = p.parse_known_args()
    if '--checkpoint' in rest:
        cp=rest[rest.index('--checkpoint')+1]
        for short,long in [('p','plain'),('c','componly'),('s','seponly')]:
            if 'sep2x2_20261105_'+long+'_s42/' in cp:a.arm=short
    install(a.arm)
    sys.path.insert(0, str(ROOT/'eval'))
    import eae_serve
    native_predict = eae_serve.EaeAdapter.predict_action
    def predict(self, image, state, lang, noise=None, op='infer', **kwargs):
        if op == 'score':
            raise ValueError('FM-only pilots do not have a trained checker')
        result = native_predict(self, image, state, lang, noise=noise, op=op, **kwargs)
        if isinstance(result, dict):
            result.update(trained_check_head=False, small_pilot_arm=a.arm)
        return result
    eae_serve.EaeAdapter.predict_action = predict
    sys.path.insert(0, str(eae_config.RUN.parents[2]/'starvla'))
    from deployment.model_server.tools import websocket_policy_server as websocket
    native_server = websocket.WebsocketPolicyServer
    class PilotServer(native_server):
        def __init__(self, *args, **kwargs):
            if kwargs.get('metadata') is not None:
                kwargs['metadata'].update(check=False, trained_check_head=False,
                                          small_pilot_arm=a.arm, training_objective='FM_only')
            super().__init__(*args, **kwargs)
    websocket.WebsocketPolicyServer = PilotServer
    sys.argv = [sys.argv[0], *rest]
    eae_serve.main()


if __name__ == '__main__':
    main()
