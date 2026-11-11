"""Serve the pinned official JAX EMA pi05 checkpoint through unchanged transforms."""
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from common50 import HERE,RUN,FORE,CHECKPOINT,REPO_ID,MODE,PORT,atomic,sha,source_check,JOB


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--port',type=int,default=PORT); parser.add_argument('--ready',type=Path,required=True)
    args=parser.parse_args(); source_check()
    assert args.checkpoint.resolve() == CHECKPOINT
    assert args.port == PORT
    registration=json.loads((HERE/'official_registration.json').read_text())
    norm=CHECKPOINT/'assets'/REPO_ID/'norm_stats.json'
    assert sha(norm) == registration['norm_stats_sha256']
    assert (CHECKPOINT/'params').is_dir() and not (CHECKPOINT/'model.safetensors').exists()
    if JOB['model'] == 'B0':
        sys.path.insert(0,str(RUN.parent/'20261019_pi05_control_confirmation/training'))
        import official_config
        official_config.prepare_imports()
        _,cfg=official_config.build_config(fsdp_devices=4)
    else:
        sys.path.insert(0,str(RUN/'training'))
        import eae_config
        sys.path.insert(0,str(RUN/'training/scaleup_20261104'))
        import serve_scale
        serve_scale.install(JOB['interface'])
        _,cfg=eae_config.build_config(variant='check',exp_name='exec25_oldscene_diagnostic')
    # CraftDataFactory keeps the original dataset factory in .base.
    factory = cfg.data
    while not hasattr(factory, 'repo_id') and hasattr(factory, 'base'):
        factory = factory.base
    assert cfg.name == 'pi05_aloha_full_base' and factory.repo_id == REPO_ID
    from openpi.policies import policy_config
    sys.path.insert(0,str(RUN.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'))
    from official_adapter import Adapter
    # The actual cfg already owns repo_id/asset_id. Passing robotwin_repo_id to
    # the old upstream function attempts mutation of a frozen DataConfig.
    policy=policy_config.create_trained_policy(cfg,CHECKPOINT,sample_kwargs={'num_steps':10})
    sys.path.insert(0,str(FORE/'starvla'))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    import websockets.asyncio.server
    metadata=dict(mode=MODE,checkpoint=str(CHECKPOINT),step=JOB['checkpoint_step'],control_dim=14,state_dim=14,cameras=3,
        horizon=50,execute_steps=25,denoise_steps=10,policy_source='official_openpi_jax_ema',
        normalization_source=str(norm),norm_stats_sha256=sha(norm),
        output_contract='official_unnormalize_absolute_actions14',custom_padding_constraint=False,smoothing=False,
        source_receipt_sha256=sha(HERE/'official_launcher_ready.json'),
        registration_sha256=sha(HERE/'official_registration.json'),visible_gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    class Server(WebsocketPolicyServer):
        async def run(self):
            async with websockets.asyncio.server.serve(self._handler,self._host,self._port,
                    compression=None,max_size=None,ping_timeout=None) as server:
                atomic(args.ready,dict(ready=True,model_loaded=True,first_inference_not_yet_executed=True,
                    pid=os.getpid(),metadata=metadata))
                await server.serve_forever()
    Server(Adapter(policy),host='127.0.0.1',port=args.port,metadata=metadata).serve_forever()


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,force=True);main()
