"""New-root data launcher; preserves the original EAE launcher/model/loader.

--mode plan is stdlib-only, read-only and never imports the training stack.
Default inspect uses CPU. Train is explicit and requires data readiness receipts;
the external queue additionally owns GPU/recovery/smoke release gates.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
REPO='fore/robotwin2_clean50x50_official_pi05'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('plan','inspect','train'),default='inspect')
    p.add_argument('--lerobot-home',type=Path,required=True)
    p.add_argument('--dataset-cache',type=Path,required=True)
    a,forward=p.parse_known_args()
    if forward and forward[0]=='--':forward=forward[1:]
    normalized=[];modes=[];i=0
    while i<len(forward):
        if forward[i]=='--mode':modes.append(forward[i+1]);i+=2
        elif forward[i].startswith('--mode='):modes.append(forward[i].split('=',1)[1]);i+=1
        else:normalized.append(forward[i]);i+=1
    assert len(set(modes))<=1 and all(x in ('inspect','train') for x in modes),'Conflicting/invalid forwarded mode'
    if a.mode!='plan' and modes:assert modes[0]==a.mode,'Forwarded mode cannot override wrapper mode'
    forward=normalized
    home=a.lerobot_home.resolve();cache=a.dataset_cache.resolve()
    assert home.is_relative_to(ROOT) and cache.is_relative_to(ROOT),'New dataset/cache roots must stay in E'
    argv=['--mode',(modes[0] if modes else 'inspect') if a.mode=='plan' else a.mode]+forward
    receipt=dict(protocol='eae_new_data_root_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),mode=a.mode,wrapper_sha256=sha(__file__),original_launcher_sha256=sha(ROOT/'training/eae_config.py'),lerobot_home=str(home),dataset_cache=str(cache),repo_id=REPO,forwarded_argv=argv,sampler='LEGACY_UNCHANGED',bitwise_training_path_claimed=False,old_sources_modified=False)
    if a.mode=='plan':print(json.dumps(dict(status='PLAN',network_used=False,gpu_used=False,writes=False,**receipt),indent=2));return
    ready=home.parent/'BASE_DATA_READY.json'
    if ready.exists():receipt['base_data_ready']=dict(path=str(ready),sha256=sha(ready))
    if a.mode=='train':
        assert ready.is_file() and json.loads(ready.read_text())['status']=='PASS','Base semantic readiness missing'
        if '--cf-demos' in forward:
            cf=Path(forward[forward.index('--cf-demos')+1]).resolve();cf_ready=cf/'DATA_READY.json'
            assert cf_ready.is_file() and json.loads(cf_ready.read_text())['status']=='PASS','CF readiness missing'
            receipt['cf_data_ready']=dict(path=str(cf_ready),sha256=sha(cf_ready))
    else:os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    import eae_config
    original_prepare=eae_config.prepare_imports
    def prepare_new_root():
        original_prepare()
        os.environ['HF_LEROBOT_HOME']=str(home);os.environ['HF_DATASETS_CACHE']=str(cache)
        smoke_audit=os.environ.get('EAE_SMOKE_AUDIT_DIR')
        if smoke_audit and not getattr(prepare_new_root,'_audit_installed',False):
            assert a.mode=='train','Smoke audit only observes training'
            from motion_smoke_audit import install
            install(smoke_audit)
            prepare_new_root._audit_installed=True
        loaded=sys.modules.get('lerobot.common.datasets.lerobot_dataset')
        if loaded is not None:assert Path(loaded.HF_LEROBOT_HOME).resolve()==home,'LeRobot was imported before new-root override'
    eae_config.prepare_imports=prepare_new_root
    exp=forward[forward.index('--exp-name')+1] if '--exp-name' in forward else 'unregistered'
    assert Path(exp).name==exp and exp not in ('.','..')
    receipts=ROOT/'launch_receipts';receipts.mkdir(exist_ok=True);stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    with (receipts/(stamp+'_'+exp+'_dataset_variant.json')).open('x') as f:f.write(json.dumps(receipt,indent=2)+'\n')
    return eae_config.main(argv)


if __name__=='__main__':main()
