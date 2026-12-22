"""CPU-only preregistered two-seed positive-motion-data behavior comparison."""
import argparse
import datetime as dt
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pcc_confirm_v2_20261026 as core
ROOT=Path(__file__).resolve().parents[1]
EXPS={role:'motion_data_v2_'+kind+'_s'+seed for role,kind,seed in
      [('baseline_s42','control','42'),('candidate_s42','push','42'),('baseline_s43','control','43'),('candidate_s43','push','43')]}
RUNS={role:'e0_motion_v2'+('control' if 'control' in exp else 'push')+'s'+exp[-2:]+'_dev8' for role,exp in EXPS.items()}
PANEL=ROOT/'validation/motion_confirm_20261026/frozen_primary_keys.json'
PANEL_SHA='d55951e010f4919bbb0103d880bd8d76232bb68083139736da518729a1efe81f'
PREREG=ROOT/'docs/MOTION_CONFIRM_PREREG_20261026.md'
PREREG_SHA='38691499d6686470649c532b2a919346811f307a6317e3b58dee9e8e293d6707'
CORE_SHA='1cdd9b054f3803cc5573734ac04a942a9d6e106b4e8d6926e07921a6b6b7bf30'


def panel_keys(path=PANEL):
    if core.sha256(path)!=PANEL_SHA:raise core.ProtocolReview('Frozen primary panel checksum differs')
    doc=core.read_json(path);keys=[tuple(k) for k in doc['keys']]
    if len(keys)!=174 or len(set(keys))!=174 or keys!=sorted(keys):raise core.ProtocolReview('Invalid frozen primary keyset')
    return keys


def primary_statistics(arms,keys):
    # First validate the full original 290-row eligibility across all four arms.
    full,eligibility=core.validate_panel(arms)
    if not set(keys).issubset(full):raise core.ProtocolReview('Frozen grasp→push keys lost from full motion panel')
    for role,arm in arms.items():
        for key in keys:
            rec=arm[key]
            if rec.get('motion_pair')!='grasp->push':raise core.ProtocolReview('Frozen primary instruction pair changed')
    stats=core.cluster_statistics(keys,[[arms[role][key]['motion_follow'] for role in RUNS] for key in keys])
    if stats['status']=='NEGATIVE':stats['status']='BELOW_MEANINGFUL_GAIN'
    return dict(primary=stats,full_motion_secondary=core.cluster_statistics(full,[[arms[role][key]['motion_follow'] for role in RUNS] for key in full]),eligibility=eligibility)


def assess(results_root):
    # These assignments affect this new process only; frozen PCC source stays intact.
    core.RUNS=RUNS;core.EXPERIMENTS=EXPS
    report=dict(protocol='motion_positive_data_behavior_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),runs=RUNS,experiments=EXPS,scope='Conditional on two trained seeds42/43 and fixeddev8; no population seed-variance claim. Independentep20-39 follow-up requires a separately frozen evaluation registration.',primary_n=174)
    if core.sha256(PREREG)!=PREREG_SHA or core.sha256(core.__file__)!=CORE_SHA:raise core.ProtocolReview('Frozen protocol/statistics source checksum differs')
    keys=panel_keys()
    inventory,problems,raw=core.preflight(results_root);report['inventory']=inventory
    report['sources']={str(p):core.sha256(p) for p in [Path(__file__),Path(core.__file__),PANEL,PREREG]}
    if problems:return dict(report,status='WAITING_DATA',problems=problems)
    # Raw weights are never loaded; only already saved trajectories/JSON.
    helpers={str(ROOT/'eval'/name):core.sha256(ROOT/'eval'/name) for name in core.HELPERS}
    before={str(p):core.sha256(p) for p in raw}
    e0=importlib.import_module('e0_v11');cal=core.read_json(results_root/'e0_v11/b0_grasp_p90.json')
    payload={k:v for k,v in cal.items() if k!='calibration_sha256'}
    if hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()!=cal.get('calibration_sha256'):raise core.ProtocolReview('Calibration mismatch')
    p90={t:r['p90'] for t,r in cal['tasks'].items()}
    expert=e0.expert_outcomes([str((results_root/core.EXPERT).resolve())]);arms={};diagnostics={}
    for role,name in RUNS.items():
        arms[role],diagnostics[role]=e0.load(str((results_root/name).resolve()),expert,p90)
        if diagnostics[role]['missing_npz'] or diagnostics[role]['empty_traces']:raise core.WaitingData('Saved traces incomplete')
    result=primary_statistics(arms,keys)
    after={str(p):core.sha256(p) for p in raw}
    if before!=after or helpers!={p:core.sha256(p) for p in helpers}:raise core.ProtocolReview('Input/helper changed during analysis')
    report.update(result,status=result['primary']['status'],diagnostics=diagnostics,raw_sha256=before,helper_sha256=helpers)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',type=Path,default=ROOT/'eval/results');p.add_argument('--output',type=Path);p.add_argument('--plan',action='store_true');a=p.parse_args()
    if a.plan:report=dict(status='PLAN',runs=RUNS,experiments=EXPS,primary_keys=panel_keys(),network=False,gpu=False)
    else:
        try:report=assess(a.results_root)
        except core.WaitingData as e:report=dict(status='WAITING_DATA',error=str(e))
        except core.ProtocolReview as e:report=dict(status='WAIT_PROTOCOL_REVIEW',error=str(e))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
