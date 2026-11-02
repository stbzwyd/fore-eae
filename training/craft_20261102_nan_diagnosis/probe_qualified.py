"""Classify metric-only failures separately from actual nonfinite leaves."""
import json,os
from pathlib import Path
import numpy as np
import single_update_probe as base

def classify(record):
    pre=record.get('pre',{})
    if any(not r['finite'] for rows in pre.values() for r in rows):return 'PRE_UPDATE_LEAF_NONFINITE'
    post=record.get('post',{})
    if any(not r['finite'] for rows in post.values() for r in rows):return 'POST_UPDATE_LEAF_NONFINITE'
    if not all(np.isfinite(x) for x in record.get('metrics',{}).values()):return 'METRIC_ONLY_NONFINITE'
    return 'FINITE'

class QualifiedStep(base.ProbedSingleGpuStep):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        original=self.apply
        def apply(state,*a):
            step=int(state.step)+1
            path=Path(os.environ['CRAFT_SINGLE_UPDATE_PROBE_DIR'])/f'UPDATE_{step}.json'
            try:result=original(state,*a)
            except BaseException:
                if path.exists():
                    record=json.loads(path.read_text());record['failure_kind']=classify(record);base.atomic(path,record)
                raise
            record=json.loads(path.read_text());record['failure_kind']=classify(record);base.atomic(path,record)
            if record['failure_kind']!='FINITE':
                raise FloatingPointError(record['failure_kind']+' at update '+str(step))
            return result
        self.apply=apply

def install():base.ProbedSingleGpuStep=QualifiedStep
