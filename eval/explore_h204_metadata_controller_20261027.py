"""H204 controller entry adapting only its pending CFG E1 service metadata.

Existing manifests, ordering, ready gates, checkpoints and workers are reused.
No evaluation is created or launched outside the original scheduler.
"""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def runtime():
    spec=importlib.util.spec_from_file_location('h20_pool',HERE/'exploration_support_20261027/h20_pool_v2.py')
    pool=importlib.util.module_from_spec(spec);sys.modules['h20_pool']=pool;spec.loader.exec_module(pool)
    import exploration_h20_queue_20261027 as base
    return base

def target(job):
    return job.get('service')=='cfg' and job.get('kind')=='e1' and job.get('name','').startswith('explore_e5_cfg_e1_')

def command_for(base,job,assigned,attempt):
    command,env,output=base.build_command(job,assigned,attempt)
    if target(job):command[1]=str(HERE/'explore_cfg_metadata_retry_20261027.py')
    return command,env,output

def main():
    base=runtime()
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        path=Path(sys.argv[2]);job=base.pool.read(path)['job']
        if not target(job):raise ValueError('Metadata worker only accepts the existing CFG E1 job')
        base.pool.BASE=base.HERE
        base.pool.build_command=lambda job,assigned,attempt:command_for(base,job,assigned,attempt)
        base.pool.result_check=base.result_check; base.pool.local_gpus=base.physical_gpus
        return base.worker(path)
    original=base.ExplicitPool
    class MetadataPool(original):
        def launch(self,job,slot,nodes):
            if not target(job):return super().launch(job,slot,nodes)
            old_file=base.__file__
            try:
                # The existing launcher derives its worker entry from this
                # module variable. Adapt only this one pending job's entry.
                base.__file__=str(Path(__file__).resolve())
                return super().launch(job,slot,nodes)
            finally:base.__file__=old_file
    base.ExplicitPool=MetadataPool
    return base.main()

if __name__=='__main__':raise SystemExit(main())
