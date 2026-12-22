"""One archived E5 E1 retry with the metadata-compatible CFG service."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
TARGET='explore_e5_cfg_h203_pushs42_e1'

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        path=Path(sys.argv[2])
        spec=importlib.util.spec_from_file_location('h20_pool',HERE/'exploration_support_20261027/h20_pool_v2.py')
        pool=importlib.util.module_from_spec(spec);sys.modules['h20_pool']=pool;spec.loader.exec_module(pool)
        import explore_cfg_h203_20261027 as cohort
        base=cohort.base;pool.BASE=cohort.HERE
        old_build=base.build_command
        def build(job,assigned,attempt):
            if job['name']!=TARGET:raise ValueError('Only the failed E5 E1 job may use this retry worker')
            command,env,output=old_build(job,assigned,attempt)
            command[1]=str(Path(__file__).resolve())
            return command,env,output
        pool.build_command=build;pool.result_check=base.result_check;pool.local_gpus=base.physical_gpus
        return base.worker(path)
    import explore_cfg_launch_20261027 as cfg
    original=cfg.SubprocessProxy
    class MetadataProxy(original):
        def Popen(self,argv,*args,**kwargs):
            argv=list(argv)
            for i,value in enumerate(argv):
                if str(value)==str(HERE/'eae_serve.py'):
                    argv[i]=str(HERE/'explore_cfg_metadata_serve_20261027.py')
                    argv+=['--guidance-scale',str(self.scale)]
                    break
            return subprocess.Popen(argv,*args,**kwargs)
    cfg.SubprocessProxy=MetadataProxy
    import explore_eval_launch_20261027 as launch
    return launch.main()

if __name__=='__main__':raise SystemExit(main())
