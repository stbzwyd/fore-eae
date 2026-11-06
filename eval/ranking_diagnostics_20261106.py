"""Read-only decomposition of the unchanged official block-ranking predicate."""
def describe(env):
    positions=[getattr(env,'block'+str(i)).get_pose().p.tolist() for i in (1,2,3)]
    xy=[p[:2] for p in positions]
    dx=[abs(xy[i][0]-xy[i+1][0]) for i in (0,1)]
    dy=[abs(xy[i][1]-xy[i+1][1]) for i in (0,1)]
    order=xy[0][0]<xy[1][0]<xy[2][0]
    opened=[bool(env.is_left_gripper_open()),bool(env.is_right_gripper_open())]
    return dict(block_xyz_large_medium_small=positions,order_correct=bool(order),
        adjacent_abs_dx=dx,adjacent_abs_dy=dy,spacing_ok=all(x<.13 for x in dx),
        row_alignment_ok=all(y<.03 for y in dy),grippers_open=opened,
        predicate_reconstructed=bool(order and all(x<.13 for x in dx) and all(y<.03 for y in dy) and all(opened)),
        predicate_official_now=bool(env.check_success()),criteria='Official strict x order, abs(dx)<.13, abs(dy)<.03, both grippers >.8')

def install():
    """Observe future native E1 results without changing their success field."""
    import run_native
    original_load=run_native.load_runtime;live={}
    def load(*a,**kw):
        ev,video,official=original_load(*a,**kw);make=official.class_decorator
        def create(task):
            env=make(task)
            live['task']=task
            if task=='blocks_ranking_size':live['env']=env
            return env
        official.class_decorator=create
        import sys,json,fcntl,os,socket
        from pathlib import Path
        import numpy as np
        if '--spec' in sys.argv:
            spec=json.loads(Path(sys.argv[sys.argv.index('--spec')+1]).read_text())
            if spec.get('arm')=='fixed' and spec.get('task_config')!='demo_randomized':
                root=(Path('/data/yandong.wang/workspace/fore/h20_shared_20261104') if socket.gethostname().startswith('dsw-') else Path(__file__).resolve().parents[1])/'validation/lang_sensitivity_20261106/E1_INPUTS'
                predict=ev.WebsocketClientPolicy.predict_action
                def record_request(request):
                    task=live.get('task')
                    if task and request.get('op','infer')=='infer':
                        folder=root/task;folder.mkdir(exist_ok=True,parents=True)
                        with (folder/'capture.lock').open('a') as lock:
                            fcntl.flock(lock,fcntl.LOCK_EX)
                            count=len(list(folder.glob('sample*.json')))
                            if count<20:
                                base=folder/f'sample{count:03d}';images=request['image']
                                payload=dict(head=np.asarray(images[0]),left=np.asarray(images[1]),right=np.asarray(images[2]),state=np.asarray(request['state']))
                                if request.get('noise') is not None:payload['noise']=np.asarray(request['noise'])
                                np.savez_compressed(base.with_suffix('.npz'),**payload)
                                base.with_suffix('.json').write_text(json.dumps(dict(task=task,language=request['lang'],source_run=spec['name'],checkpoint=spec['checkpoint'],source_type='actual E1 policy request; existing observation, no extra rendering',sample=count))+'\n')
                def capture(client,request,*args,**kwargs):
                    try:record_request(request)
                    except Exception as ex:sys.stderr.write('PASSIVE_E1_CAPTURE_ERROR '+repr(ex)+'\n')
                    return predict(client,request,*args,**kwargs)
                ev.WebsocketClientPolicy.predict_action=capture
        return ev,video,official
    run_native.load_runtime=load
    import eae_run
    atomic=eae_run.atomic
    def write(path,value):
        if path.name=='result.json' and value.get('task')=='blocks_ranking_size' and 'env' in live:
            try:value=dict(value,ranking_diagnostics=describe(live['env']))
            except Exception as ex:value=dict(value,ranking_diagnostics_error=repr(ex))
        return atomic(path,value)
    eae_run.atomic=write
