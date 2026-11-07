"""Resume the existing plain P seed42 raw parameters, optimizer and EMA to9000."""
import dataclasses, importlib.util, json, os, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent;E=HERE.parents[1]

def main():
    sys.path.insert(0,str(E/'training/small_pilots_20261105'))
    import a100_launch as previous
    eae_config,native,base=previous.configure('p','main',fsdp_devices=4)
    assert base.model.scale_interface=='raw_prefix'
    bound=previous.bindings()
    native.CF=Path(bound['cf_demos'])
    cfg=dataclasses.replace(base,num_train_steps=9000,resume=True,fsdp_devices=4,
                            exp_name='pnext_20261107_plain_s42_to9000',
                            save_interval=10**9,keep_period=1000)
    assert cfg.model.craft_fm_only
    assert cfg.batch_size==64 and cfg.seed==42 and cfg.lr_schedule.decay_steps==9000
    if '--inspect' not in sys.argv:
        for leaf in ('train_state/_METADATA','params/_METADATA','_CHECKPOINT_METADATA'):
            assert (cfg.checkpoint_dir/'4000'/leaf).exists(),leaf
    HERE.mkdir(exist_ok=True,parents=True)
    plan=dict(exp_name=cfg.exp_name,checkpoint_dir=str(cfg.checkpoint_dir),resume=True,
        start=4000,end=9000,save_steps=[6000,8000,9000],batch_size=cfg.batch_size,
        fsdp_devices=cfg.fsdp_devices,lr_schedule=repr(cfg.lr_schedule),model=repr(cfg.model),
        ema_decay=cfg.ema_decay,optimizer=repr(cfg.optimizer),data=repr(cfg.data),
        resume_semantics='Native restore of raw params, optimizer, step and EMA; upstream loader does not serialize iterator position')
    (HERE/'CONFIG.json').write_text(json.dumps(plan,indent=2)+'\n')
    if '--inspect' in sys.argv:print(json.dumps(plan,indent=2));return
    old_build=native.eae_config.build_config
    def build(**kwargs):
        source,_=old_build(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[native.eae_config.CONFIG_NAME]=cfg
        return source,cfg
    native.eae_config.build_config=build
    old_import=native.eae_config.import_script
    def import_script(name):
        trainer=old_import(name)
        if name!='train':return trainer
        import jax,functools
        captured={};checkpoints=trainer._checkpoints
        original_init_state=trainer.init_train_state
        def init_state(*a,**kw):
            if 'preloaded' in captured:return captured['preloaded'],captured['state_shardings']
            state,shardings=original_init_state(*a,**kw)
            captured['state_shardings']=shardings
            return state,shardings
        trainer.init_train_state=init_state
        initialize=checkpoints.initialize_checkpoint_dir;restore=checkpoints.restore_state
        create_loader=trainer._data_loader.create_data_loader;save=checkpoints.save_state
        def init(*a,**kw):
            manager,resuming=initialize(*a,**kw);assert resuming
            captured['manager']=manager;return manager,resuming
        def restore_actual(*a,**kw):
            if 'preloaded' in captured:return captured['preloaded']
            import orbax.checkpoint as ocp
            from orbax.checkpoint import checkpoint_utils
            from openpi.shared import array_typing as at
            manager,shape=a[:2]
            requested=kw.get('step',a[3] if len(a)>3 else None)
            with at.disable_typechecking():
                train_shape,param_shape=checkpoints._split_params(shape)
                train_layout,param_layout=checkpoints._split_params(captured['state_shardings'])
                restored=manager.restore(requested,args=ocp.args.Composite(
                    train_state=ocp.args.PyTreeRestore(item=train_shape,
                        restore_args=checkpoint_utils.construct_restore_args(train_shape,train_layout)),
                    params=ocp.args.PyTreeRestore(item={'params':param_shape},
                        restore_args=checkpoint_utils.construct_restore_args({'params':param_shape},{'params':param_layout}))))
                state=checkpoints._merge_params(restored['train_state'],restored['params'])
            step=int(jax.device_get(state.step));assert 4000<=step<=9000,step
            (HERE/'runtime/RESTORED.json').write_text(json.dumps(dict(step=step,
                optimizer_restored=True,ema_restored=True,device_count=jax.device_count()))+'\n')
            return state
        def loader(*a,**kw):
            # Same native seed/init_rng/mesh; only move I/O before expensive loader setup.
            if 'preloaded' not in captured:
                _,init_rng=jax.random.split(jax.random.key(cfg.seed))
                shape,_=init_state(cfg,init_rng,kw['sharding'].mesh,resume=True)
                captured['preloaded']=restore_actual(captured['manager'],shape,None)
            value=create_loader(*a,**kw);captured['loader']=value;return value
        checkpoints.initialize_checkpoint_dir=init;checkpoints.restore_state=restore_actual
        trainer._data_loader.create_data_loader=loader
        base_jax=trainer.jax;target=trainer.train_step
        class SaveAtActualStep:
            def __getattr__(self,k):return getattr(base_jax,k)
            def jit(self,fn,*a,**kw):
                compiled=base_jax.jit(fn,*a,**kw)
                if not(isinstance(fn,functools.partial) and fn.func is target):return compiled
                def step(*args,**kwargs):
                    state,info=compiled(*args,**kwargs);actual=int(jax.device_get(state.step))
                    if actual in (6000,8000):
                        save(captured['manager'],state,captured['loader'],actual)
                    return state,info
                return step
        trainer.jax=SaveAtActualStep()
        return trainer
    native.eae_config.import_script=import_script
    os.environ.update(HF_LEROBOT_HOME=bound['lerobot'],HF_DATASETS_CACHE=bound['datasets_cache'],JAX_COMPILATION_CACHE_DIR=str(E/'cache/jax_p_continue_20261107'))
    native.install_observation_adapter();native.install_data_adapter()
    for k in list(os.environ):
        if k.startswith('EAE_CF_'):os.environ.pop(k)
    os.environ['EAE_STEPS_DIR']=str(E/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM']=str(E/'features/siglip_base_meanpool/lowdim.npz')
    native.eae_config.main(['--mode','train','--variant','check','--stage','B',
        '--exp-name',cfg.exp_name,'--resume','--cf-demos',str(native.CF),'--cf-fraction','.25'])

if __name__=='__main__':main()
