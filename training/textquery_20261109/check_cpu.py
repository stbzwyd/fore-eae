"""Three real tiny-Gemma forward checks, plus tokenizer/config bookkeeping."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest import mock
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0,str(HERE))
import textquery_model as m
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from flax import traverse_util
sys.path.insert(0,str(ROOT/'tests'))
import t_craft_model_20261031 as tiny


class Toy(m.TextQueryPi0):
    def __init__(self):
        tiny.tiny.Policy.__init__(self)
        self.craft_config=m.TextQueryConfig(pi05=True,action_dim=4,action_horizon=3,
            max_token_len=4,craft_fm_only=True,craft_aux_samples=1)
        self.craft_skill=nnx.Param(jnp.sin(jnp.arange(512).reshape(32,16))*.02)
        self.craft_state=nnx.Param(jnp.cos(jnp.arange(512).reshape(32,16))*.02)
    embed_prefix=tiny.tiny.Policy.embed_prefix


def main():
    model=Toy();base=tiny.observation()
    obs=m.TextQueryObservation(**{f.name:getattr(base,f.name) for f in dataclasses.fields(base)},
        textquery_instruction_mask=jnp.array([[False,True,False,False]]))
    evidence={}
    with mock.patch.object(m,'preprocess',lambda o,rng=None,train=False:o):
        o,command,state,pos=model._prepare(obs)
        varied=obs.replace(images=jax.tree.map(lambda x:x+7,obs.images),
            state=obs.state+3,tokenized_prompt=obs.tokenized_prompt.at[:,2].add(17),
            craft_state_tokenized_prompt=obs.craft_state_tokenized_prompt+5)
        _,cmd2,_,_=model._prepare(varied)
        assert tiny.maximum(command,cmd2)==0
        evidence['1_command_KV_invariant_to_images_and_numeric_state']=dict(max_abs_diff=tiny.maximum(command,cmd2))

        different_command=obs.replace(tokenized_prompt=obs.tokenized_prompt.at[:,1].add(9))
        _,cmd3,state3,pos3=model._prepare(different_command)
        original_state,old_state_end=model._query_kv(obs,model.craft_state.value,text=False)
        _,old_action_pos=model._query_kv(obs,model.craft_skill.value)
        assert tiny.maximum(state,state3)==0 and tiny.maximum(state,original_state)==0
        assert tiny.maximum(pos,old_action_pos)==0 and tiny.maximum(pos3,pos)==0
        assert tiny.maximum(cmd3,command)>0
        evidence['2_state_KV_unchanged_by_command_and_equal_to_old_bn']=dict(
            command_swap_diff=tiny.maximum(state,state3),old_bn_state_diff=tiny.maximum(state,original_state),
            action_position_diff=tiny.maximum(pos,old_action_pos),instruction_KV_response=tiny.maximum(cmd3,command))

        x=jnp.linspace(-.4,.7,12).reshape(1,3,4);t=jnp.array([.6])
        v=model._velocity(o,command,state,x,t,pos)
        vc=model._velocity(o,cmd3,state,x,t,pos)
        _,_,state4,_=model._prepare(obs.replace(images=jax.tree.map(lambda x:x+3,obs.images)))
        vs=model._velocity(o,command,state4,x,t,pos)
        bypass=model._velocity(varied,command,state,x,t,pos)
        assert tiny.maximum(v,vc)>0 and tiny.maximum(v,vs)>0 and tiny.maximum(v,bypass)==0
        assert all(leaf.shape[2]==32 for leaf in jax.tree.leaves(command)+jax.tree.leaves(state))
        assert np.isfinite(np.asarray(v)).all()
        # Same cache preparation is used by the sampling API used in E0/E1.
        sampled=model.sample_actions(jax.random.key(0),obs,noise=x,num_steps=2)
        checked,_=model.sample_and_check(obs,x[:,None],num_steps=2)
        assert tiny.maximum(sampled,checked[:,0])==0
        empty=obs.replace(textquery_instruction_mask=jnp.zeros_like(obs.textquery_instruction_mask))
        _,empty_command,empty_state,empty_pos=model._prepare(empty)
        empty_velocity=model._velocity(empty,empty_command,empty_state,x,t,empty_pos)
        assert np.isfinite(np.asarray(empty_velocity)).all()
        evidence['3_action_reads_both_32_query_branches_without_raw_bypass']=dict(
            instruction_velocity_diff=tiny.maximum(v,vc),state_velocity_diff=tiny.maximum(v,vs),
            raw_observation_bypass_diff=tiny.maximum(v,bypass),query_slots=[32,32],
            sample_first_api_diff=tiny.maximum(sampled,checked[:,0]),empty_instruction_velocity_finite=True)

    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi import transforms as tr
    tokenizer=PaligemmaTokenizer(200)
    annotate=m.InstructionContent(tr.TokenizePrompt(tokenizer,discrete_state_input=True))
    token_cases=[]
    for prompt in ('push the bottle with the left arm','release the object',''):
        outputs=[]
        for state_vector in (np.zeros(14),np.linspace(-.99,.99,14)):
            data=dict(prompt=prompt,state=state_vector)
            out=annotate(data);encoded=tokenizer.tokenize(prompt,state_vector)
            mask=out['textquery_instruction_mask']
            outputs.append(np.asarray(encoded[0])[mask].tolist())
            assert out['prompt']==prompt and np.array_equal(out['state'],state_vector)
        assert outputs[0]==outputs[1]
        token_cases.append(dict(prompt=prompt,content_token_count=len(outputs[0]),state_changes_selected_ids=False))

    spec=importlib.util.spec_from_file_location('textquery_launch_for_check',HERE/'launch.py')
    launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
    recipes={}
    for stage in ('s1','main'):
        cfg=launch.configure(stage=stage)
        old=launch._native_configure(launch.NAME,stage)
        for field in ('batch_size','seed','num_train_steps','fsdp_devices','lr_schedule','optimizer','ema_decay','weight_loader'):
            assert getattr(cfg,field)==getattr(old,field),field
        assert dataclasses.asdict(cfg.model)==dataclasses.asdict(old.model)
        recipes[stage]=dict(exp_name=cfg.exp_name,steps=cfg.num_train_steps,batch_size=cfg.batch_size,
            seed=cfg.seed,init=cfg.weight_loader.params_path,base_init=cfg.weight_loader.base_init,
            query_mean_path=cfg.weight_loader.query_mean_path,optimizer_reset=not cfg.resume,
            model_class=type(cfg.model).__name__,data_wrapper=type(cfg.data).__name__)
    # Serving installs precisely the same model and data wrapper.
    serve_spec=importlib.util.spec_from_file_location('textquery_serve_for_check',HERE/'serve.py')
    serve=importlib.util.module_from_spec(serve_spec);serve_spec.loader.exec_module(serve)
    serving=serve.install_model(old)
    assert type(serving.model) is type(cfg.model) and dataclasses.asdict(serving.model)==dataclasses.asdict(cfg.model)
    assert type(serving.data) is type(cfg.data)
    manifest=ROOT/'training/coverage_20261109/data_manifests/small8.json'
    data=json.loads(manifest.read_text());assert data['counts']['frames']==82800 and data['sampler']=='native' and data['cf_fraction']==.25
    report=dict(status='PASS',gpu_started=False,actual_tiny_gemma_forward_checks=3,evidence=evidence,
        tokenizer_cases=token_cases,recipes=recipes,training_serving_model_and_data_factory_equal=True,
        position_contract=dict(instruction='compact positions from command content only',
            state='exact inherited bn positions and KVs',action='exact inherited old full-prefix next_pos'),
        query_initialization='Same inherited CraftWeightLoader: B0 embedding mean + seed42 std.02; no sqrt2048 multiplier',
        data_manifest=str(manifest),data_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))})
    (HERE/'CPU_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
