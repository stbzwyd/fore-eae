#!/usr/bin/env python3
"""Grasp/push generator revision 2: support surfaces are not point obstacles.

python cf_motion_expert.py --plan PLAN [--pair-id ID]
Explicit --execute --gpu N --out NEW_DIRECTORY is required for live simulation.
No existing expert, evaluation worker, upstream code, training input or queue is edited.
Live execution remains UNVERIFIED until a separately authorized simulator smoke.
"""
import argparse
import copy
import datetime as dt
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import sys
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='cf_motion_expert_v1'
SIDES=('left','right')
REQUIRED_STATE=('control_qpos14','physical_arm_qpos12','physical_arm_qvel12','entity_qpos','entity_qvel','ee','objects','object_velocities','closed')
DEFAULT_TOLERANCES=dict(qpos=1e-6,qvel=1e-6,position=1e-6,quaternion=1e-6,velocity=1e-6)

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def under_run(path):
    value=Path(path).expanduser();value=value if value.is_absolute() else ROOT/value
    value=value.resolve()
    if ROOT not in value.parents:raise ValueError('Path must be inside the E run: '+str(value))
    if any('official' in part.lower() or 'ck_heldout' in part.lower() for part in value.relative_to(ROOT).parts):raise ValueError('Official evaluation source is forbidden')
    return value
def publish(path,value):
    """Only new artifacts. A partial attempt is retained and never silently resumed."""
    path=Path(path)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def vector(value,length=None):
    if not isinstance(value,(list,tuple)) or (length is not None and len(value)!=length):return False
    return all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in value)
def norm(value):return math.sqrt(sum(float(x)**2 for x in value))
def difference(a,b):return [x-y for x,y in zip(a,b)]
def max_delta(a,b):return max((abs(x-y) for x,y in zip(a,b)),default=0.) if len(a)==len(b) else math.inf
def pose_delta(a,b):
    if not vector(a,7) or not vector(b,7):return math.inf,math.inf
    qa,qb=a[3:],b[3:]
    if sum(x*y for x,y in zip(qa,qb))<0:qb=[-x for x in qb]
    return max_delta(a[:3],b[:3]),max_delta(qa,qb)

def recipe(candidate):
    true,alt=candidate['true']['frames'],candidate['alternative']['frames']
    if len(true)!=1 or len(alt)!=1:return dict(status='unsupported',reason='Composite motion requires a separate implementation')
    a,b=true[0],alt[0]
    if a.get('arm') not in SIDES or a.get('arm')!=b.get('arm') or (a.get('obj') is not None and b.get('obj') is not None and a['obj']!=b['obj']):
        return dict(status='unsupported',reason='Motion pair must preserve arm and object')
    pair=a['verb'],b['verb']
    if candidate.get('plan_status')=='blocked':return dict(status='blocked',reason='; '.join(candidate.get('reasons',[])) or 'Plan marked blocked')
    if pair==('grasp','push'):
        return dict(status='candidate',operation='grasp_push',arm=a['arm'],object=a.get('obj'),simulation='UNVERIFIED',
                    semantics='Original grasp versus open-gripper contact approach and horizontal push; no closure or lift in push branch')
    if pair==('press','raise') and candidate['task'] in ('click_bell','click_alarmclock'):
        return dict(status='candidate',operation='signed_vertical',arm=a['arm'],object=a.get('obj') or b.get('obj'),simulation='UNVERIFIED')
    if pair==('hover','grasp'):
        if candidate['task'] in ('click_bell','click_alarmclock'):return dict(status='precondition',reason='Click target is static; hover does not provide a verified graspable-object pair')
        return dict(status='candidate',operation='hover_grasp',arm=a['arm'],object=a.get('obj'),simulation='UNVERIFIED')
    if pair==('release','close'):return dict(status='precondition',reason='Release start already has closed gripper; close would be a no-op, not a positive motion')
    if pair==('raise','press') and candidate['task'] in ('click_bell','click_alarmclock'):return dict(status='precondition',reason='Original click raise start may already contact target; no verified new press from that start')
    return dict(status='unsupported',reason='No verified primitive implementation for '+str(pair))

def validate_candidate(candidate,verified=None):
    for key in ('pair_id','task','episode','seed','step','source','true','alternative','motion_type','plan_status'):
        if key not in candidate:raise ValueError('Candidate missing '+key)
    if not isinstance(candidate['seed'],int) or isinstance(candidate['seed'],bool) or candidate['seed']<200000:raise ValueError('Training motion requires seed >=200000')
    for key in ('episode','step'):
        if not isinstance(candidate[key],int) or isinstance(candidate[key],bool) or candidate[key]<0:raise ValueError('Invalid '+key)
    if not candidate['pair_id'] or Path(candidate['pair_id']).name!=candidate['pair_id'] or candidate['pair_id'] in ('.','..'):raise ValueError('Unsafe pair_id')
    source=candidate['source'];paths={}
    for kind in ('result','expert','panel'):
        path=under_run(source[kind+'_path'])
        if source[kind+'_sha256'] is None and candidate['plan_status']=='blocked':paths[kind]=path;continue
        stamp=(str(path),path.stat().st_size,path.stat().st_mtime_ns)
        actual=verified.get(stamp) if verified is not None else None
        if actual is None:
            actual=sha(path)
            if verified is not None:verified[stamp]=actual
        if actual!=source[kind+'_sha256']:raise ValueError('Pinned source hash mismatch: '+kind)
        paths[kind]=path
    data=read(paths['result']);panel=read(paths['panel'])
    if any(data.get(k)!=candidate[k] for k in ('task','episode','seed')):raise ValueError('Source scene identity mismatch')
    if panel.get('task')!=candidate['task'] or panel['accepted'][candidate['episode']]['seed']!=candidate['seed']:raise ValueError('Private panel identity mismatch')
    step=data['steps'][candidate['step']]
    if any(candidate['true'].get(k)!=step.get(k) for k in ('caption','frames')):raise ValueError('True caption/frames mismatch cached source')
    alternatives=[x for x in step.get('counterfactuals',[]) if x.get('kind')=='motion']
    if not any(all(x.get(k)==candidate['alternative'].get(k) for k in ('caption','frames')) for x in alternatives):raise ValueError('Alternative is not source motion counterfactual')
    return dict(candidate=candidate,paths=paths,source=data,recipe=recipe(candidate))

def load_plan(path,pair_id=None,motion_type=None,tasks=None,exclude_pair_ids=(),limit=None):
    plan=read(path)
    if plan.get('protocol') not in ('motion_pair_plan_v1','motion_pair_plan_v2_push') or not isinstance(plan.get('candidates'),list):raise ValueError('Expected registered motion pair plan candidates[]')
    selected=[c for c in plan['candidates'] if (pair_id is None or c.get('pair_id')==pair_id) and
              (motion_type is None or c.get('motion_type')==motion_type) and
              (tasks is None or c.get('task') in tasks) and c.get('pair_id') not in exclude_pair_ids]
    if limit is not None:selected=selected[:limit]
    if not selected:raise ValueError('No matching candidates')
    if len({c['pair_id'] for c in selected})!=len(selected):raise ValueError('Duplicate pair identity')
    verified={};prepared=[validate_candidate(c,verified) for c in selected];digest=sha(path)
    for row in prepared:row['plan_sha256']=digest
    return prepared

def compare_starts(a,b,tolerances=None):
    tolerances=dict(DEFAULT_TOLERANCES,**(tolerances or {}));checks={};deltas={}
    for name in REQUIRED_STATE:checks['present_'+name]=name in a and name in b and a[name] is not None and b[name] is not None
    if not all(checks.values()):return dict(passed=False,status='incomplete_state',checks=checks,deltas=deltas,tolerances=tolerances)
    for name,n,kind in [('control_qpos14',14,'qpos'),('physical_arm_qpos12',12,'qpos'),('physical_arm_qvel12',12,'qvel')]:
        delta=max_delta(a[name],b[name]) if vector(a[name],n) and vector(b[name],n) else math.inf
        checks[name]=delta<=tolerances[kind];deltas[name]=delta if math.isfinite(delta) else None
    for name,kind in [('entity_qpos','qpos'),('entity_qvel','qvel')]:
        checks[name]=bool(a[name]) and set(a[name])==set(b[name])
        for entity in sorted(set(a[name])&set(b[name])):
            x,y=a[name][entity],b[name][entity];delta=max_delta(x,y) if vector(x) and vector(y) and len(x) else math.inf
            checks[name+'/'+entity]=delta<=tolerances[kind];deltas[name+'/'+entity]=delta if math.isfinite(delta) else None
    for name in ('objects','object_velocities'):checks[name+'_keys']=set(a[name])==set(b[name])
    poses=[('ee/'+str(i),x,y) for i,(x,y) in enumerate(zip(a['ee'],b['ee']))]
    checks['ee_shape']=len(a['ee'])==len(b['ee'])==2
    poses += [('objects/'+k,a['objects'][k],b['objects'][k]) for k in sorted(set(a['objects'])&set(b['objects']))]
    for name,x,y in poses:
        position,quaternion=pose_delta(x,y);checks[name]=position<=tolerances['position'] and quaternion<=tolerances['quaternion']
        deltas[name]=[v if math.isfinite(v) else None for v in (position,quaternion)]
    for k in sorted(set(a['object_velocities'])&set(b['object_velocities'])):
        for axis in ('linear','angular'):
            x,y=a['object_velocities'][k].get(axis),b['object_velocities'][k].get(axis)
            delta=max_delta(x,y) if vector(x,3) and vector(y,3) else math.inf
            checks['velocity/'+k+'/'+axis]=delta<=tolerances['velocity']
    checks['closed']=isinstance(a['closed'],list) and len(a['closed'])==2 and a['closed']==b['closed']
    checks['capture_complete']=a.get('capture_complete') is True and b.get('capture_complete') is True
    return dict(passed=all(checks.values()),status='matched' if all(checks.values()) else 'mismatch',checks=checks,deltas=deltas,tolerances=tolerances)

def semantic_checks(candidate,branch,frames,preconditions,planned_delta=None):
    """Independent branch semantics; never uses task check_success/stage_success_tag."""
    frame=candidate[branch]['frames'][0];side=SIDES.index(frame['arm']);obj=frame.get('obj');verb=frame['verb']
    checks=dict(preconditions_passed=bool(preconditions) and all(v is True for v in preconditions.values()),at_least_two_frames=len(frames)>=2)
    details={}
    if len(frames)<2:return dict(checks,semantic_success=False),details
    start,end=frames[0],frames[-1];dz=end['ee'][side][2]-start['ee'][side][2]
    details['vertical_delta_m']=dz
    contact=[bool(s.get('target_contact',{}).get(frame['arm'],{}).get(obj,False)) for s in frames]
    checks['target_contact']=any(contact)
    if verb in ('raise','press'):
        threshold=max(.03,.7*abs(planned_delta or .045));details['vertical_threshold_m']=threshold
        checks['directed_displacement']=dz>=threshold if verb=='raise' else dz<=-threshold
        if verb=='press':
            checks['target_contact_edge']=checks['new_target_contact']=not contact[0] and any(contact[1:])
            if obj not in start['objects'] or obj not in end['objects']:checks['target_approach']=False
            else:
                ds=norm(difference(start['ee'][side][:3],start['objects'][obj][:3]));de=norm(difference(end['ee'][side][:3],end['objects'][obj][:3]));checks['target_approach']=de<ds
        semantic=[checks['directed_displacement']]+([checks['new_target_contact'],checks['target_approach']] if verb=='press' else [])
    elif verb=='grasp':
        checks['gripper_changed']=not start['closed'][side] and end['closed'][side]
        checks['gripper_closed']=bool(end['closed'][side]);semantic=[checks['target_contact'],checks['gripper_changed'],checks['gripper_closed']]
    elif verb=='hover':
        moved=norm(difference(end['ee'][side][:3],start['ee'][side][:3]));checks['actual_motion']=moved>=.005
        checks['no_target_contact']=not any(contact)
        checks['target_approach']=obj in start['objects'] and norm(difference(end['ee'][side][:3],end['objects'][obj][:3]))<norm(difference(start['ee'][side][:3],start['objects'][obj][:3]))
        semantic=[checks['actual_motion'],checks['target_approach'],checks['no_target_contact']]
    elif verb=='push':
        if obj not in start['objects'] or obj not in end['objects']:semantic=[False]
        else:
            positions=[f['objects'][obj][:3] for f in frames]
            delta=difference(positions[-1],positions[0]);lift=max(abs(p[2]-positions[0][2]) for p in positions)
            motion=sum(norm(difference(b[:2],a[:2])) for i,(a,b) in enumerate(zip(positions,positions[1:])) if contact[i] or contact[i+1])
            checks['target_contact_edge']=not contact[0] and any(contact[1:])
            checks['gripper_always_open']=all(not f['closed'][side] and f['control_qpos14'][6 if side==0 else 13]>=.95 for f in frames)
            checks['target_horizontal_motion']=norm(delta[:2])>=.03
            checks['target_not_lifted']=lift<=.025
            checks['motion_during_contact']=motion>=.01
            details.update(target_final_xy_m=norm(delta[:2]),target_vertical_max_m=lift,target_contact_motion_m=motion)
            semantic=[checks[k] for k in ('target_contact_edge','gripper_always_open','target_horizontal_motion','target_not_lifted','motion_during_contact')]
    else:semantic=[False]
    checks['semantic_success']=bool(checks['preconditions_passed'] and checks['at_least_two_frames'] and all(semantic))
    return checks,details

def branch_call(operation,name,calls,start,side,obj):
    """Build a fresh live primitive call from the actual replayed call's full arguments."""
    if len(calls)!=1:raise ValueError('Only one top-level primitive per motion branch is supported')
    primitive,kwargs=calls[0];kwargs=dict(kwargs);idx=SIDES.index(side);delta=None
    if operation=='signed_vertical':
        if primitive!='move_by_displacement' or kwargs.get('move_axis','world')!='world' or kwargs.get('z',0)>=0 or kwargs.get('x',0) or kwargs.get('y',0):raise ValueError('Expected original world-axis downward press primitive')
        delta=abs(float(kwargs['z']));distance=norm(difference(start['ee'][idx][:3],start['objects'][obj][:3]))
        pre=dict(near_target=distance<=.30,start_without_target_contact=not start['target_contact'][side][obj],valid_original_press=delta>=.03)
        if name=='alternative':kwargs['z']=-kwargs['z']
    elif operation=='hover_grasp':
        if primitive!='grasp_actor' or float(kwargs.get('grasp_dis',0))<.05:raise ValueError('Expected single hovered grasp_actor primitive')
        pre=dict(gripper_initially_open=not start['closed'][idx],start_without_target_contact=not start['target_contact'][side][obj])
        if name=='alternative':kwargs['grasp_dis']=0.
    elif operation=='grasp_push':
        if primitive!='grasp_actor' or kwargs.get('gripper_pos',0.)>.2:raise ValueError('Expected original grasp_actor that actually closes')
        pre=dict(gripper_initially_open=not start['closed'][idx] and start['control_qpos14'][6 if idx==0 else 13]>=.95,
                 target_not_held=not any(start['target_contact'][s][obj] for s in SIDES),
                 target_quasistatic=norm(start['object_velocities'][obj]['linear'])<=.02)
        if name=='alternative':kwargs.update(gripper_pos=1.,grasp_dis=0.)
    else:raise ValueError('Unsupported motion primitive operation')
    return primitive,kwargs,pre,delta

def push_direction(start,obj,distance=.08):
    """Deterministic conservative tabletop route; failure is retained, never relabelled."""
    origin=start['objects'][obj][:2];choices=[]
    for direction in ((1.,0.),(-1.,0.),(0.,1.),(0.,-1.)):
        end=[origin[i]+distance*direction[i] for i in range(2)]
        if not (-.38<=end[0]<=.38 and -.25<=end[1]<=.20):continue
        clearance=math.inf
        for name,pose in start['objects'].items():
            # Table/wall poses are centres of extended support/background geometry,
            # not free tabletop actors. Treating their centres as point obstacles
            # incorrectly rejects every route for objects near the table centre.
            if name==obj or name in ('table','wall'):continue
            offset=difference(pose[:2],origin);along=max(0.,min(distance,sum(a*b for a,b in zip(offset,direction))))
            separation=norm([offset[i]-along*direction[i] for i in range(2)])
            clearance=min(clearance,separation)
        if clearance<.075:continue
        # Prefer routes toward the table centre, then greatest clearance.
        choices.append((-(end[0]**2+end[1]**2),clearance,direction))
    if not choices:raise ValueError('No conservative clear tabletop push direction')
    return max(choices)[2]

def identity_gripper_contact(env,side,obj):
    """Compare actual entities, not names: several blocks are all named 'box'."""
    actor=getattr(env,obj);body=getattr(actor,'actor',actor)
    targets=[getattr(x,'entity',x) for x in (body.get_links() if hasattr(body,'get_links') else [body])]
    links=[getattr(joint[0].child_link,'entity',joint[0].child_link) for joint in getattr(env.robot,side+'_gripper')]
    same=lambda x,items:any(x is y or x==y for y in items)
    for contact in env.scene.get_contacts():
        if not len(contact.points):continue
        a,b=(part.entity for part in contact.bodies)
        if (same(a,targets) and same(b,links)) or (same(b,targets) and same(a,links)):return True
    return False

def save_trace(path,frames,images):
    import numpy as np
    names=sorted(frames[0]['objects']);arrays=dict(qpos=np.asarray([f['control_qpos14'] for f in frames],np.float32),
        physical_arm_qpos=np.asarray([f['physical_arm_qpos12'] for f in frames],np.float64),physical_arm_qvel=np.asarray([f['physical_arm_qvel12'] for f in frames],np.float64),
        ee=np.asarray([f['ee'] for f in frames],np.float64),closed=np.asarray([f['closed'] for f in frames],bool),
        object_names=np.asarray(names),object_poses=np.asarray([[f['objects'][n] for n in names] for f in frames],np.float64),
        target_contact=np.asarray([[[f['target_contact'][side][n] for n in names] for side in SIDES] for f in frames],bool),shot_frames=np.arange(len(frames)))
    rgb_complete=True
    for camera in ('head','left','right'):
        values=images.get(camera,[])
        if len(values)!=len(frames):rgb_complete=False
        arrays[camera]=np.asarray(values,np.uint8)
    with Path(path).open('xb') as stream:np.savez_compressed(stream,**arrays)
    return dict(path=str(Path(path).resolve()),sha256=sha(path),frames=len(frames),rgb_complete=rgb_complete,qpos_semantics='policy_control14')

def collect_pair(prepared,backend,directory,writer=save_trace):
    c=prepared['candidate'];directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);branches={}
    for name in ('true','alternative'):
        branch=dict(status='failure',can_follow=None,preconditions_passed=False,plan_success=False,semantic_success=False)
        try:
            if prepared['recipe']['status']!='candidate':
                branch.update(outcome=prepared['recipe']['status'],reason=prepared['recipe']['reason'],can_follow=False)
            else:
                data=backend.run_branch(prepared,name)
                branch.update({k:data[k] for k in ('initial_state','reset_replay','plan_success','preconditions','error','planned_delta','push_recipe') if k in data})
                frames=data.get('frames',[])
                if frames:branch['artifact']=writer(directory/(name+'.npz'),frames,data.get('images',{}))
                checks,details=semantic_checks(c,name,frames,data.get('preconditions',{}),data.get('planned_delta'))
                success=bool(data.get('plan_success') and checks['semantic_success'] and not data.get('error'))
                branch.update(status='success' if success else 'failure',can_follow=success,outcome='followed' if success else 'plan_failed' if not data.get('plan_success') else 'not_followed',
                              preconditions_passed=checks['preconditions_passed'],semantic_success=checks['semantic_success'],checks=checks,semantic_details=details)
        except Exception:
            branch.update(status='failure',outcome='error',error=traceback.format_exc(),can_follow=None)
        branches[name]=branch;publish(directory/(name+'.receipt.json'),branch)
    a,b=branches.values()
    matched=compare_starts(a.get('initial_state',{}),b.get('initial_state',{}),c.get('requirements',{}).get('start_tolerances'))
    reset=[x.get('reset_replay',{}) for x in branches.values()]
    independent=bool(all(x.get('independent') is True and x.get('replay_to_step')==c['step'] and x.get('expert_sha256')==c['source']['expert_sha256'] for x in reset) and reset[0].get('reset_id') and reset[0].get('reset_id')!=reset[1].get('reset_id'))
    # A descriptive kind string is not evidence that the simulator was loaded.
    real=isinstance(backend,RobotwinBackend) and getattr(backend,'_runtime_ready',False) is True
    receipt=dict(protocol=PROTOCOL,schema_version=1,pair_id=c['pair_id'],task=c['task'],episode=c['episode'],seed=c['seed'],step=c['step'],split=c.get('split'),
        motion_type=c['motion_type'],source=c['source'],plan_sha256=prepared.get('plan_sha256'),true=c['true'],alternative=c['alternative'],branches=branches,start_comparison=matched,
        independent_reset_replay=independent,pair_valid=bool(real and matched['passed'] and independent and all(x['status']=='success' for x in branches.values())),
        simulation_verified=real,simulation_status='MEASURED' if real else 'SYNTHETIC_CPU_ONLY',runtime_provenance=getattr(backend,'_runtime_provenance',None) if real else None,created_utc=now(),generator_sha256=sha(__file__),
        qpos_definition='qpos/control_qpos14 contains arm drive targets and normalized gripper commands; physical arm12 and full entity states are separate',old_workers_modified=False)
    publish(directory/'pair_result.json',receipt);return receipt

class RobotwinBackend:
    kind='robotwin_live'
    def __init__(self,log_dir):
        self._runtime_ready=False
        import logging
        import eae_run,step_annotate,step_captions,cf_expert
        self.run,self.annotate,self.captions=eae_run,step_annotate,step_captions
        sys.path.insert(0,str(eae_run.OFFICIAL))
        from run_native import load_runtime
        original=logging.FileHandler;log_dir=Path(log_dir);log_dir.mkdir()
        class LocalHandler(original):
            def __init__(self,filename,*args,**kwargs):super().__init__(log_dir/Path(filename).name,*args,**kwargs)
        logging.FileHandler=LocalHandler
        _,_,self.official=load_runtime('CF-motion-training-only')
        cf_expert.cache_planners()
        self.contact=identity_gripper_contact
        self._runtime_provenance=dict(adapter=str(eae_run.OFFICIAL/'run_native.py'),official_module=str(Path(self.official.__file__).resolve()),loaded_utc=now(),pid=os.getpid())
        self._runtime_ready=True

    def capture(self,env,objects):
        import numpy as np
        state=dict(control_qpos14=[float(x) for x in env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState()],qpos_semantics='policy_control14',
            physical_arm_qpos12=[],physical_arm_qvel12=[],entity_qpos={},entity_qvel={},ee=[np.asarray(env.get_arm_pose(s),float).tolist() for s in SIDES],
            closed=[bool(env.is_left_gripper_close()),bool(env.is_right_gripper_close())],objects={},object_velocities={},target_contact={},capture_complete=True,missing=[])
        for side in SIDES:
            entity=getattr(env.robot,side+'_entity');active=list(entity.get_active_joints());joints=list(getattr(env.robot,side+'_arm_joints'))
            positions=np.asarray(entity.get_qpos(),float);velocities=np.asarray(entity.get_qvel(),float);indices=[active.index(j) for j in joints]
            if len(indices)!=6 or len(active)!=len(positions) or len(positions)!=len(velocities):raise ValueError('Unexpected physical joint layout')
            state['entity_qpos'][side]=positions.tolist();state['entity_qvel'][side]=velocities.tolist()
            state['physical_arm_qpos12']+=positions[indices].tolist();state['physical_arm_qvel12']+=velocities[indices].tolist()
            state['target_contact'][side]={name:bool(self.contact(env,side,name)) for name in objects}
        for name in objects:
            actor=getattr(env,name);body=getattr(actor,'actor',actor);pose=actor.get_pose()
            state['objects'][name]=np.r_[pose.p,pose.q].astype(float).tolist()
            def velocity(kind):
                for item in [body,*getattr(body,'get_components',lambda:[])()]:
                    for field in ('get_'+kind+'_velocity',kind+'_velocity','get_root_'+kind+'_velocity','root_'+kind+'_velocity'):
                        if hasattr(item,field):
                            value=getattr(item,field);value=value() if callable(value) else value
                            if np.asarray(value).shape==(3,):return np.asarray(value,float).tolist()
                if any(type(x).__name__=='PhysxRigidStaticComponent' for x in getattr(body,'get_components',lambda:[])()):return [0.,0.,0.]
                return None
            state['object_velocities'][name]=dict(linear=velocity('linear'),angular=velocity('angular'))
            if any(v is None for v in state['object_velocities'][name].values()):state['missing'].append('velocity/'+name)
            if hasattr(body,'get_qpos'):
                state['entity_qpos']['object/'+name]=np.asarray(body.get_qpos(),float).tolist();state['entity_qvel']['object/'+name]=np.asarray(body.get_qvel(),float).tolist()
        state['capture_complete']=not state['missing'];return state

    def run_branch(self,prepared,name):
        import gc
        import numpy as np
        c=prepared['candidate'];k=c['step'];env=None;frames=[];images={key:[] for key in ('head','left','right')}
        data=dict(frames=frames,images=images,plan_success=False,preconditions={})
        for kind in ('result','expert','panel'):
            if sha(prepared['paths'][kind])!=c['source'][kind+'_sha256']:raise ValueError('Pinned source changed before independent branch: '+kind)
        # Unpickle only explicitly authorized, pinned private caches after dry-run preflight.
        initial,log,stored,_=pickle.loads(prepared['paths']['expert'].read_bytes())
        steps=self.captions.Episode(c['task'],dict(actors=initial,steps=log)).steps()
        if steps[k]['frames']!=c['true']['frames'] or steps[k]['caption']!=c['true']['caption']:raise ValueError('Pickled expert and source result disagree')
        objects=sorted(initial);taskargs,_=self.official.load_task_args(dict(task_name=c['task'],task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'))
        taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False);paths=copy.deepcopy(stored)
        try:
            env=self.official.class_decorator(c['task']);env.setup_demo(now_ep_num=c['episode'],seed=c['seed'],is_test=True,**dict(copy.deepcopy(taskargs),need_plan=False,**paths))
            env.set_path_lst(dict(taskargs,need_plan=False,**paths));originals={n:getattr(env,n) for n in self.annotate.PRIMITIVES};original_move=env.move
            replay=[];self.annotate.instrument(env,[],replay,stop_at=k);calls=[];depth=[0]
            def wrap(primitive,logged):
                def call(*args,**kwargs):
                    if len(replay)==k and not depth[0]:
                        signature=inspect.signature(getattr(type(env),primitive));bound=signature.bind(env,*args,**kwargs)
                        calls.append((primitive,{key:value for key,value in bound.arguments.items() if key!='self'}))
                    depth[0]+=1
                    try:return logged(*args,**kwargs)
                    finally:depth[0]-=1
                return call
            for primitive in originals:setattr(env,primitive,wrap(primitive,getattr(env,primitive)))
            try:env.play_once();raise RuntimeError('Replay did not stop at requested step')
            except self.annotate.StopReplay:pass
            start=self.capture(env,objects);data['initial_state']=start
            data['reset_replay']=dict(independent=True,reset_id=str(uuid.uuid4()),replay_to_step=k,expert_sha256=c['source']['expert_sha256'],replayed_moves=len(replay))
            def record():
                frames.append(self.capture(env,objects));obs=env.get_obs()
                for key,camera in zip(('head','left','right'),self.run.CAMERAS):images[key].append(np.asarray(obs['observation'][camera]['rgb'],np.uint8))
                env.FRAME_IDX+=1
                if len(frames)>2000:raise RuntimeError('Motion branch exceeded 2000 recording frames')
            env.move=original_move;env._take_picture=record;record()
            primitive,kwargs,data['preconditions'],data['planned_delta']=branch_call(prepared['recipe']['operation'],name,calls,start,prepared['recipe']['arm'],prepared['recipe']['object'])
            if not all(data['preconditions'].values()):data['error']='precondition_failed';return data
            env.need_plan=True;env.move(originals[primitive](**kwargs))
            if prepared['recipe']['operation']=='grasp_push' and name=='alternative' and env.plan_success:
                direction=push_direction(start,prepared['recipe']['object'])
                data['push_recipe']=dict(direction_xy=list(direction),distance_m=.08,gripper_command=1.,
                                         approach='original grasp approach with open gripper; no closure')
                env.move(originals['move_by_displacement'](arm_tag=prepared['recipe']['arm'],x=.08*direction[0],y=.08*direction[1],z=0.,move_axis='world'))
            data['plan_success']=bool(env.plan_success)
        except Exception:data['error']=traceback.format_exc()
        finally:
            if env is not None:self.official.safe_close_env(env,clear_cache=True)
            del env;gc.collect()
        return data

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--pair-id');p.add_argument('--execute',action='store_true');p.add_argument('--gpu',type=int);p.add_argument('--out',type=Path)
    p.add_argument('--motion-type');p.add_argument('--tasks',help='comma-separated private tasks');p.add_argument('--exclude-pair-id',action='append',default=[]);p.add_argument('--limit',type=int)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--num-shards',type=int,default=1)
    args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    if not 0<=args.shard<args.num_shards:p.error('--shard must be in [0,num-shards)')
    prepared=load_plan(args.plan.resolve(),args.pair_id,args.motion_type,set(args.tasks.split(',')) if args.tasks else None,args.exclude_pair_id,args.limit)
    prepared=[item for index,item in enumerate(prepared) if index%args.num_shards==args.shard]
    if not prepared:p.error('No candidates in this shard')
    if not args.execute:
        print(json.dumps(dict(protocol=PROTOCOL,status='DRY_RUN',simulation='UNVERIFIED',plan_sha256=sha(args.plan),candidates=[dict(pair_id=x['candidate']['pair_id'],seed=x['candidate']['seed'],recipe=x['recipe']) for x in prepared]),indent=2));return 0
    if args.gpu is None or args.out is None:p.error('--execute requires --gpu and a new --out')
    out=under_run(args.out)
    if out.exists():raise FileExistsError('Refuse existing collection; use a new attempt directory')
    import subprocess
    query=subprocess.run(['nvidia-smi',f'--id={args.gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    compute=subprocess.run(['nvidia-smi',f'--id={args.gpu}','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15)
    if int(query.stdout.strip())!=0 or compute.stdout.strip():raise RuntimeError('Assigned GPU is not completely idle')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),OMP_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
    import eae_launch
    os.environ.update(eae_launch.sim_environment(eae_launch.clean_environment(),args.gpu));os.environ['OMP_NUM_THREADS']='8';out.mkdir(parents=True)
    backend=RobotwinBackend(out/'logs');receipts=[];stop_requested=False
    for index,item in enumerate(prepared):
        receipt=collect_pair(item,backend,out/item['candidate']['pair_id']);receipts.append(receipt)
        progress=dict(protocol=PROTOCOL,status='RUNNING',completed=len(receipts),expected=len(prepared),pair_valid=sum(r['pair_valid'] for r in receipts),last_pair_id=receipt['pair_id'],heartbeat_utc=now(),pid=os.getpid())
        tmp=out/'progress.tmp';tmp.write_text(json.dumps(progress,indent=2)+'\n');os.replace(tmp,out/'progress.json')
        print(json.dumps(progress),flush=True)
        if (out/'STOP_AFTER_PAIR').exists():stop_requested=True;break
    publish(out/'summary.json',dict(protocol=PROTOCOL,status='STOP_REQUESTED' if stop_requested else 'MEASURED',pairs=len(receipts),expected=len(prepared),pair_valid=sum(r['pair_valid'] for r in receipts),plan_sha256=sha(args.plan),generator_sha256=sha(__file__),shard=args.shard,num_shards=args.num_shards,receipts=[str(out/r['pair_id']/'pair_result.json') for r in receipts]))
    return 0

if __name__=='__main__':raise SystemExit(main())
