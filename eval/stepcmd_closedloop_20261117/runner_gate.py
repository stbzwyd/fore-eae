"""Authorized Gate B: paired scene-bootstrap interval, diagnostic not equivalence."""
from closed_common import *
import random, math, time
RULE='claude-stepcmd-gateb-rule-20261117'

def paired_gate(old, new, draws=10000, seed=171117):
 n=len(old)
 if n not in (20,50) or len(new)!=n:raise ValueError('Gate requires 20 or 50 paired scenes')
 if any(type(x) is not bool for x in old+new):raise ValueError('Success must be boolean')
 delta=[int(b)-int(a) for a,b in zip(old,new)]
 rng=random.Random(seed);samples=sorted(100*sum(rng.choices(delta,k=n))/n for _ in range(draws))
 def quantile(q):
  x=q*(draws-1);i=int(x);return samples[i]+(samples[min(i+1,draws-1)]-samples[i])*(x-i)
 low,high=quantile(.025),quantile(.975)
 return dict(status='PASS' if low<=0<=high else 'FAIL',criterion=RULE,total=n,
  old_success=sum(old),new_success=sum(new),delta_pp=100*sum(delta)/n,
  ci95_pp=[low,high],identical=sum(a==b for a,b in zip(old,new)),agreement=sum(a==b for a,b in zip(old,new))/n,
  new_win=delta.count(1),new_loss=delta.count(-1),bootstrap_draws=draws,bootstrap_seed=seed,
  interpretation='Operational bias screen; CI including zero does not establish equivalence',utc=now())

def evaluate(model,task,limit=50):
 root=W/'runs'/model/task;refs=read(W/'REFERENCES.json')[model+'__'+task]
 if len(refs)!=50 or {r['episode'] for r in refs}!=set(range(50)):raise ValueError('Invalid reference panel')
 old=[];new=[]
 for ref in sorted(refs,key=lambda x:x['episode'])[:limit]:
  r=read(root/'taskcmd/episodes'/task/f"episode{ref['episode']:03d}"/'result.json')
  if not r.get('complete') or r.get('seed')!=ref['seed'] or r.get('episode')!=ref['episode']:raise ValueError('Missing or mismatched paired scene')
  old.append(ref['success']);new.append(r['success'])
 result=paired_gate(old,new);target=root/f'RUNNER_GATE_{limit}.json'
 if target.exists():
  previous=read(target)
  if previous.get('criterion')!=RULE:atomic(root/f'RUNNER_GATE.previous.{time.time_ns()}.json',previous)
 atomic(target,result);return result
