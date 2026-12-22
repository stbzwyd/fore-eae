"""Current-state oracle and key-action attribution; no future/expert index inputs."""
import math

ARMS=('left','right')
CONFIG=dict(actual_closed_max=.70,held_distance=.22,lift_m=.025,transport_m=.025,pad_xy_m=.04)

def distance(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

class Controller:
    def __init__(self,task,requested_arm,initial_position):
        assert task in ('beat_block_hammer','move_pillbottle_pad') and requested_arm in ARMS
        self.task,self.arm,self.initial=task,requested_arm,list(initial_position)
        self.grasp={a:False for a in ARMS};self.lift={a:False for a in ARMS};self.transport={a:False for a in ARMS}
        self.strike={a:False for a in ARMS};self.contact_seen={a:False for a in ARMS}
        self.held={a:False for a in ARMS};self.goal_seen=False;self.events=[];self.last=None
    def update(self,s):
        self.last=s;position=s['actor'];raised=position[2]-self.initial[2]>=CONFIG['lift_m'];moved=distance(position[:2],self.initial[:2])>=CONFIG['transport_m']
        for arm in ARMS:
            old=(self.grasp[arm],self.lift[arm],self.transport[arm],self.strike[arm])
            contact=bool(s['contact'][arm]);closed=s['actual_openness'][arm]<=CONFIG['actual_closed_max']
            self.contact_seen[arm]|=contact
            if contact and closed:self.grasp[arm]=True
            # Persistence requires earlier real closed-finger contact. Proximity alone cannot establish ownership.
            self.held[arm]=closed and (contact or (self.held[arm] and distance(s['ee'][arm],position)<CONFIG['held_distance']))
            if self.held[arm] and raised:self.lift[arm]=True
            if self.held[arm] and moved:self.transport[arm]=True
            if self.task=='beat_block_hammer' and s['goal'] and self.held[arm] and self.lift[arm]:self.strike[arm]=True
            new=(self.grasp[arm],self.lift[arm],self.transport[arm],self.strike[arm])
            if new!=old:self.events.append(dict(tick=s.get('tick'),command=s.get('command'),arm=arm,grasp=new[0],lift=new[1],transport=new[2],strike=new[3]))
        self.goal_seen|=bool(s['goal'])
    def operated(self,arm):
        return self.grasp[arm] and self.lift[arm] and (self.strike[arm] if self.task=='beat_block_hammer' else self.transport[arm])
    def phase(self):
        if self.goal_seen:return 'done'
        s=self.last
        if s is None:return 'grasp'
        if self.task=='move_pillbottle_pad' and self.transport[self.arm] and distance(s['actor'][:2],s['target'][:2])<CONFIG['pad_xy_m'] and s['actor'][2]<self.initial[2]+CONFIG['lift_m']:return 'release'
        if not self.held[self.arm]:return 'grasp'
        if not self.lift[self.arm]:return 'lift'
        return 'strike' if self.task=='beat_block_hammer' else 'place'
    def prompt(self):
        a=self.arm;p=self.phase()
        if self.task=='beat_block_hammer':
            return {'grasp':f'grasp the hammer with the {a} arm','lift':f'lift the hammer with the {a} arm','strike':f'move the hammer onto the block with the {a} arm','done':f'Finish hitting the block with the hammer using the {a} arm.'}[p]
        return {'grasp':f'grasp the pill bottle with the {a} arm','lift':f'lift the pill bottle with the {a} arm','place':f'place the pill bottle on the pad with the {a} arm','release':f'release the pill bottle from the {a} gripper','done':f'Finish placing the pillbottle on the pad using the {a} arm.'}[p]
    def verdict(self,original_goal):
        other=ARMS[1-ARMS.index(self.arm)];requested=self.operated(self.arm);substitution=self.operated(other)
        # No goal => ordinary failure. A goal with neither attributed operator remains explicitly unknown.
        constrained=bool(original_goal and requested and not substitution) if not original_goal or requested or substitution else None
        return dict(original_goal_success=bool(original_goal),requested_arm_key_actions=requested,other_arm_substitution=substitution,
                    other_arm_target_contact=self.contact_seen[other],constrained_success=constrained,attribution='known' if constrained is not None else 'unknown',
                    grasp=self.grasp,lift=self.lift,transport=self.transport,strike=self.strike,events=self.events)
