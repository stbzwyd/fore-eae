"""Variant click goals: same button geometry, pressing hand must be closed.

The official task binds its closed-gripper check to initial object side. That
check is retained as a diagnostic, but cannot be the swapped-hand task goal.
No requested-arm input reaches this goal; hand following is scored separately.
"""
import numpy as np

def closed_contact_goal(contacts, closed):
    return any(bool(contacts[a]) and bool(closed[a]) for a in ('left','right'))

def button_contacts(env,task):
    actor=env.alarm if task=='click_alarmclock' else env.bell
    prefix='046_alarm-clock' if task=='click_alarmclock' else '050_bell'
    point=np.asarray(actor.get_contact_point(0)[:3])
    eps=.03 if task=='click_alarmclock' else .025
    links={a:{g[0].child_link.get_name() for g in getattr(env.robot,a+'_gripper')} for a in ('left','right')}
    if links['left'] & links['right']:
        raise RuntimeError('Ambiguous gripper links in variant goal')
    contacts={a:False for a in links}
    for contact in env.scene.get_contacts():
        if not len(contact.points):continue
        x,y=[b.entity.name for b in contact.bodies]
        matched=lambda n:n==actor.get_name() or prefix in n
        if not matched(x) and not matched(y):continue
        other=y if matched(x) else x
        for a in links:
            if other not in links[a]:continue
            for p in contact.points:
                d=np.abs(np.asarray(p.position)-point)
                contacts[a]|=bool(np.all(d[:2]<eps) and d[2]<.03)
    return contacts

def install(env,task):
    if task not in ('click_alarmclock','click_bell'):return
    native=env.check_success
    env._variant_goal_seen=False
    env._variant_native_goal_seen=False
    def check_success():
        # Native stage_success_tag is written only by the original predicate.
        env._variant_native_goal_seen |= bool(native())
        contacts=button_contacts(env,task)
        closed={a:bool(getattr(env,'is_'+a+'_gripper_close')()) for a in ('left','right')}
        env._variant_goal_seen |= closed_contact_goal(contacts,closed)
        return env._variant_goal_seen
    env.check_success=check_success
