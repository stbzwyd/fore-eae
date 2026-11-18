"""Once both CF models reach 30 trials, measure green block displacement on existing traces."""
import fcntl
from statistics import median

from stack_geometry import TASK, analyze_episode
from suite import MODELS, OUT, atomic, completed, directory, now

MODELS_TO_COMPARE = MODELS[1:]
OUTPUT = OUT / 'STACK_GEOMETRY_PAIRED30.json'


def is_blue_first(trial):
    # The first planned grasp in every reverse-stack scene is the blue block.
    first = trial['semantic'].get('first_grasp') or {}
    return bool(first.get('compliant'))


def paired_distance(pairs, field, key, label):
    observations = []
    for ep, (plain, bn) in pairs.items():
        if field in plain and field in bn:
            observations.append((ep, 100*plain[field][key], 100*bn[field][key]))
    def med(values):
        return round(median(values), 3) if observations else None
    return dict(label=label, n=len(observations), episodes=[ep for ep,p,b in observations],
                plain_median_cm=med(p for ep,p,b in observations), bn_median_cm=med(b for ep,p,b in observations),
                paired_delta_median_cm=med(b-p for ep,p,b in observations))


def snapshot(trials, analyze):
    counts = {m:len(x) for m,x in trials.items()}
    if min(counts.values()) < 30:
        return dict(status='waiting',counts=counts)
    plain, bn = (trials[m] for m in MODELS_TO_COMPARE)
    shared = sorted(plain.keys() & bn.keys())
    for ep in shared:
        if plain[ep]['seed'] != bn[ep]['seed']:
            raise ValueError(f'Mismatched scene seed in reverse stack at episode {ep}')
    cohort = [ep for ep in shared if is_blue_first(plain[ep]) and is_blue_first(bn[ep])]
    pairs = {ep:[analyze(model,trials[model][ep]) for model in MODELS_TO_COMPARE] for ep in cohort}
    stages = {}
    for idx, model in enumerate(MODELS_TO_COMPARE):
        rows = [p[idx] for p in pairs.values()]
        stages[model] = dict(cohort=len(cohort), green_step_entered=sum('green_grasp_entry' in r for r in rows),
                             green_grasped=sum(4 in r['advance_commands'] for r in rows),
                             green_placed=sum(6 in r['advance_commands'] for r in rows),
                             sequence_success=sum(r['changed_success'] for r in rows))
    return dict(status='complete',utc=now(),counts=counts,shared=len(shared),shared_episodes=shared,
                both_blue_first=len(cohort),cohort_episodes=cohort,stages=stages,
                definition='XY displacement from the first recorded action boundary to the boundary advancing to green grasp. '
                           'Placement alignment is minimum green-to-blue XY distance during green placement. '
                           'Both stages use the same scenes across models; missing-stage scenes are counted separately.',
                paired_distances=[
                    paired_distance(pairs,'green_grasp_entry','moved_from_start_xy_m','进入抓绿步骤时绿块已偏移'),
                    paired_distance(pairs,'green_on_blue','min_xy_m','放绿块期间绿蓝最小平面距离')],
                episodes={ep:{model:row for model,row in zip(MODELS_TO_COMPARE,pair)} for ep,pair in pairs.items()})


def main():
    with OUTPUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if OUTPUT.exists():
            return
        def cell(model):
            return directory('reorder',model,TASK)
        trials = {model:completed(cell(model),TASK) for model in MODELS_TO_COMPARE}
        def analyze(model,row):
            folder = cell(model)/'episodes'/TASK/f"episode{row['episode']:03d}"
            if (row['task'],row['model'],row['condition']) != (TASK,model,'reorder'):
                raise ValueError(f'Unexpected trial identity at {folder}')
            return analyze_episode(folder,row)
        report = snapshot(trials,analyze)
        if report['status']=='complete':
            atomic(OUTPUT,report)


if __name__=='__main__':
    main()
