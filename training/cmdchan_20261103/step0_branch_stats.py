"""Step 0 (CPU only): are same-start CF variants truly identical at the branch
point, and how many frames until they diverge? Read-only over the CF pack."""
import collections, json, sys
from pathlib import Path
import numpy as np

pack = Path(sys.argv[1]); out = Path(sys.argv[2])
segs = json.loads((pack/'segments.json').read_text())
state = np.load(pack/'state.npy', mmap_mode='r')
images = np.load(pack/'images.npy', mmap_mode='r')
groups = collections.defaultdict(list)
for s in segs:
    groups[s['group']].append(s)
kinds = collections.Counter(s['kind'] for s in segs)
rows = []
for g, vs in groups.items():
    true = [v for v in vs if v['kind'] == 'true']
    if not true:
        continue
    t = true[0]
    for v in vs:
        if v is t:
            continue
        ds0 = float(np.abs(state[v['lo']] - state[t['lo']]).max())
        di0 = float(np.abs(images[v['lo']].astype(np.int16) - images[t['lo']].astype(np.int16)).mean())
        n = min(v['hi']-v['lo'], t['hi']-t['lo'])
        d = np.abs(np.asarray(state[v['lo']:v['lo']+n]) - np.asarray(state[t['lo']:t['lo']+n])).max(axis=1)
        div = int(np.argmax(d > 0.02)) if (d > 0.02).any() else n
        rows.append(dict(group=g, kind=v['kind'], task=v['task'], caption=v['caption'], true=t['caption'],
                         state_diff0=ds0, image_diff0=di0, diverge_frame=div, len=n,
                         seg_len_true=t['hi']-t['lo'], seg_len_var=v['hi']-v['lo']))
summary = {}
for k in sorted({r['kind'] for r in rows}):
    rs = [r for r in rows if r['kind'] == k]
    a = lambda key: np.asarray([r[key] for r in rs], float)
    summary[k] = dict(pairs=len(rs), tasks=len({r['task'] for r in rs}),
        state_diff0_max=float(a('state_diff0').max()), state_diff0_median=float(np.median(a('state_diff0'))),
        image_diff0_median=float(np.median(a('image_diff0'))), image_diff0_p90=float(np.percentile(a('image_diff0'), 90)),
        diverge_frame_p10_50_90=[float(np.percentile(a('diverge_frame'), q)) for q in (10, 50, 90)],
        seg_len_median=float(np.median(a('seg_len_var'))))
report = dict(pack=str(pack), segments=len(segs), groups=len(groups), segment_kinds=dict(kinds),
              images_shape=list(images.shape), state_shape=list(state.shape), by_kind=summary)
out.write_text(json.dumps(dict(report=report, rows=rows), indent=1))
print(json.dumps(report, indent=1))
