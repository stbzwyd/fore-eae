"""Plot the immutable training readback; no training or evaluation is run."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
raw = json.loads((HERE / 'H20_RAW.json').read_text())
channel = raw['jobs']['formal_channel']['metrics']
shared = raw['jobs']['formal_shared']['metrics']
steps = [r['step'] for r in channel]
fit = [r['metrics']['cc_fit'] for r in channel]
base = [r['metrics']['cc_base_fit'] for r in channel]
gain = [100 * (1 - f / b) for f, b in zip(fit, base)]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white'})
fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), constrained_layout=False)
blue, orange, green = '#2463a7', '#c47321', '#207b62'
a = axes[0, 0]
a.plot(steps, base, color='#8993a1', label='Frozen base, same batches', linewidth=1.8)
a.plot(steps, fit, color=blue, label='Base + command channel', linewidth=2)
a.set(title='Branch samples: fit to target velocity', ylabel='Mean squared error')
a.legend(frameon=False, fontsize=9)
a = axes[0, 1]
a.plot(steps, gain, color=green, linewidth=2)
a.axhline(0, color='#aaaaaa', linewidth=.7)
a.set(title='Channel improvement over its frozen base', ylabel='Error reduction (%)')
a.text(.04, .91, 'Late 500-step window: 22.3%', transform=a.transAxes,
       color=green, weight='bold')
a = axes[1, 0]
nonzero = [r for r in channel if r['step'] > 0]
a.semilogy([r['step'] for r in nonzero],
           [r['metrics']['cc_branch_delta2'] for r in nonzero],
           color=blue, linewidth=2, label='Branch samples')
a.semilogy([r['step'] for r in nonzero],
           [r['metrics']['cc_pres_delta2'] for r in nonzero],
           color=orange, linewidth=2, label='Preservation samples')
a.set(title='Where the channel changes velocity', ylabel='Mean squared correction (log scale)')
a.legend(frameon=False, fontsize=9)
a = axes[1, 1]
a.plot([r['step'] for r in shared], [r['metrics']['fm_loss'] for r in shared],
       color=orange, linewidth=2)
a.set(title='Shared-path control: its own FM loss', ylabel='FM mean squared error')
a.text(.04, .91, 'Different objective / sample scope from channel fit',
       transform=a.transAxes, fontsize=8.5, color='#555555')
for ax in axes.flat:
    ax.set_xlabel('Optimizer step')
    ax.grid(alpha=.2)
    ax.set_xlim(0, 3000)
fig.suptitle('Command-channel training | H20-4 | seed 42', fontsize=15, y=.99)
fig.subplots_adjust(top=.92, bottom=.12, hspace=.36, wspace=.24)
fig.text(.06, .035,
         'Logs include all 32 dimensions and 50 frames. After step 0, each point averages 100 batches.\n'
         'Both runs completed 3000 steps; the last logged window ends at 2900. These curves are training metrics, not rollout success.',
         fontsize=8.5, color='#555555')
for extension in ('png', 'pdf', 'svg'):
    fig.savefig(HERE / ('TRAINING_CURVES.' + extension), dpi=180)
print(HERE / 'TRAINING_CURVES.png')
