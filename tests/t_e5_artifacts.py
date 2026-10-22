"""Validate real E5 smoke artifacts before expanding to the complete evaluation panel."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN/'eval'))
from eae_launch import atomic
from step_artifacts import digest
from step_e0_report import follow


def validate(root):
    spec = json.loads((root/'spec.json').read_text())
    rows, conditions = 0, set()
    source = Path(spec['expert_source'])
    for path in root.glob('*/episode*/result.json'):
        result = json.loads(path.read_text())
        assert not result.get('skipped'), result
        assert digest(path.parent/'expert.pkl') == digest(source/path.parent.parent.name/path.parent.name/'expert.pkl')
        for row in result['rollouts']:
            tag = f"step{row['step']}_{row['condition']}"
            conditions.add(row['condition']); rows += 1
            if spec['worker'] == 'step_oracle.py':
                assert len(row['candidates']) == spec['candidates'] and row['complete']
                with np.load(path.parent/f'{tag}_candidates.npz') as data:
                    assert data['cands'].shape == (spec['candidates'], 50, 14)
                    assert np.isfinite(data['check']).all() and np.isfinite(data['check_true']).all()
                for c in row['candidates']:
                    with np.load(path.parent/f"{tag}_candidate{c['index']:02d}.npz") as data:
                        labels = follow(row, data, result['objects'])
                        expected = labels[0] if row['condition'] == 'arm' else labels[1]
                        assert c['follow'] == expected and c['actions'] == len(data['ee']) == 50
                        assert c['demo_step'] == bool(data['ok'].any())
            else:
                with np.load(path.parent/f'{tag}.npz') as data:
                    count = row['calls']
                    assert data['cands'].shape == (count, spec['candidates'], 50, 14)
                    assert data['check'].shape == data['check_true'].shape == (count, spec['candidates'], 3)
                    expected = np.zeros(count, int) if spec['select'] == 'first' else np.argmax(data['check'][:, :, 0], axis=1)
                    np.testing.assert_array_equal(data['chosen'], expected)
                    # E0 stores first_chunk as float32; official denormalization may return
                    # float64 candidates. Verify the documented storage cast, not dtype drift.
                    np.testing.assert_array_equal(data['first_chunk'], data['cands'][0, expected[0]].astype(data['first_chunk'].dtype))
                    assert int(data['call_executed'].sum()) == row['actions'] == len(data['ee'])
                    np.testing.assert_array_equal(data['call_start'], np.r_[0, data['call_executed'].cumsum()[:-1]])
                    assert all(np.isfinite(data[k]).all() for k in ('cands', 'check', 'check_true'))
    assert rows > 0 and 'arm' in conditions and 'object' in conditions, (rows, conditions)
    return dict(name=root.name, passed=True, rollouts=rows, conditions=sorted(conditions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--names', nargs='+', default=['e5_smoke_first_n8', 'e5_smoke_score_n8', 'e5_smoke_oracle_n16'])
    args = parser.parse_args()
    results = [validate(RUN/'eval/results'/name) for name in args.names]
    atomic(args.out, dict(passed=True, results=results))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
