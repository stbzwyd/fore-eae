"""Live websocket acceptance: held-out absolute-action scores and N=8 candidate-zero parity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]
FORE = next(p for p in RUN.parents if p.name == 'fore')
sys.path.insert(0, str(RUN/'eval'))
sys.path.insert(0, str(FORE/'starvla'))
from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from ck_heldout_eval import chunk
from eae_launch import atomic
from step_eval import candidate_noise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--atol', type=float, default=.01)
    args = parser.parse_args()
    root = RUN/'eval/results/ck_heldout'
    rows = [json.loads(line) for line in (root/'eval_checkQ_5k_e0.rows.jsonl').read_text().splitlines()]
    chosen = np.linspace(0, len(rows)-1, min(args.samples, len(rows)), dtype=int)
    client = WebsocketClientPolicy('127.0.0.1', args.port)
    results = []
    try:
        assert client.get_server_metadata()['variant'] == 'check_qlora'
        for index in chosen:
            row = rows[index]
            with np.load(root/f"e0/{row['task']}/episode{row['episode']:03d}.npz") as data:
                shot = int(np.flatnonzero(data['shot_frames'] == row['frame'])[0])
                images = [data[c][shot] for c in ('head', 'left', 'right')]
                state = data['qpos'][row['frame']]
                actions = chunk(data['qpos'], row['frame'])[None]
            payload = dict(image=images, state=state, lang=row['prompt'])
            native = client.predict_action(dict(payload, actions=actions, op='score'))
            assert native.get('ok'), native
            assert np.asarray(native['data']['check']).shape == (1, 3) and np.isfinite(native['data']['check']).all()
            answer = client.predict_action(dict(payload, actions=actions, op='score', score_layout='heldout'))
            assert answer.get('ok'), answer
            check = np.asarray(answer['data']['check'])[0]
            error = abs(float(check[0])-row['true'])
            results.append(dict(task=row['task'], episode=row['episode'], frame=row['frame'], expected=row['true'],
                                actual=float(check[0]), abs_error=error, passed=error <= args.atol,
                                native=float(native['data']['check'][0, 0]),
                                native_history_abs_error=abs(float(native['data']['check'][0, 0])-row['true'])))
        noise = candidate_noise(100000, 0, 0, 0, 8)
        infer = client.predict_action(dict(payload, noise=noise[0], op='infer'))
        check = client.predict_action(dict(payload, noise=noise, op='check'))
        assert infer.get('ok') and check.get('ok'), (infer, check)
        parity = float(np.abs(infer['data']['actions']-check['data']['actions'][0]).max())
        report = dict(passed=all(r['passed'] for r in results) and parity < .02, atol=args.atol, samples=results,
                      history_comparison_layout='heldout: 5 observations x 5 candidates',
                      native_history_max_abs=max(r['native_history_abs_error'] for r in results),
                      candidate_zero_max_abs=parity, candidate_zero_tolerance=.02, metadata=client.get_server_metadata())
        atomic(args.out, report)
        print(json.dumps(report, indent=2))
        if not report['passed']: raise SystemExit(1)
    finally:
        client.close()


if __name__ == '__main__':
    main()
