"""step_eval.py with canonical-path candidate selection (BoN with the check query inside the VLA).

step_eval.sample_candidates selects by the raw op=check score that the sampling pass returns; E5 found it disagrees
with the op=score path (mean -1.19, top-1 agreement 67%). This worker keeps everything else of step_eval.py and
replaces the selection score with op=score of the same candidates under the instruction actually given (`text`):
  check      (n, 3) op=score under the given instruction (counterfactual or caption)  -> select='score' uses check[:, 0]
  check_true (n, 3) op=score under the true step caption (as in step_eval.py)
The raw op=check scores are not stored. For the step condition text == caption, so one op=score request serves both.
  launched by: step_canon_launch.py (eae_launch.py --arm step --worker step_eval_canon.py)
"""
import numpy as np

import step_eval


def sample_candidates(client, images, state, text, caption, noise):
    cands, _, check_true = original(client, images, state, text, caption, noise)
    if text == caption:
        return cands, check_true, check_true
    answer = client.predict_action(dict(image=images, state=state, lang=text, actions=cands, op='score'))
    if not answer.get('ok'): raise RuntimeError(str(answer))
    check = np.asarray(answer['data']['check'])
    assert check.shape == check_true.shape and np.isfinite(check).all()
    return cands, check, check_true


original = step_eval.sample_candidates
step_eval.sample_candidates = sample_candidates

if __name__ == '__main__':
    step_eval.main()
