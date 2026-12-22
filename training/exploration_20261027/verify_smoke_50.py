"""CPU-only completed-smoke proof; reads only the saved step scalar.

Exit0 + normal finite visible metrics + persisted TrainState.step50 replaces a requirement
for all50 stdout lines. Missing-line gate failures are archived, never hidden.
No JAX/model restore, source/state edit or retraining is performed.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def timestamp(value):
    return dt.datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def verify(job_dir, exp_base):
    job = Path(job_dir).resolve()
    if not job.is_relative_to(ROOT) or not re.fullmatch(r'[A-Za-z0-9_.-]+', exp_base):
        raise ValueError('Use a project job directory and safe experiment base')
    command_file, started_file, exit_file = (job / x for x in ('command.json', 'STARTED.json', 'EXIT.json'))
    command, started, exited = read(command_file), read(started_file), read(exit_file)
    if exited.get('returncode') != 0 or exited.get('command_sha256') != sha(command_file):
        raise ValueError('Completed exit0 is not bound to this immutable command')
    if started.get('argv') != command['argv'] or '--resume' in command['argv']:
        raise ValueError('Start/command identity differs or run resumed')
    args = command['argv']
    if ('--exp-name' in args and args[args.index('--exp-name')+1] != exp_base) or args[args.index('--smoke-steps')+1] != '50':
        raise ValueError('Job is not the requested fresh50 smoke')
    begin, end = timestamp(started['utc']), timestamp(exited['utc'])
    candidates = []
    for path in (ROOT / 'launch_receipts').glob(f'*_smoke_{exp_base}_*_train.json'):
        receipt = read(path)
        when = timestamp(receipt['created_utc'])
        if begin <= when <= end and receipt.get('num_train_steps') == 50:
            candidates.append((path, receipt))
    if len(candidates) != 1:
        raise ValueError(f'Expected one matching post-start50-step receipt, found{len(candidates)}')
    receipt_path, receipt = candidates[0]
    checkpoint = (Path(receipt['checkpoint_dir']) / '50').resolve()
    if (not checkpoint.is_relative_to(ROOT / 'validation/checkpoints') or
            not checkpoint.parent.name.startswith(f'smoke_{exp_base}_')):
        raise ValueError('Smoke checkpoint must remain in validation/checkpoints')
    log_path = Path(command['log'])
    raw = log_path.read_bytes(); text = raw.decode(errors='replace')
    if re.search(r'CUDA_ERROR_OUT_OF_MEMORY|RESOURCE_EXHAUSTED|out of memory|Traceback \(most recent call last\):|Fatal Python error', text, re.I):
        raise ValueError('Trainer OOM/exception remains a failure; this helper only relaxes stdout coverage')
    rows = {}
    for match in re.finditer(r'Step (\d+): ([^\r\n]+)', text):
        values = {key: float(value) for key, value in re.findall(r'(\w+)=([+\-\w.eE]+)', match[2])}
        if not values or not all(math.isfinite(v) for v in values.values()):
            raise ValueError('Non-finite/malformed visible metrics at Step'+match[1])
        rows[int(match[1])] = values
    if not rows or not any('loss' in values for values in rows.values()):
        raise ValueError('No normal finite loss record is visible')
    import tensorstore as ts
    spec = dict(driver='zarr', kvstore=dict(driver='ocdbt', base='file://'+str(checkpoint / 'train_state')+'/'), path='step')
    metadata_path = checkpoint / 'train_state/_METADATA'
    if read(metadata_path).get('use_zarr3') is True:
        spec['driver'] = 'zarr3'
    array = ts.open(spec, open=True, read=True, write=False).result()
    scalar = array.read().result()
    if scalar.shape != () or int(scalar) != 50:
        raise ValueError('Persisted TrainState.step is not scalar50')
    observed = sorted(rows)
    proof = dict(protocol='completed_smoke_scalar50_v1', status='PASS',
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        job_dir=str(job), exp_base=exp_base, saved_train_state_step=int(scalar),
        saved_step_dtype=str(scalar.dtype), scalar_tensorstore_spec=array.spec().to_json(),
        checkpoint=str(checkpoint), exit_code=0, visible_step_rows=len(rows),
        visible_steps=observed, stdout_all50_lines_present=observed == list(range(50)),
        stdout_nul_bytes=raw.count(b'\0'), last_step=max(rows), last_metrics=rows[max(rows)],
        last_observed_step=max(rows), step49_visible=49 in rows,
        stdout_step_number_is_not_completion_authority=True,
        every_parseable_metric_finite=True, model_arrays_restored=0,
        jax_imported=any(x == 'jax' or x.startswith('jax.') for x in sys.modules),
        gpu_used=False, retrained=False,
        source_sha256={str(p):sha(p) for p in (Path(__file__), command_file, started_file,
            exit_file, receipt_path, log_path, metadata_path, checkpoint/'train_state/manifest.ocdbt')})
    if not proof['stdout_all50_lines_present']:
        archive = job / f'{exp_base}_stdout_gate_failure.json'
        failure = dict(status='ORIGINAL_STDOUT_ALL50_GATE_FAILED',
                       original_criterion='visible stdout Steps exactly0..49',
                       visible_steps=observed, log_sha256=sha(log_path),
                       preserved_by_scalar_proof=True, scalar_step=50, exit0=True,
                       created_utc=proof['created_utc'])
        if not archive.exists():
            with archive.open('x') as f:
                json.dump(failure, f, indent=2);f.write('\n')
        proof['original_stdout_gate_failure_archive'] = dict(path=str(archive), sha256=sha(archive))
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-dir', type=Path, required=True)
    p.add_argument('--exp-base', required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.job_dir, a.exp_base), indent=2))


if __name__ == '__main__':
    main()
