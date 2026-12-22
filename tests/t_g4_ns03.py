#!/usr/bin/env python3
"""CPU-only synthetic boundaries for ns03 registry/admission/handoff. No GPU/process signals."""
import copy
import datetime as dt
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'eval'))
import g4_ns03_registry as r
import g4_ns03_handoff as h


def overrides(command):
    return {command[i+1].split('=',1)[0]:json.loads(command[i+1].split('=',1)[1]) for i,x in enumerate(command[:-1]) if x=='--override'}


class Boundaries(unittest.TestCase):
    def test_exact_order_and_configs(self):
        self.assertLess(r.ARMS.index('ctrlpcc_ns03_s42'),r.ARMS.index('v2pcc_ns03_s42'))
        self.assertEqual(len(r.ARMS),12)
        for arm in r.ARMS:
            d=overrides(r.command(arm))
            if 'pcc' in arm:
                self.assertEqual(d['ck_pc_w'],.3)
                self.assertEqual(d['ck_pc_sg_true'],arm=='v2pcc_w03_s42')
                self.assertEqual(d['ck_pc_action_dims'],14)
                self.assertEqual(d['ck_pc_min_remaining'],0 if 'allfr' in arm else 50)
                self.assertEqual(d['ck_pc_ratio'],3 if '_r3_' in arm else 1)
                self.assertEqual(d['ck_sibling_negative'],'nosib' not in arm)
            self.assertEqual('--cf-demos' in r.command(arm),arm.startswith('v2'))
    def test_obsolete_rejected(self):
        for arm in ['ctrlpcc_w03_s42','v2pcc_s42','ctrlpcc_s42']:
            with self.assertRaises(ValueError):r.command(arm)
    def test_smoke_is_v2_and_60(self):
        c=r.command('v2pcc_ns03_s42','synthetic_only')
        self.assertEqual(c[-2:],['--smoke-steps','60'])
        with self.assertRaises(ValueError):r.command('ctrlpcc_ns03_s42','synthetic_only')
    def smoke(self, frac=.267, grad=1., speed=8., last=59, missing=None):
        m={k:1. for k in r.REQUIRED_METRICS};m.update(pc_frac=frac,grad_norm=grad)
        if missing:m.pop(missing)
        text='\n'.join('Step %d: %s'%(s,', '.join(f'{k}={v}' for k,v in m.items())) for s in (0,last))
        return r.smoke_summary(text+'\nrate:'+str(speed)+'s/it')
    def test_smoke_pass_boundaries(self):
        self.assertTrue(self.smoke(frac=.15,speed=10.)['passed']);self.assertTrue(self.smoke(frac=.40)['passed'])
    def test_smoke_frac_rejects(self):
        self.assertFalse(self.smoke(frac=.149)['passed']);self.assertFalse(self.smoke(frac=.401)['passed'])
    def test_smoke_missing_true_cf(self):
        self.assertFalse(self.smoke(missing='pc_e_true')['passed']);self.assertFalse(self.smoke(missing='pc_e_cf')['passed'])
    def test_smoke_nan_grad_speed_step(self):
        for kw in [dict(grad=float('nan')),dict(grad=5.),dict(speed=10.01),dict(last=58)]:self.assertFalse(self.smoke(**kw)['passed'])
    def test_empty_smoke_no_pass(self):self.assertFalse(r.smoke_summary('')['passed'])
    def test_missing_admission_rejected(self):
        with self.assertRaises(FileNotFoundError):r.validate('validation/does_not_exist_ns03.json','validation/also_missing_ns03.json')
    def test_checks_are_not_vacuous(self):
        for d in [dict(checks={}),dict(checks={'x':{'passed':False}}),dict(checks={'x':True})]:
            if d==dict(checks={'x':True}):r.checks_pass(d)
            else:
                with self.assertRaises(ValueError):r.checks_pass(d)
    def test_write_new_rejects_overwrite(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_ns03_',dir=ROOT/'validation') as tmp:
            p=Path(tmp)/'only.json';r.write_new(p,dict(synthetic=True))
            with self.assertRaises(FileExistsError):r.write_new(p,dict(synthetic=True))
    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):r.path('/tmp/outside_ns03.json')
    def test_handoff_waits_all_pinned(self):
        old=dict(pid=123,start_ticks=9,uid=os.getuid(),state='S')
        plan=dict(old_queue=old,old_watcher=dict(old,pid=124),old_child=dict(old,pid=125),arm='v2cknce_s42')
        claim=dict(queue_pid=123,arm='v2cknce_s42',status='complete')
        self.assertFalse(h.ready(plan,[dict(old),None,None],claim,True)[0])
        self.assertTrue(h.ready(plan,[None,None,None],claim,True)[0])
        self.assertFalse(h.ready(plan,[None,None,None],claim,False)[0])
    def test_handoff_terminal_claim_required(self):
        old=dict(pid=123,start_ticks=9,uid=os.getuid(),state='S');plan=dict(old_queue=old,old_watcher=old,old_child=old,arm='v2cknce_s42')
        self.assertFalse(h.ready(plan,[None]*3,dict(queue_pid=123,arm='v2cknce_s42',status='training'),True)[0])
        with self.assertRaises(ValueError):h.ready(plan,[None]*3,dict(queue_pid=99,arm='v2cknce_s42',status='complete'),True)
    def test_handoff_pid_reuse_does_not_signal(self):
        old=dict(pid=123,start_ticks=9,uid=os.getuid(),state='S')
        self.assertFalse(h.same_process(old,dict(old,start_ticks=10)))
        self.assertFalse(h.same_process(old,dict(old,state='Z')))
        self.assertNotIn('os.kill',Path(h.__file__).read_text())
    def test_guard_missing_ready_rejects(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_ns03_',dir=ROOT/'validation') as tmp:
            with self.assertRaises(FileNotFoundError):r.guard_valid(tmp,123,456,os.getpid())
    def test_guard_source_bound_live_and_fresh(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_ns03_',dir=ROOT/'validation') as tmp:
            now=dt.datetime.now(dt.timezone.utc); pid=os.getpid();ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
            d=dict(status='READY',enforce_user_health=True,queue_pid=123,queue_start_ticks=456,
                   queue_script=str(ROOT/'eval/queue_g4_train_ns03.sh'),guard_pid=pid,guard_start_ticks=ticks,
                   source_sha256=r.sha(ROOT/'eval/g4_early_watch.py'),heartbeat_utc=now.isoformat())
            p=Path(tmp)/'ready.json';p.write_text(json.dumps(d));r.guard_valid(tmp,123,456,pid,now)
            d['heartbeat_utc']=(now-dt.timedelta(seconds=121)).isoformat();p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):r.guard_valid(tmp,123,456,pid,now)
    def bash_gate(self, mode):
        text=(ROOT/'eval/queue_g4_train_ns03.sh').read_text()
        functions=text[text.index('run_regression() {'):text.index('event ns03_queue_started')]
        with tempfile.TemporaryDirectory(prefix='synthetic_ns03_bash_',dir=ROOT/'validation') as tmp:
            t=Path(tmp);(t/'logs/g4').mkdir(parents=True);(t/'validation/g4_ns03').mkdir(parents=True);(t/'training').mkdir()
            fake=t/'fakejax';fake.write_text('#!/bin/bash\necho FAKE_PHASE >> "$FAKE_CALLS"\nexit 0\n');fake.chmod(0o700)
            prelude = r'''set -euo pipefail
RUN=$1; MODE=$2; JAX="$RUN/fakejax"; REG=synthetic; REGRESSION="$RUN/receipt.json"; SMOKE="$RUN/smoke.json"
PREFLIGHT_SHA=synthetic; stamp=synthetic; ADMISSION=(); WATCHER_PID=; export FAKE_CALLS="$RUN/calls"
validate_pinned() { [[ $MODE != validate_fail ]]; }
wait_gpu() { [[ $MODE != gpu_fail ]]; }
event() { echo "$1" >> "$RUN/events"; }
python3() {
  if [[ ${1:-} == - ]]; then command python3 "$@"; return; fi
  case ${2:-} in
    regression-valid) [[ $MODE != b0_fail ]];;
    smoke-check) [[ $MODE != smoke_fail ]];;
    command) printf '%s\0' a b c d e f g h i j k l;;
    progress|smoke-valid) return 0;;
    *) return 2;;
  esac
}
'''
            invoke='run_smoke' if mode in ('gpu_fail','smoke_fail') else 'run_regression'
            script=prelude+functions+'\nif '+invoke+'; then echo FORMAL >> "$RUN/calls"; fi\n'
            got=subprocess.run(['bash','-c',script,'synthetic',str(t),mode],capture_output=True,text=True)
            self.assertEqual(got.returncode,0,got.stderr)
            calls=(t/'calls').read_text() if (t/'calls').exists() else ''
            events=(t/'events').read_text() if (t/'events').exists() else ''
            self.assertNotIn('FORMAL',calls)
            self.assertNotIn('smoke_pass',events)
            self.assertNotIn('regression_pass',events)
            if mode in ('validate_fail','gpu_fail'):self.assertNotIn('FAKE_PHASE',calls)
    def test_bash_validation_failure_stops(self): self.bash_gate('validate_fail')
    def test_bash_gpu_wait_failure_stops(self): self.bash_gate('gpu_fail')
    def test_bash_b0_receipt_failure_stops(self): self.bash_gate('b0_fail')
    def test_bash_smoke_check_failure_stops(self): self.bash_gate('smoke_fail')
    def test_real_admission_refs_cpu_only(self):
        p7=json.loads((ROOT/'tests/t_pcc_sg_cpu_results.json').read_text())
        r.checks_pass(p7,r.P7_CHECKS)
        self.assertEqual(p7['status'],'PASS')
        r.hashes(p7['source_sha256'])
        self.assertEqual(p7['p5_original_result_sha256'],r.sha(ROOT/'tests/t_pcc_results.json'))


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Boundaries)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    record=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
       errors=len(result.errors),failures=len(result.failures),scope='CPU synthetic boundaries and actual P7 receipt integrity; no GPU/regression/smoke executed',
       source_sha256={str(p.relative_to(ROOT)):r.sha(p) for p in [Path(__file__),Path(r.__file__),Path(h.__file__),ROOT/'eval/queue_g4_train_ns03.sh']})
    output=ROOT/'validation/g4_ns03/queue_cpu_results_release.json';output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
