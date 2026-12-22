"""CPU-only activation contracts. No network, GPU, production process or receipt writes."""
import base64
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import os
import signal
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('activate_tested',ROOT/'eval/h20_pool_activate.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='synthetic_activation_',dir=ROOT/'scratch')
        self.base=Path(self.tmp.name);self.plan=self.base/'plan.json'
        self.plan.write_text('{}');self.hash=a.sha(self.plan)
        self.service=object.__new__(a.Activator)
        self.service.args=types.SimpleNamespace(plan=self.plan)
        self.service.plan={'source_sha256':{'file':'sha'}};self.service.plan_sha=self.hash
        self.writes=[];self.service.write=lambda status,**facts:self.writes.append((status,facts))
        self.validate=patch.object(a,'validate_plan',return_value=self.service.plan);self.validate.start()
        self.basepatch=patch.object(a,'BASE',self.base);self.basepatch.start()
    def tearDown(self):self.basepatch.stop();self.validate.stop();self.tmp.cleanup()
    def info(self,**values):
        row=dict(keeper_alive=False,driver_alive=False,keeper={},driver={},workflow={},pool_heartbeat={},installed=True,source_manifest={'source_sha256':{'file':'sha'}});row.update(values);return row
    def tick(self,info,reply=None):
        with patch.object(a,'rpc',return_value=reply or {}) as rpc,patch.object(a,'remote_info',return_value=info),patch.object(a,'launch_remote',return_value={'identity':{'pid':1},'log':'synthetic.log'}) as launch,patch.object(a,'sync_command',return_value='synthetic sync') as sync:
            self.service.tick();return rpc.call_count,launch.call_count,sync.call_count
    def test_network_failure_never_syncs_or_launches(self):
        with patch.object(a,'rpc',side_effect=a.Network('synthetic network down')),patch.object(a,'remote_info') as info,patch.object(a,'launch_remote') as launch:
            with self.assertRaises(a.Network):self.service.tick()
            info.assert_not_called();launch.assert_not_called()
    def test_fresh_matching_keeper_is_active_no_launch(self):
        self.assertEqual(self.tick(self.info(keeper_alive=True,pool_heartbeat={'heartbeat_utc':a.now()})),(1,0,0))
        self.assertEqual(self.writes[-1][0],'ACTIVE')
    def test_keeper_without_heartbeat_not_active(self):
        self.tick(self.info(keeper_alive=True));self.assertEqual(self.writes[-1][0],'KEEPER_WAITING_HEARTBEAT')
    def test_keeper_with_wrong_source_is_rejected(self):
        with self.assertRaises(a.Review):self.tick(self.info(keeper_alive=True,source_manifest={}))
    def test_live_driver_is_adopted_without_duplicate(self):
        self.assertEqual(self.tick(self.info(driver_alive=True)),(1,0,0));self.assertEqual(self.writes[-1][0],'ACTIVATING')
    def test_contract_failure_latches_without_launch(self):
        with self.assertRaises(a.Review):self.tick(self.info(workflow={'status':'FAILED_REVIEW','error':'synthetic contract'}))
    def test_retryable_hold_recovery_can_launch_again(self):
        a.atomic(self.base/'sync_verified.json',{'plan_sha256':self.hash})
        self.assertEqual(self.tick(self.info(workflow={'status':'FAILED_REVIEW','retryable':True})),(1,1,0))
    def test_lost_remote_manifest_resyncs_even_with_local_receipt(self):
        a.atomic(self.base/'sync_verified.json',{'plan_sha256':self.hash})
        self.assertEqual(self.tick(self.info(source_manifest={}),{'status':'SYNC_VERIFIED'}),(2,1,1))
    def test_missing_local_sync_receipt_requires_verification(self):
        self.assertEqual(self.tick(self.info(),{'status':'SYNC_VERIFIED'}),(2,1,1))
    def test_sync_failure_cannot_launch(self):
        with self.assertRaises(a.Review):self.tick(self.info(),{'status':'not-pass'})
    def test_running_plan_cannot_be_replaced(self):
        self.plan.write_text('{"different":true}')
        with patch.object(a,'rpc') as rpc:
            with self.assertRaises(a.Review):self.service.tick()
            rpc.assert_not_called()
    def test_default_inspect_has_no_rpc_or_state_mutation(self):
        with patch.object(sys,'argv',['activate','--plan',str(self.plan)]),patch.object(a,'rpc') as rpc,contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(a.main(),0);rpc.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())['status'],'INSPECT_ONLY')
        self.assertEqual(sorted(x.name for x in self.base.iterdir()),['plan.json'])
    def test_transport_nonzero_marker_probe_is_network(self):
        result=types.SimpleNamespace(returncode=1,stdout='',stderr='synthetic gateway unavailable')
        with patch.object(a.subprocess,'run',return_value=result):
            with self.assertRaises(a.Network):a.rpc('marker',expect_json=False)
    def test_remote_contract_nonzero_is_review(self):
        result=types.SimpleNamespace(returncode=1,stdout='',stderr='synthetic source mismatch')
        with patch.object(a.subprocess,'run',return_value=result):
            with self.assertRaises(a.Review):a.rpc('contract')
    def test_generated_remote_launch_compiles_and_is_detached(self):
        with patch.object(a,'rpc',return_value={}) as rpc:a.launch_remote()
        command=rpc.call_args.args[0];code=shlex.split(command)[3];compile(code,'launch','exec')
        self.assertIn('fcntl.LOCK_EX',code);self.assertIn("p['argv']==command",code)
        self.assertIn('start_new_session=True',code);self.assertIn('signal.SIG_IGN',code)
    def test_remote_sync_refuses_unknown_source_before_any_write(self):
        first=self.base/'first.py';first.write_text('old first')
        bad=self.base/'bad.py';bad.write_text('unknown protected code')
        rows=[]
        for path,data,allowed in [(first,b'new first',[a.sha(first)]),(bad,b'new bad',[])]:
            rows.append(dict(path=path.name,sha256=hashlib.sha256(data).hexdigest(),data=base64.b64encode(data).decode(),core=True,allowed_prior=allowed))
        plan={'files':rows,'source_sha256':{r['path']:r['sha256'] for r in rows}}
        with patch.object(a,'ROOT',self.base):code=shlex.split(a.sync_command(plan,'synthetic-plan'))[3]
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertEqual(first.read_text(),'old first');self.assertEqual(bad.read_text(),'unknown protected code')
    def test_remote_sync_verifies_and_publishes_manifest(self):
        payload=b'synthetic payload';row=dict(path='eval/test.py',sha256=hashlib.sha256(payload).hexdigest(),data=base64.b64encode(payload).decode(),core=True,allowed_prior=[])
        plan={'files':[row],'source_sha256':{row['path']:row['sha256']}}
        with patch.object(a,'ROOT',self.base):code=shlex.split(a.sync_command(plan,'synthetic-plan'))[3]
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual((self.base/row['path']).read_bytes(),payload)
        self.assertEqual(json.loads(result.stdout)['status'],'SYNC_VERIFIED')
        manifest=json.loads((self.base/'validation/h20_pool_activation/source_manifest.json').read_text());self.assertEqual(manifest['plan_sha256'],'synthetic-plan')
    def test_plan_is_frozen_and_embedded_hash_checked(self):
        self.validate.stop()
        try:
            real=self.base/'real.json';a.prepare(real);a.validate_plan(real)
            with self.assertRaises(FileExistsError):a.prepare(real)
            content=json.loads(real.read_text());content['files'][0]['data']=base64.b64encode(b'synthetic wrong').decode();real.write_text(json.dumps(content))
            with self.assertRaises(a.Review):a.validate_plan(real)
        finally:self.validate.start()
    def recover_fixture(self,replacement=False,uid=None):
        source=ast.parse((ROOT/'transfers/h20_pool_activate.py').read_text())
        functions=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('same','recover_hold')],type_ignores=[])
        old=dict(pid=123,start_ticks=99,uid=os.getuid() if uid is None else uid,argv=['synthetic-old-controller'],state='T')
        saved=[]
        def read(path,default):
            if path.name=='old_controller_hold_intent.json':return {'identity':old}
            if path.name=='activation.json':return {'keeper':{'pid':456}} if replacement else {}
            return default
        pool=types.SimpleNamespace(read=read,identity=lambda pid:dict(old),atomic=lambda p,v:saved.append(v),now=a.now)
        namespace=dict(pool=pool,STATE=self.base,BASE=self.base,ROOT=self.base,os=os,signal=signal,controllers=lambda path:[])
        exec(compile(functions,'remote-recovery-functions','exec'),namespace)
        return namespace,saved
    def test_remote_hold_rollback_only_exact_old_process(self):
        namespace,saved=self.recover_fixture()
        with patch.object(os,'pidfd_open',return_value=998),patch.object(os,'close'),patch.object(signal,'pidfd_send_signal') as send:
            self.assertTrue(namespace['recover_hold'](RuntimeError('synthetic failure')))
            send.assert_called_once_with(998,signal.SIGCONT)
        self.assertEqual(saved[-1]['status'],'OLD_CONTROLLER_RESUMED')
    def test_any_prior_replacement_receipt_prevents_old_resume(self):
        namespace,saved=self.recover_fixture(replacement=True)
        with patch.object(os,'pidfd_open') as openfd,patch.object(signal,'pidfd_send_signal') as send:
            self.assertTrue(namespace['recover_hold'](RuntimeError('synthetic failure')));openfd.assert_not_called();send.assert_not_called()
        self.assertEqual(saved[-1]['status'],'REPLACEMENT_EXISTS_KEEP_HELD')
    def test_foreign_owner_never_signalled(self):
        namespace,_=self.recover_fixture(uid=os.getuid()+1)
        with patch.object(os,'pidfd_open') as openfd:
            self.assertFalse(namespace['recover_hold'](RuntimeError('synthetic failure')));openfd.assert_not_called()
    def test_missing_activation_receipt_reuses_keeper_with_either_adopt_mode(self):
        source=ast.parse((ROOT/'transfers/h20_pool_activate.py').read_text())
        functions=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='matching_keeper'],type_ignores=[])
        namespace=dict(ROOT=self.base,BASE=self.base);exec(compile(functions,'keeper-match','exec'),namespace)
        command=['synthetic-python','-u',str(self.base/'eval/h20_pool.py'),'--run']
        prefix=['python3','-u',str(self.base/'eval/g4_keeper.py')]
        service=['h20_pool',str(self.base/'heartbeat.json'),'1200','--',*command]
        for mode in ([],['--adopt-pid','123']):self.assertTrue(namespace['matching_keeper']({'argv':prefix+mode+service},command))
        self.assertFalse(namespace['matching_keeper']({'argv':prefix+['--adopt-pid','invalid']+service},command))
        self.assertFalse(namespace['matching_keeper']({'argv':prefix+service},['wrong-service']))

if __name__=='__main__':unittest.main(verbosity=2)
