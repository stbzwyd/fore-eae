"""Read-only transport/readiness and exclusive-source deployment fixtures."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('recovery_live',ROOT/'eval/recovery_live_20261026.py')
live=importlib.util.module_from_spec(spec);spec.loader.exec_module(live)


class TransportTests(unittest.TestCase):
    def test_complete_nonced_reply_survives_exit255(self):
        raw=b'noise\n'+json.dumps(dict(nonce='fresh',host='expected',status='LIVE')).encode()+b'\n'
        result=live.parse_reply(raw,'fresh','expected',255)
        self.assertTrue(result['transport_exit_lost'])
        self.assertEqual(result['status'],'LIVE')

    def test_wrong_nonce_host_truncation_and_duplicates_are_rejected(self):
        row=json.dumps(dict(nonce='fresh',host='expected')).encode()
        for raw in (b'{',row+row, row+b'\n'+row, b'{}',row):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                live.parse_reply(raw,'other' if raw==row else 'fresh','expected',255)

    def test_only_complete_four_input_panels_can_trigger(self):
        snapshot=dict(runs={name:dict(scene_files=160,summary=dict(complete=True,episodes=160,expected=160))
                            for name in live.PCC_RUNS})
        self.assertTrue(live.ready(snapshot))
        for name in live.PCC_RUNS:
            snapshot['runs'][name]['scene_files']=159
            self.assertFalse(live.ready(snapshot))
            snapshot['runs'][name]['scene_files']=160
        snapshot['runs'][live.PCC_RUNS[0]]['summary']['complete']=False
        self.assertFalse(live.ready(snapshot))

    def test_progress_fingerprint_ignores_clock_but_detects_scene_changes(self):
        a=dict(utc='old',transport_exit=0,slots={'h204a':dict(pid=1,phase='running',stage='x',age_s=3)},
               runs={'x':dict(scene_files=2)})
        b=json.loads(json.dumps(a));b['utc']='new';b['transport_exit']=255;b['slots']['h204a']['age_s']=30
        self.assertEqual(live.change_fingerprint(a),live.change_fingerprint(b))
        b['runs']['x']['scene_files']=3
        self.assertNotEqual(live.change_fingerprint(a),live.change_fingerprint(b))

    def test_deployment_is_exclusive_and_same_bytes_adoptable(self):
        live.STATE.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='test_source_',dir=live.STATE) as tmp:
            root=Path(tmp);data=b'fixture source\n';digest=hashlib.sha256(data).hexdigest()
            payload=dict(files={'eval/example.py':dict(base64=base64.b64encode(data).decode(),sha256=digest)})
            for _ in range(2):
                namespace=dict(ROOT=root,payload=payload,base64=base64,hashlib=hashlib,os=__import__('os'),reply={})
                exec(live.DEPLOY,namespace)
                self.assertEqual(namespace['reply']['status'],'SOURCE_VERIFIED')
            changed=dict(files={'eval/example.py':dict(base64=base64.b64encode(b'changed').decode(),
                                                       sha256=hashlib.sha256(b'changed').hexdigest())})
            with self.assertRaises(AssertionError):
                exec(live.DEPLOY,dict(ROOT=root,payload=changed,base64=base64,hashlib=hashlib,os=__import__('os'),reply={}))
            self.assertEqual((root/'eval/example.py').read_bytes(),data)

    def test_embedded_cpu_runner_is_valid_python(self):
        compile(live.RUNNER,'pcc_cpu_runner.py','exec')
        compile(live.E1_RUNNER,'e1_cpu_runner.py','exec')

    def test_existing_submission_marker_prevents_blind_repeat_mutation(self):
        import fcntl,os,sys
        live.STATE.mkdir(parents=True,exist_ok=True)
        fake_pcc=types.SimpleNamespace(preflight=lambda root: ({},[],[]))
        fake_e1=types.SimpleNamespace(load=lambda root: ({},[]),Waiting=RuntimeError,Review=ValueError)
        for script,job,module_name,module in ((live.LAUNCH,'pcc','pcc_confirm_v2_20261026',fake_pcc),
                                               (live.E1_LAUNCH,'e1_baseline','recovery_e1_paired_20261026',fake_e1)):
            with tempfile.TemporaryDirectory(prefix='test_repeat_',dir=live.STATE) as tmp:
                root=Path(tmp);directory=root/'validation/recovery_live_20261026/remote_jobs'/job
                directory.mkdir(parents=True);marker=directory/'launch.json';marker.write_text('{"status":"SUBMITTING"}')
                process=mock.Mock();process.Popen.side_effect=AssertionError('duplicate launch forbidden')
                namespace=dict(ROOT=root,reply={},sys=sys,json=json,fcntl=fcntl,os=os,
                               subprocess=process,payload={})
                with mock.patch.dict(sys.modules,{module_name:module}),mock.patch.object(sys,'path',list(sys.path)):
                    exec(script,namespace)
                self.assertEqual(namespace['reply']['status'],'ALREADY_SUBMITTED')
                process.Popen.assert_not_called()
                self.assertEqual(marker.read_text(),'{"status":"SUBMITTING"}')


if __name__=='__main__':unittest.main(verbosity=2)
