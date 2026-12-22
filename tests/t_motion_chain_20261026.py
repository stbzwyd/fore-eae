import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'eval'))
import motion_handoff_20261026 as h
import motion_eval_chain_20261026 as e


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.original={n:getattr(h,n) for n in ('ROOT','TRAIN','NFS','PROOFS')};self.old_e={n:getattr(e,n) for n in ('ROOT','OLD','CHAIN')}
        h.ROOT=self.root;h.TRAIN=self.root/'training';h.NFS=self.root/'nfs';h.PROOFS=self.root/'proofs';e.ROOT=self.root;e.OLD=self.root/'old';e.CHAIN=self.root/'chain'
        self.exp=h.ORDER[0];self.native=h.checkpoint(self.exp);self.native.mkdir(parents=True);self.job=h.TRAIN/'jobs'/self.exp;self.job.mkdir(parents=True);h.NFS.mkdir()
        self.plan=json.loads((ROOT/'training/motion_training_20261026/plan.json').read_text());(h.TRAIN/'plan.json').write_bytes((ROOT/'training/motion_training_20261026/plan.json').read_bytes());self.recipe=self.plan['recipes'][0]
    def tearDown(self):
        for n,v in self.original.items():setattr(h,n,v)
        for n,v in self.old_e.items():setattr(e,n,v)
        self.tmp.cleanup()
    def put(self,path,v):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v))
    def complete_native(self):
        rows={}
        for name,data in {'params/weights':b'actual_physical_model_weights_123','assets/norm.json':b'{"mean":0}','opt_state/adam':b'optimizer_stays_native','_CHECKPOINT_METADATA':b'{}'}.items():
            p=self.native/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);rows[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        self.put(h.TRAIN/'state.json',dict(jobs={self.exp:dict(status='COMPLETE')}));self.put(h.TRAIN/'RELEASE.json',dict(frozen=True))
        self.put(self.job/'CHECKPOINT_READY.json',dict(status='PASS',verified=True,checkpoint=str(self.native),files=rows,release_sha256=h.raw_sha(h.TRAIN/'RELEASE.json'),argv=self.recipe['argv']))
        self.put(self.job/'STARTED.json',dict(argv=self.recipe['argv']));self.put(self.job/'EXIT.json',dict(returncode=0))
        return h.native_manifest(self.exp)
    def test_only_four_new_models_and_twelve_exact_evals(self):
        self.assertEqual(len(h.ORDER),4);items=e.jobs();self.assertEqual(len(items),12);self.assertEqual(len({x['name'] for x in items}),12)
        self.assertEqual([x['name'] for x in items[:4]],['e0_motion_v2controls42_dev8','e0_motion_v2pushs42_dev8','e0_motion_v2controls43_dev8','e0_motion_v2pushs43_dev8'])
        with self.assertRaises(h.core.Invalid):h.checkpoint('g4_v2pcc_ns03_s42')
    def test_checkpoint_directory_alone_never_means_training_done(self):
        with self.assertRaises(h.Pending):h.native_manifest(self.exp)
    def test_native_failed_job_is_not_exportable(self):
        self.put(h.TRAIN/'state.json',dict(jobs={self.exp:dict(status='FAILED')}))
        with self.assertRaises(h.TrainingFailed):h.native_manifest(self.exp)
    def test_selected_payload_excludes_optimizer_without_removing_it(self):
        raw,value=self.complete_native();self.assertEqual({r['path'] for r in value['files']},{'params/weights','assets/norm.json'})
        out=self.root/'export/5000';sha=hashlib.sha256(raw).hexdigest();h.prepare_payload(self.native,out,value,sha,lambda **_:None)
        self.assertTrue((self.native/'opt_state/adam').exists());self.assertFalse((out/'opt_state').exists());self.assertEqual((out/'params/weights').read_bytes(),(self.native/'params/weights').read_bytes())
    def test_actual_weight_corruption_fails_full_sha(self):
        raw,value=self.complete_native();p=self.native/'params/weights';p.write_bytes(b'x'*p.stat().st_size)
        with self.assertRaises(h.core.Invalid):h.prepare_payload(self.native,self.root/'bad/5000',value,hashlib.sha256(raw).hexdigest(),lambda **_:None)
    def test_new_direction_native_to_nfs_to_other_host_roundtrip(self):
        raw,value=self.complete_native();sha=hashlib.sha256(raw).hexdigest();out=self.root/'export/5000';h.prepare_payload(self.native,out,value,sha,lambda **_:None)
        done=h.core.package(out,h.NFS,raw,value,sha,self.root/'state',lambda **_:None,floor=0);target=self.root/'other_host/5000'
        files=h.core.import_package(Path(done['archive']),done,target,raw,value,sha,self.root/'state',lambda **_:None,floor=0)
        self.assertEqual(len(files),2);self.assertEqual((target/'params/weights').read_bytes(),(self.native/'params/weights').read_bytes());self.assertFalse((target/'opt_state').exists())
    def test_manifest_rejects_old_model_id(self):
        raw,value=self.complete_native();value['exp']='g4_v2pcc_ns03_s42'
        with self.assertRaises(h.core.Invalid):h.manifest(json.dumps(value).encode(),'g4_v2pcc_ns03_s42')
    def test_missing_parent_disk_check_uses_existing_ancestor(self):
        rows=h.core.check_space(self.root/'missing/a/b',self.root/'missing/c/d',floor=0);self.assertTrue(all(Path(r['path']).exists() for r in rows))
    def old_config(self,phase='queue_complete',claim='FAILED'):
        job=dict(name='old_e0',kind='e0');p=e.OLD/'deploy/h204a.json';p.parent.mkdir(parents=True);p.write_text(json.dumps([job]));state=e.OLD/'h204a';self.put(state/'heartbeat.json',dict(pid=99999999,phase=phase,active=None));self.put(e.OLD/'job_claims/old_e0.json',dict(status=claim,job=job,error='preserved failure'))
        return dict(old_slots=[dict(name='h204a',state_dir=str(state),jobs=str(p),keeper_names=[],gpus='0,1,2,3')])
    def test_terminal_failure_remains_scientifically_missing(self):
        config=self.old_config();values,failed=e.old_terminal(config);self.assertEqual(len(failed),1)
        result=e.retire_idle(config,self.root/'new',lambda *a,**k:None);self.assertFalse(result['scientific_result_complete']);self.assertEqual(result['old_failed_jobs'][0]['name'],'old_e0')
    def test_running_old_queue_is_never_signalled(self):
        config=self.old_config(phase='running')
        with mock.patch.object(e.keeper,'signal_exact') as kill:
            with self.assertRaises(h.Pending):e.retire_idle(config,self.root/'new',lambda *a,**k:None)
            kill.assert_not_called()
    def test_reused_pid_is_never_signalled(self):
        old=dict(pid=111,start_ticks=10,uid=os.getuid(),state='S',argv=['owned']);current=dict(old,start_ticks=11)
        with mock.patch.object(e.keeper,'identity',return_value=current),mock.patch.object(e.keeper.os,'pidfd_open') as opening:
            self.assertFalse(e.keeper.signal_exact(old,15));opening.assert_not_called()
    def test_retired_heartbeat_pid_reuse_does_not_block_or_signal_new_process(self):
        config=self.old_config();slot=config['old_slots'][0];slot['keeper_names']=['recovery_h204a_v2']
        old=dict(pid=99999999,start_ticks=10,uid=os.getuid(),state='S',argv=['python3',str(e.ROOT/'eval/recovery_20261026.py'),'--state-dir',slot['state_dir'],'--jobs',slot['jobs'],'--gpus',slot['gpus']])
        self.put(e.ROOT/'validation/keepers/recovery_h204a_v2/state.json',dict(child=old))
        current=dict(old,start_ticks=11,argv=['unrelated_reused_pid'])
        with mock.patch.object(e.keeper,'identity',return_value=current),mock.patch.object(e.keeper,'signal_exact') as send:
            result=e.retire_idle(config,self.root/'new',lambda *a,**k:None)
            self.assertEqual(result['status'],'RETIRED_OWN_IDLE_PROCESSES');send.assert_not_called()
    def test_checkpoint_admission_requires_new_verified_proof(self):
        for name in ('params','assets'):(self.native/name).mkdir()
        worker=e.MotionRecovery.__new__(e.MotionRecovery)
        with mock.patch.object(e,'backend_matches',return_value=True):
            worker.config={};self.assertFalse(worker.checkpoint_ready(dict(exp=self.exp,checkpoint=str(self.native))))


if __name__=='__main__':unittest.main(verbosity=2)
