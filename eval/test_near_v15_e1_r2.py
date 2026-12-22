"""Small CPU contracts for fixed-phase routing, resource filtering and report."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import near_v15_e1_pool_r2 as module
import near_v15_eval_launch_r1 as launcher


class Contracts(unittest.TestCase):
    def setUp(self):
        self.original = module.build_manifest()
        self.temp = tempfile.TemporaryDirectory(dir=module.MODEL/'validation')
        self.root = Path(self.temp.name)
        self.model = self.root/'training/fore_official_v15_20261027'
        self.train = self.model/'full_queue_r2'
        self.work = self.root/'validation/e1'
        self.work.mkdir(parents=True)
        self.stack = []
        for key, value in [('ROOT',self.root),('MODEL',self.model),('TRAIN',self.train),
                           ('HERE',self.work),('MANIFEST',self.original)]:
            item = patch.object(module,key,value)
            item.start()
            self.stack.append(item)

    def tearDown(self):
        for item in reversed(self.stack):
            item.stop()
        self.temp.cleanup()

    def write(self, path, value):
        module.base.pool.atomic(path,value)

    def training(self, phase='FM', retry=0):
        recipe = next(x for x in self.original['phases'] if x['phase']==phase)
        exp = recipe['training_job'] + ('_retry'+str(retry) if retry else '')
        folder = self.train/'jobs'/recipe['training_job']/f'attempt{retry}'
        checkpoint = self.root/'checkpoints/pi05_aloha_full_base'/exp/'5000'
        argv = [sys.executable,str(self.model/'full_entry_r2.py'),'--mode','train',
                '--phase',phase,'--exp-name',exp,'--batch-size','16','--fsdp-devices','4']
        self.write(folder/'command.json',dict(argv=argv))
        self.write(folder/'STARTED.json',dict(argv=argv))
        self.write(folder/'EXIT.json',dict(returncode=0,command_sha256=module.base.pool.sha(folder/'command.json')))
        proof = dict(saved_step=5000,checkpoint=str(checkpoint),exit_code=0)
        self.write(folder/'COMPLETION.json',proof)
        self.write(self.train/'state.json',dict(jobs={recipe['training_job']:dict(
            status='COMPLETE',exp_name=exp,folder=str(folder),proof=proof)}))
        self.write(checkpoint/'params/test.json',dict(actual='parameters'))
        self.write(checkpoint/'assets/norm.json',dict(actual='native normalization'))
        return recipe,checkpoint,folder

    def test_completed_retry_phase_and_receipt_identity(self):
        recipe,checkpoint,folder = self.training(retry=1)
        self.assertEqual(module.training_checkpoint(recipe),(checkpoint,folder/'COMPLETION.json'))
        receipt = module.checkpoint_receipt(recipe,checkpoint,folder/'COMPLETION.json')
        self.assertTrue(json.loads(receipt.read_text())['verified'])
        self.assertEqual(module.checkpoint_receipt(recipe,checkpoint,folder/'COMPLETION.json'),receipt)
        (checkpoint/'params/test.json').write_text('changed parameter bytes')
        with self.assertRaises(module.base.pool.old.Review):
            module.checkpoint_receipt(recipe,checkpoint,folder/'COMPLETION.json')

    def test_wrong_phase_rejected(self):
        recipe,checkpoint,folder = self.training()
        command = json.loads((folder/'command.json').read_text())
        command['argv'][command['argv'].index('--phase')+1] = 'AUX'
        self.write(folder/'command.json',command)
        with self.assertRaises(module.base.pool.old.Review):
            module.training_checkpoint(recipe)

    def test_service_injection_and_native_contract(self):
        captured = []
        original = launcher.HERE/'eae_serve.py'
        with patch.object(launcher.subprocess,'Popen',side_effect=lambda argv,*a,**k:captured.append(argv)):
            launcher.ServiceProxy('AUX').Popen([sys.executable,str(original),'--checkpoint','/x'])
        self.assertIn(str(launcher.MODEL/'server_near_v15_r2.py'),captured[0])
        self.assertEqual(captured[0][-6:],['--mode','serve','--phase','AUX','--num-steps','10'])
        forward = ['--name','e1_nearv15_20261027_fm_s42_dev8','--checkpoint','/x',
            '--variant','base','--arm','fixed','--execute','25','--replicate','0',
            '--tasks','@dev_8.txt','--episodes','0-19','--gpus','4','--sims-per-gpu','2','--port-base','64100']
        launcher.validate_forward(forward)
        bad = list(forward)
        bad[bad.index('--gpus')+1] = '6'
        with self.assertRaises(ValueError):
            launcher.validate_forward(bad)

    def test_allowed_idle_gpus_only(self):
        rows = [dict(index=x,idle=True) for x in range(8)]
        obj = module.FinitePool.__new__(module.FinitePool)
        with patch.object(module.base,'physical_gpus',return_value=rows),patch.object(
                module.base,'lock_available',side_effect=lambda x:x!=4):
            nodes = obj.nodes()
        self.assertEqual([x['index'] for x in nodes['h20_3']['gpus']],[4,5,7])
        self.assertEqual([x['index'] for x in nodes['h20_3']['gpus'] if x['idle']],[5,7])
        job = dict(gpus=3,min_gpus=1)
        self.assertEqual(module.base.pool.allocation(job,nodes,set())['gpus'],[5,7])

    def test_h203_ready_priority_but_not_h204_waiting(self):
        folder = self.work/'old'
        checkpoint = self.work/'ready_cp'
        checkpoint.mkdir()
        recipe = dict(name='explore_e1_existing',gpus=1,priority=0,checkpoint=str(checkpoint))
        manifest = dict(self.original,higher_priority_pools=[str(folder)])
        with patch.object(module,'MANIFEST',manifest):
            self.write(folder/'manifest.json',dict(expected_host='h204-other-host',jobs=[recipe]))
            self.assertIsNone(module.higher_priority_pending())
            self.write(folder/'manifest.json',dict(expected_host=module.HOST,jobs=[recipe]))
            self.assertIsNone(module.higher_priority_pending())  # Partial directory does not block.
            self.write(checkpoint/'params/_METADATA',{'native':'tree'})
            self.write(checkpoint/'params/manifest.ocdbt',{'native':'manifest'})
            self.write(checkpoint/'assets/norm_stats.json',{'native':'norms'})
            self.assertEqual(module.higher_priority_pending(),recipe['name'])
            self.write(folder/'heartbeat.json',dict(errors={recipe['name']:'WAIT_CHECKPOINT'}))
            self.assertIsNone(module.higher_priority_pending())
            self.write(folder/'heartbeat.json',dict(errors={}))
            self.write(folder/'state'/f'{recipe["name"]}.json',dict(status='complete'))
            self.assertIsNone(module.higher_priority_pending())

    def test_empty_ready_real_tick_uses_fixed_snapshot(self):
        from types import SimpleNamespace
        options = SimpleNamespace(dry_run=False,nodes=self.work/'none.json',rep1_arm=[],
            single_probe_checkpoint=None,allowed_gpus='4,5,7',manifest_data={})
        with patch.object(module.base.pool,'BASE',self.work),patch.object(
                module.FinitePool,'nodes',return_value={'h20_3':dict(eligible=True,gpus=[],transport={'kind':'local'},host=module.HOST)}):
            service = module.FinitePool(options)
            try:
                result = service.tick()
                self.assertEqual(result['dispatch'],[])
                self.assertEqual(result['pending_count'],0)
                self.assertTrue(all('WAIT_COMPLETE_5000' == service.errors[x['eval_name']] for x in self.original['phases']))
                self.assertEqual(Path(module.base.pool.__file__).name,'h20_pool_v2.py')
                self.assertTrue((self.work/'heartbeat.json').is_file())
            finally:
                service.lock.close()

    def test_report_uses_all_fixed_scene_keys(self):
        states,jobs = {},{}
        for recipe,success_count in zip(self.original['phases'],[80,88,96]):
            states[recipe['eval_name']] = dict(status='complete')
            jobs[recipe['eval_name']] = dict(checkpoint='/phase/'+recipe['phase'])
            for i,scene in enumerate(self.original['scenes']):
                path = self.root/'eval/results'/recipe['eval_name']/scene['task']/f'episode{scene["episode"]:03d}'/'result.json'
                self.write(path,dict(seed=scene['seed'],language=scene['language'],success=i<success_count))
        service = type('Service',(),{'jobs':jobs,'state':lambda _,name:states.get(name,{})})()
        with patch.object(module,'result_check',return_value={}):
            report = module.final_report(service)
        self.assertEqual(report['status'],'COMPLETE')
        self.assertEqual([x['successes'] for x in report['table']],[80,88,96])
        self.assertEqual([x['delta'] for x in report['contrasts']],[.05,.1,.05])
        self.assertEqual(len(report['input_sha256']),480)
        self.assertFalse(report['automatic_extra_seeds'])


if __name__=='__main__':
    unittest.main()
