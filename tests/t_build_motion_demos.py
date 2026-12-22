"""CPU fixture tests for motion evidence filtering and unchanged loader compatibility."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import SupportsIndex
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'));sys.path.insert(0,str(ROOT/'tests'))
import build_motion_demos as packer
import t_motion_pair_contract as fixtures


class Tests(unittest.TestCase):
    setUp=fixtures.MotionTests.setUp
    tearDown=fixtures.MotionTests.tearDown
    save_source=fixtures.MotionTests.save_source
    write_suffix=fixtures.MotionTests.write_suffix
    def prepare_pack(self):
        for name,b in self.receipt['branches'].items():
            p=Path(b['artifact']['path'])
            with np.load(p) as z:v={k:z[k] for k in z.files}
            for k in packer.CAMERAS:v[k]=np.zeros((len(v['qpos']),240,320,3),np.uint8)
            np.savez(p,**v);b['artifact']['sha256']=packer.contract.digest(p)
        plan_path=self.root/'plan.json';plan_path.write_text(json.dumps(self.plan));self.plan_sha=packer.contract.digest(plan_path)
        self.receipt['plan_sha256']=self.plan_sha;self.receipt_path.write_text(json.dumps(self.receipt))
        value=packer.contract.validate_plan_results(self.plan,self.plan_sha,self.receipt_path)
        path=self.root/'validation.json';path.write_text(json.dumps(value))
        return plan_path,path
    def test_pack_and_unchanged_cf_loader_action_alignment(self):
        plan,val=self.prepare_pack();out=self.root/'packed';summary=packer.pack(plan,val,out)
        self.assertEqual(summary['motion_pairs'],1);self.assertEqual(summary['motion_segments'],2)
        self.assertEqual(summary['frames'],6);self.assertFalse(summary['old_loader_modified'])
        # Execute the exact existing dataset class without importing GPU/training dependencies.
        source=ROOT/'code/pi05/src/openpi/training/data_loader.py'
        tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CfDemoDataset')
        ns=dict(np=np,os=os,Dataset=object,SupportsIndex=SupportsIndex)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
        dataset=ns['CfDemoDataset'](str(out),50,10,(6,13))
        state=np.load(out/'state.npy');item=dataset[0]
        self.assertTrue(np.array_equal(item['action'],state[np.minimum(np.arange(1,51),2)]))
        self.assertEqual(item['cf_check']['negative'],self.candidate['alternative']['caption'])
        self.assertEqual(item['observation.images.cam_high'].shape,(3,240,320))
    def test_packer_rejects_stale_receipt_and_failed_rows(self):
        plan,val=self.prepare_pack();self.receipt_path.write_text('{}')
        with self.assertRaisesRegex(packer.contract.Contract,'receipt changed'):packer.pack(plan,val,self.root/'no')
        value=packer.contract.load(val);value['results'][0].update(positive=False,status='failure');val.write_text(json.dumps(value))
        with self.assertRaisesRegex(packer.contract.Contract,'No independently verified'):packer.pack(plan,val,self.root/'no2')
        self.assertFalse((self.root/'no2').exists())
    def test_new_combined_copy_preserves_original_cf_prefix(self):
        plan,val=self.prepare_pack();base=self.root/'base';base.mkdir()
        states=np.full((2,14),.125,np.float32);images=np.full((2,3,240,320,3),7,np.uint8)
        np.save(base/'state.npy',states);np.save(base/'images.npy',images)
        (base/'segments.json').write_text(json.dumps([dict(lo=0,hi=2,caption='original',negatives=[],group='base',episode=0)]))
        out=self.root/'combined';summary=packer.pack(plan,val,out,base)
        self.assertEqual(summary['base_frames'],2);self.assertEqual(summary['frames'],8)
        self.assertTrue(np.array_equal(np.load(out/'state.npy')[:2],states))
        self.assertTrue(np.array_equal(np.load(out/'images.npy',mmap_mode='r')[:2],images))
        self.assertTrue(np.array_equal(np.load(base/'state.npy'),states))


if __name__=='__main__':unittest.main(verbosity=2)
