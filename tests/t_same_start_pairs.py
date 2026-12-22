"""Meaningful CPU contracts for the NEW paired positive sidecar."""
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import build_same_start_pairs as c


def make_fixture(root,*,episode=0,seed=200003,motion=False,rgb_mismatch=False,captions_equal=False):
    data=root/('motion' if motion else 'base');data.mkdir();segments=[];n=0;states=[];images=[]
    q=np.linspace(-.3,.4,14,dtype=np.float32);q[[6,13]]=1
    for i,length in enumerate((4,6)):
        rows=np.repeat(q[None,:],length,axis=0)
        rows[:,0]+=np.arange(length,dtype=np.float32)*(.1 if i==0 else -.2)
        rows[1:,6]=.25 if i==0 else .75
        img=np.zeros((length,3,240,320,3),np.uint8);img[0]=100+(i if rgb_mismatch else 0)
        caption='grasp A' if i==0 or captions_equal else 'push B'
        segments.append(dict(group='g',lo=n,hi=n+length,caption=caption,kind='true' if i==0 else 'motion' if motion else 'arm',variant=('motion_true' if i==0 else 'motion_alternative') if motion else ('true' if i==0 else 'arm0'),source='',task='task',episode=episode,step=0))
        n+=length;states.extend(rows);images.extend(img)
    np.save(data/'state.npy',np.asarray(states));np.save(data/'images.npy',np.asarray(images))
    if motion:
        receipt=root/'pair_result.json'
        d=dict(pair_valid=True,simulation_verified=True,independent_reset_replay=True,start_comparison={'passed':True},task='task',episode=episode,seed=seed,
            true={'caption':segments[0]['caption']},alternative={'caption':segments[1]['caption']},branches={k:dict(can_follow=True,plan_success=True,semantic_success=True) for k in ('true','alternative')})
        receipt.write_text(json.dumps(d))
        for s in segments:s.update(source=str(receipt),seed=seed)
    else:
        for s in segments:s['source']='fake_run'
        result=root/'eval/fake_run/task'/f'episode{episode:03d}'/'result.json';result.parent.mkdir(parents=True)
        rows=[dict(step=0,variant=s['variant'],caption=s['caption'],plan_success=True,result='followed',start={'ee':[0,0,0]},start_objects={'obj':[0,0,1]}) for s in segments]
        result.write_text(json.dumps(dict(task='task',episode=episode,seed=seed,rows=rows)))
    (data/'segments.json').write_text(json.dumps(segments));(data/'summary.json').write_text('{}')
    desc=root/('motion_desc.json' if motion else 'base_desc.json')
    desc.write_text(json.dumps(dict(files={name:dict(bytes=(data/name).stat().st_size,sha256=c.sha(data/name)) for name in c.FILES})))
    return data,desc


def fixture_norm(root):
    norm={k:dict(mean=[0.]*14,std=[1.]*14,q01=[-.5]*14,q99=[.5]*14) for k in ('state','actions')}
    p=root/'norm_stats.json';p.write_text(json.dumps({'norm_stats':norm}));return p


class Tests(unittest.TestCase):
    def build(self,root,**fixture):
        base,descriptor=make_fixture(root,**fixture)
        return c.build(out=root/'pack',base=base,motion=None,norm_stats=fixture_norm(root),base_descriptor=descriptor,eval_root=root/'eval',horizon=5,outcome=lambda row:row['result'])
    def test_raw_targets_shared_observation_and_short_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest=self.build(root);ds=c.SameStartPairsDataset(root/'pack');a,b,valid=ds.get_raw_pair(0)
            self.assertEqual(manifest['pairs'],1);self.assertEqual(manifest['groups'],1)
            self.assertIs(a['observation.state'],b['observation.state'])
            for camera in c.CAMERAS:self.assertIs(a['observation.images.'+camera],b['observation.images.'+camera])
            self.assertNotEqual(a['prompt'],b['prompt']);self.assertNotIn('cf_check',a)
            original=np.load(root/'base/state.npy')
            np.testing.assert_array_equal(a['action'][:3],original[1:4])
            np.testing.assert_array_equal(b['action'],original[5:10])
            np.testing.assert_array_equal(valid,[1,1,1,0,0])
            np.testing.assert_array_equal(ds.get_meta(0)['action_valid'],[[1,1,1,0,0],[1,1,1,1,1]])
            self.assertEqual(ds.get_meta(0)['group']['actual_seed'],200003)
    def test_rgb_start_mismatch_fails_even_with_matching_source_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(c.ContractError):self.build(Path(tmp),rgb_mismatch=True)
    def test_equal_captions_cannot_be_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(c.ContractError):self.build(Path(tmp),captions_equal=True)
    def test_actual_scene_split_leak_rejected(self):
        groups=[dict(records=[dict(task='task',seed=200003)],split='train'),dict(records=[dict(task='task',seed=200003)],split='test')]
        with self.assertRaises(c.ContractError):c.select_groups(groups,'train')
    def test_split_is_episode_not_naive_seed_offset(self):
        self.assertEqual(c.split_for(19),'train');self.assertEqual(c.split_for(20),'validation');self.assertEqual(c.split_for(25),'test')
        selected,assignments=c.select_groups([dict(records=[dict(task='task',seed=200030)],split='train')],'train')
        self.assertEqual(len(selected),1);self.assertEqual(assignments[('task',200030)],'train')
    def test_pack_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root)
            with (root/'pack/actions_absolute14.npy').open('r+b') as f:f.seek(-4,2);f.write(b'xxxx')
            with self.assertRaises(c.ContractError):c.SameStartPairsDataset(root/'pack')
    def test_no_existing_output_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root)
            with self.assertRaises(c.ContractError):c.build(out=root/'pack')
    def test_normalization_matches_original_real_transforms(self):
        sys.path.insert(0,str(ROOT/'code/pi05/packages/openpi-client/src'));sys.path.insert(0,str(ROOT/'code/pi05/src'))
        from openpi import transforms
        from openpi.policies.aloha_policy import AlohaInputs
        from openpi.shared import normalize
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root);ds=c.SameStartPairsDataset(root/'pack');expected=ds.normalized_pair_for_audit(0);a,b,_=ds.get_raw_pair(0)
            stats=normalize.load(root/'pack')
            for i,raw in enumerate((a,b)):
                item={'images':{k:raw['observation.images.'+k] for k in c.CAMERAS},'state':raw['observation.state'].copy(),'actions':raw['action'].copy(),'prompt':raw['prompt']}
                item=AlohaInputs(adapt_to_pi=False)(item);item=transforms.DeltaActions(transforms.make_bool_mask(6,-1,6,-1))(item);item=transforms.Normalize(stats,use_quantiles=True)(item);item=transforms.PadStatesAndActions(32)(item)
                np.testing.assert_array_equal(item['actions'],expected['actions'][i]);np.testing.assert_array_equal(item['state'],expected['state'])
                self.assertTrue(np.all(item['actions'][:,14:]==0))

if __name__=='__main__':unittest.main()
