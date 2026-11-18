"""Check the actual frozen prompts, raw expert targets, and the production scorer."""
import unittest

from rgb_order import COLOURS, DIRECTIONAL, ORDER, RGB, directional_steps
from suite import CONDITIONS, REORDER, directory, read, scenes
from semantics import block_goal


class DirectionalOrder(unittest.TestCase):
    def test_all_frozen_rgb_scenes_and_their_mirrors(self):
        panel = scenes(DIRECTIONAL, RGB)
        self.assertEqual(len(panel), 50)
        self.assertNotIn(DIRECTIONAL, CONDITIONS)
        self.assertNotEqual(directory(DIRECTIONAL, 'B0', RGB), directory('reorder', 'B0', RGB))
        for scene in panel:
            with self.subTest(episode=scene['episode']):
                folder = REORDER/'experts'/RGB/f"episode{scene['episode']:03d}"
                source = read(folder/'STEPS.json')
                old = source['steps']
                signed = directional_steps(old)
                placements = []
                for i, (before, after) in enumerate(zip(old, signed, strict=True)):
                    self.assertEqual(before['frames'], after['frames'])
                    frame = after['frames'][0]
                    if frame['verb'] != 'place':
                        self.assertEqual(before, after)
                        continue
                    self.assertEqual(frame['obj'], ORDER[len(placements)])
                    arm = frame['arm']
                    self.assertTrue(after['caption'].endswith(f'with the {arm} arm'))
                    if placements:
                        self.assertEqual(frame.get('relation'), 'next_to')
                        anchor = COLOURS[ORDER[len(placements)-1]]
                        self.assertIn(f'to the right of the {anchor} block in the same row', after['caption'])
                    else:
                        self.assertIn('left end of a horizontal row', after['caption'])
                    primitive, = source['log'][i]['primitives']
                    self.assertEqual(primitive['actor'], frame['obj'])
                    placements.append(primitive['target_xyz'][0])
                self.assertEqual(len(placements), 3)
                self.assertTrue(placements[0] < placements[1] < placements[2])
                end = source['log'][-1]['actors_after']
                # Mirroring the achieved final row preserves all unsigned pair distances.
                mirror = {k: [-end[k][0], end[k][1], end[k][2]] for k in ORDER}
                self.assertTrue(block_goal(end, ORDER, False, True))
                self.assertFalse(block_goal(mirror, ORDER, False, True))
                self.assertTrue(block_goal(mirror, ORDER[::-1], False, True))


if __name__ == '__main__':
    unittest.main()
