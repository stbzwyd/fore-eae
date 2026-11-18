import unittest
from unittest.mock import patch

from rgb_order import DIRECTIONAL
from run_cell import run
from suite import MODELS, TASKS, mandatory_cells


class GoalstepPriority(unittest.TestCase):
    def test_priority_and_reorder_scope(self):
        panel = mandatory_cells()
        self.assertEqual(panel[:10], [('goalstep', model, task)
                         for task in TASKS for model in MODELS[1:]])
        self.assertEqual(panel[10:], [('reorder', model, 'stack_blocks_three') for model in MODELS[1:]]
                         + [(DIRECTIONAL, model, 'blocks_ranking_rgb') for model in MODELS[1:]])

    def test_retired_cells_never_acquire_a_new_job(self):
        with patch('run_cell.read') as read:
            for model, task in [('B0', 'stack_blocks_three'), ('expanded_plain', 'blocks_ranking_rgb')]:
                with self.subTest(model=model, task=task), self.assertRaises(ValueError):
                    run('reorder', model, task, 0)
            read.assert_not_called()
