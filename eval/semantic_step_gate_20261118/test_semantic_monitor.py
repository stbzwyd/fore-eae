"""Regression checks for semantic gates that differ from the old pose comparator."""
import unittest
from unittest.mock import patch

from semantic_monitor import Monitor, frame_predicate


def sample(x=0, y=0, z=.76, closed=True, opened=False, fingers=2):
    return dict(state={"left_ee": [0, 0, .85], "left_open": opened, "left_closed": closed},
                objects={"block1": [x, y, z], "block2": [0., 0., .76]},
                fingers={"left": {"block1": fingers}})


def evaluate(frame, state, age=1, still=0):
    start = sample()
    return frame_predicate(dict(arm="left", obj="block1", **frame), state, start,
                           start["objects"], age, {"block1": still})[0]


class StepGates(unittest.TestCase):
    def test_grasp_and_lift_require_the_holding_hand(self):
        self.assertFalse(evaluate({"verb": "grasp"}, sample(fingers=1)))
        self.assertFalse(evaluate({"verb": "grasp"}, sample(closed=False)))
        self.assertTrue(evaluate({"verb": "grasp"}, sample()))
        self.assertFalse(evaluate({"verb": "lift"}, sample(z=.799)))
        self.assertTrue(evaluate({"verb": "lift"}, sample(z=.801)))
        self.assertFalse(evaluate({"verb": "lift"}, sample(z=.81, fingers=1)))

    def test_open_cannot_be_inferred_from_not_closed(self):
        s = sample(closed=False, opened=False)
        frame = {"verb":"place", "relation":"next_to"}
        self.assertFalse(evaluate(frame, s, still=5))
        del s["state"]["left_open"]
        self.assertIsNone(evaluate(frame, s, still=5))

    def test_stacked_placement_uses_object_relative_euclidean_xy(self):
        frame = {"verb":"place", "relation":"on", "target":"block2"}
        self.assertTrue(evaluate(frame, sample(x=.021, z=.811, opened=True)))
        self.assertFalse(evaluate(frame, sample(x=.022, y=.022, z=.811, opened=True)))
        self.assertFalse(evaluate(frame, sample(z=.78, opened=True)))

    def test_table_needs_five_actions_but_no_region(self):
        frame = {"verb":"place", "relation":None}
        s = sample(x=.3, y=-.25, z=.769, opened=True)
        self.assertFalse(evaluate(frame, s, still=4))
        self.assertTrue(evaluate(frame, s, still=5))
        self.assertFalse(evaluate(frame, sample(z=.779, opened=True), still=9))

    def test_retract_timeout_and_bell_contact(self):
        self.assertFalse(evaluate({"verb":"retract"}, sample(), age=29))
        self.assertTrue(evaluate({"verb":"retract"}, sample(), age=30))
        s=sample(opened=True)
        s["state"]["left_ee"][2] += .045
        self.assertTrue(evaluate({"verb":"raise"}, s, age=1))
        frame = dict(verb="press", arm="left", obj="bell")
        self.assertFalse(frame_predicate(frame, {"bell_top":{"right":True, "left":False}}, {}, {}, 2, {})[0])

    def test_two_hands_must_pass_together(self):
        s = sample()
        s["state"]["right_closed"] = True
        s["fingers"]["right"] = {"block2":0}
        frames = [dict(verb="grasp",arm="left",obj="block1"),dict(verb="grasp",arm="right",obj="block2")]
        with patch("semantic_monitor._observe", return_value=s):
            monitor=Monitor(None,s["objects"],[],[dict(caption="grasp both",frames=frames)])
            monitor.advance(None,1)
            self.assertEqual(monitor.k,0)
            s["fingers"]["right"]["block2"]=2
            s["fingers"]["left"]["block1"]=1
            monitor.advance(None,2)
            self.assertEqual(monitor.k,0)
            s["fingers"]["left"]["block1"]=2
            monitor.advance(None,3)
            self.assertEqual(monitor.k,1)


if __name__ == "__main__":
    unittest.main()
