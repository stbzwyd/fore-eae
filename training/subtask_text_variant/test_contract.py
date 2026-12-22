"""Contract checks only: no model, GPU, checkpoint, or optimizer is imported."""

from dataclasses import replace
import unittest

import numpy as np

from contract import SubtaskRecord, attention_mask, next_token_ce, pack_text, shifted_targets, validate_records


def record() -> SubtaskRecord:
    return SubtaskRecord(
        episode_id="private_demo/200001", split_group_id="scene200001", scene_seed=200001,
        split="train", high_level_task="sort the objects into the tray", subtask="grasp the red block with the left arm",
        frame=12, step_start=0, step_end_exclusive=25, observation_frame=12,
        image_refs=("fixture/current_front.png",), state_ref="fixture/current_state.npy", action_ref="fixture/actions.npy",
        observation_equivalence_id="fixture_observation_hash", subtask_semantic_key="grasp|red_block|left",
    )


class DataContractTests(unittest.TestCase):
    def test_planner_allowlist_excludes_answer_and_action(self):
        r = record()
        self.assertEqual(set(r.planner_inputs()), {"task", "image_refs", "state_ref", "user_constraints"})
        self.assertEqual(r.low_level_inputs()["step_command"], r.subtask)

    def test_reject_already_input_step_caption(self):
        for changed in [replace(record(), high_level_task=record().subtask),
                        replace(record(), task_prompt_scope="step")]:
            with self.assertRaises(ValueError):
                changed.validate()

    def test_reject_counterfactual_caption_without_executed_positive(self):
        with self.assertRaises(ValueError):
            replace(record(), subtask_source="counterfactual_candidate").validate()

    def test_reject_future_observation_and_inactive_step(self):
        for changed in [replace(record(), observation_frame=13), replace(record(), frame=25, observation_frame=25)]:
            with self.assertRaises(ValueError):
                changed.validate()

    def test_group_split_and_duplicate_rejected(self):
        for rows in [[record(), record()], [record(), replace(record(), episode_id="sibling", split="test")],
                     [record(), replace(record(), frame=13, observation_frame=13, split_group_id="other", split="test")]]:
            with self.assertRaises(ValueError):
                validate_records(rows)
        self.assertEqual(validate_records([record()])["records"], 1)

    def test_counterfactual_requires_recorded_partial_constraints(self):
        with self.assertRaises(ValueError):
            replace(record(), branch_kind="cf_expert").validate()
        constrained = replace(record(), branch_kind="cf_expert", user_constraints=("use the left arm",),
                              user_constraint_source="recorded_user_request")
        constrained.validate()
        for changed in [replace(constrained, user_constraint_source="synthetic_from_target"),
                        replace(constrained, user_constraints=(record().subtask,))]:
            with self.assertRaises(ValueError):
                changed.validate()

    def test_same_observation_unconstrained_conflicting_targets_rejected(self):
        sibling = replace(record(), episode_id="sibling", subtask="grasp the red block with the right arm",
                          subtask_semantic_key="grasp|red_block|right")
        with self.assertRaises(ValueError):
            validate_records([record(), sibling])
        constrained = replace(sibling, branch_kind="cf_expert", user_constraints=("use the right arm",),
                              user_constraint_source="recorded_user_request")
        self.assertEqual(validate_records([record(), constrained])["records"], 2)

    def test_semantically_same_paraphrases_are_not_conflicting(self):
        paraphrase = replace(record(), episode_id="paraphrase", subtask="use the left hand to pick up the red block")
        self.assertEqual(validate_records([record(), paraphrase])["records"], 2)


class TokenContractTests(unittest.TestCase):
    def setUp(self):
        self.p = pack_text([1, 7, 8], [4, 5], eos_id=2, pad_id=0, max_length=9)

    def test_first_answer_is_predicted_before_seen(self):
        targets, mask = shifted_targets(self.p)
        self.assertEqual(np.flatnonzero(mask).tolist(), [2, 3, 4])
        self.assertEqual(targets[mask].tolist(), [4, 5, 2])
        attn = attention_mask(self.p)
        self.assertFalse(attn[2, 3])
        self.assertTrue(attn[3, 3])  # teacher-forced token may see itself; predicts the next token

    def test_prefix_never_sees_answer_or_future(self):
        attn = attention_mask(self.p, image_tokens=2)
        self.assertTrue(attn[:5, :5].all())
        self.assertFalse(attn[:5, 5:].any())
        self.assertFalse(attn[5, 6])
        self.assertTrue(attn[6, 5])

    def test_pad_neither_query_nor_key(self):
        attn = attention_mask(self.p)
        self.assertFalse(attn[6:, :].any())
        self.assertFalse(attn[:, 6:].any())

    def test_loss_ignores_prefix_and_padding(self):
        logits = np.zeros((8, 10))
        _, mask = shifted_targets(self.p)
        logits[~mask] = np.arange(10) * 1e3
        self.assertAlmostEqual(next_token_ce(logits, self.p), np.log(10))

    def test_correct_next_tokens_beat_copy_own_input(self):
        correct, copy = np.zeros((8, 10)), np.zeros((8, 10))
        targets, mask = shifted_targets(self.p)
        for i in np.flatnonzero(mask):
            correct[i, targets[i]] = 10
            copy[i, self.p.token_ids[i]] = 10
        self.assertLess(next_token_ce(correct, self.p), 0.001)
        self.assertGreater(next_token_ce(copy, self.p), 9)

    def test_overflow_and_missing_target_not_silently_padded(self):
        for answer, length in [([4, 5], 5), ([], 9)]:
            with self.assertRaises(ValueError):
                pack_text([1, 7, 8], answer, eos_id=2, pad_id=0, max_length=length)

    def test_nonfinite_and_bad_alignment_rejected(self):
        for logits in [np.zeros((9, 10)), np.full((8, 10), np.nan)]:
            with self.assertRaises(ValueError):
                next_token_ce(logits, self.p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
