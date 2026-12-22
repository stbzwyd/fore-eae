"""CPU tests with actual tiny dual-expert Gemma and its full tied vocabulary.

No actual checkpoint, SigLIP encoder, native tokenizer, trainer or AR runtime.
Integer token fixtures test computation; they are not semantic training data.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))

from pathlib import Path
import sys
import unittest
from unittest import mock

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import eae_config
eae_config.prepare_imports()
from openpi.models import gemma
import text_ce_jax as core

METRICS = {}


class TinyPolicy(nnx.Module):
    def __init__(self):
        rngs = nnx.Rngs(719)
        configs = [
            gemma.Config(width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=4),
            gemma.Config(width=8, depth=2, mlp_dim=16, num_heads=2, num_kv_heads=1, head_dim=4),
        ]
        llm = nnx_bridge.ToNNX(gemma.Module(configs=configs, embed_dtype="float32", adarms=True))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        self.PaliGemma = nnx.Dict(llm=llm)
        self.action_in_proj = nnx.Linear(14, 8, rngs=rngs)
        self.action_out_proj = nnx.Linear(8, 14, rngs=rngs)
        self.check_head = nnx.Linear(8, 3, rngs=rngs)


def make_batch(two=False, ids=None):
    if ids is None:
        ids = [[1, 7, 8, 4, 5, 2, 0, 0]]
        if two:
            ids += [[1, 8, 6, 9, 2, 0, 0, 0]]
    ids = np.array(ids, dtype=np.int32)
    valid = ids != 0
    question = np.broadcast_to(np.arange(8) < 3, ids.shape).copy()
    return core.make_text_ce_batch(ids, valid, question, valid & ~question,
                                   eos_id=2, pad_id=0, vocab_size=gemma.PALIGEMMA_VOCAB_SIZE)


def images(batch_size=1):
    return jnp.sin(jnp.arange(batch_size * 3 * 16, dtype=jnp.float32).reshape(batch_size, 3, 16) * .17)


def image_mask(batch_size=1):
    return jnp.broadcast_to(jnp.array([[True, False, True]]), (batch_size, 3))


def flatten(tree):
    return flax.traverse_util.flatten_dict(tree.to_pure_dict(), sep="/")


class TextCEGemmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "cpu":
            raise RuntimeError("CPU-only acceptance must never use a GPU backend")
        cls.policy = TinyPolicy()

    def test_actual_gemma_future_answer_cannot_change_prior_logits(self):
        batch = make_batch()
        old = core.target_logits(self.policy.PaliGemma.llm, batch, images(), image_mask())
        changed = make_batch(ids=[[1, 7, 8, 4, 17, 2, 0, 0]])
        new = core.target_logits(self.policy.PaliGemma.llm, changed, images(), image_mask())
        prior_difference = float(jnp.max(jnp.abs(old[:2] - new[:2])))
        later_difference = float(jnp.max(jnp.abs(old[2] - new[2])))
        METRICS["future_answer_prior_logits_max_abs"] = prior_difference
        METRICS["future_answer_later_logits_max_abs"] = later_difference
        np.testing.assert_array_equal(old[:2], new[:2])
        self.assertGreater(later_difference, 1e-7)  # not a vacuous input-insensitive model

    def test_actual_gemma_first_answer_is_not_visible_to_its_predictor(self):
        batch = make_batch()
        changed = make_batch(ids=[[1, 7, 8, 19, 5, 2, 0, 0]])
        old = core.target_logits(self.policy.PaliGemma.llm, batch, images(), image_mask())
        new = core.target_logits(self.policy.PaliGemma.llm, changed, images(), image_mask())
        np.testing.assert_array_equal(old[0], new[0])
        self.assertGreater(float(jnp.max(jnp.abs(old[1:] - new[1:]))), 1e-7)

    def test_ce_gradient_reaches_vlm_but_not_action_expert_or_check(self):
        policy = nnx.clone(self.policy)
        batch = make_batch()
        def objective(model):
            return core.subtask_text_ce(model.PaliGemma.llm, batch, images(), image_mask())
        (loss, _), grad = nnx.value_and_grad(objective, has_aux=True)(policy)
        flat = flatten(grad)
        embedding = {k: v for k, v in flat.items() if "/embedder/" in k}
        attention = {k: v for k, v in flat.items() if "/attn/" in k and "_1/" not in k}
        excluded = {k: v for k, v in flat.items() if "_1/" in k or k.startswith(("action_", "check_head/"))}
        self.assertTrue(embedding and attention and excluded, list(flat))
        METRICS["loss"] = float(loss)
        METRICS["embedding_grad_norm"] = float(jnp.sqrt(sum(jnp.sum(v * v) for v in embedding.values())))
        METRICS["vlm_attention_grad_norm"] = float(jnp.sqrt(sum(jnp.sum(v * v) for v in attention.values())))
        METRICS["action_expert_and_external_heads_max_abs_grad"] = max(float(jnp.max(jnp.abs(v))) for v in excluded.values())
        self.assertTrue(np.isfinite(float(loss)))
        self.assertGreater(METRICS["embedding_grad_norm"], 0)
        self.assertGreater(METRICS["vlm_attention_grad_norm"], 0)
        self.assertEqual(METRICS["action_expert_and_external_heads_max_abs_grad"], 0)

    def test_invalid_image_does_not_affect_real_gemma_output(self):
        batch = make_batch()
        old = core.target_logits(self.policy.PaliGemma.llm, batch, images(), image_mask())
        changed = images().at[:, 1].set(jnp.nan)
        new = core.target_logits(self.policy.PaliGemma.llm, batch, changed, image_mask())
        np.testing.assert_array_equal(old, new)

    def test_mask_direction_images_questions_answers_and_padding(self):
        mask, positions = core.prefix_lm_attention(make_batch(), image_mask())
        mask, positions = np.array(mask[0]), np.array(positions[0])
        question = [0, 2, 3, 4, 5]
        self.assertTrue(mask[np.ix_(question, question)].all())
        self.assertFalse(mask[:6, 6:].any())
        self.assertFalse(mask[1].any())
        self.assertFalse(mask[:, 1].any())
        self.assertFalse(mask[9:].any())
        self.assertFalse(mask[:, 9:].any())
        self.assertFalse(mask[6, 7])
        self.assertTrue(mask[7, 6])
        self.assertEqual(positions[:6].tolist(), [0, 0, 1, 2, 3, 4])

    def test_compact_targets_shift_eos_and_tied_existing_decode(self):
        batch = make_batch(two=True)
        self.assertEqual(batch.target_batch.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(batch.predictor_text_positions.tolist(), [2, 3, 4, 2, 3])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 9, 2])
        shape_trace = []
        original = core._decode_existing_embedding
        def traced_decode(module, hidden):
            shape_trace.append(hidden.shape)
            return original(module, hidden)
        before = flatten(nnx.state(self.policy))
        with mock.patch.object(core, "_decode_existing_embedding", traced_decode):
            logits = core.target_logits(self.policy.PaliGemma.llm, batch, images(2), image_mask(2))
        self.assertEqual(shape_trace, [(5, 16)])
        self.assertEqual(logits.shape, (5, gemma.PALIGEMMA_VOCAB_SIZE))
        hidden = core.text_prelogits(self.policy.PaliGemma.llm, batch, images(2), image_mask(2))
        selected = hidden[batch.target_batch, 3 + batch.predictor_text_positions]
        embedding = next(v for k, v in before.items() if k.endswith("embedder/input_embedding"))
        np.testing.assert_array_equal(logits, jnp.dot(selected, embedding.T))
        after = flatten(nnx.state(self.policy))
        self.assertEqual(set(before), set(after))
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        METRICS["decoded_target_slots"] = int(logits.shape[0])
        METRICS["existing_vocabulary_size"] = int(logits.shape[1])
        METRICS["new_parameter_paths"] = []

    def test_copy_own_token_cannot_fake_low_next_token_ce(self):
        batch = make_batch(two=True)
        correct = jnp.zeros((5, 20)).at[jnp.arange(5), batch.target_ids].set(15)
        own_ids = batch.token_ids[batch.target_batch, batch.predictor_text_positions]
        copy = jnp.zeros((5, 20)).at[jnp.arange(5), own_ids].set(15)
        good, _ = core.ce_from_target_logits(correct, batch)
        bad, _ = core.ce_from_target_logits(copy, batch)
        METRICS["correct_next_token_ce"] = float(good)
        METRICS["copy_own_input_token_ce"] = float(bad)
        self.assertLess(float(good), 1e-4)
        self.assertGreater(float(bad), 14)

    def test_per_example_mean_does_not_weight_longer_answer_more(self):
        batch = make_batch(two=True)
        logits = jnp.arange(5 * 20, dtype=jnp.float32).reshape(5, 20) / 50
        loss, metrics = core.ce_from_target_logits(logits, batch)
        values = np.array(logits)
        log_z = np.log(np.exp(values).sum(axis=1))
        nll = log_z - values[np.arange(5), np.array(batch.target_ids)]
        expected = np.array([nll[:3].mean(), nll[3:].mean()])
        np.testing.assert_allclose(metrics["text_ce_per_example"], expected, atol=1e-6)
        self.assertAlmostEqual(float(loss), float(expected.mean()), places=6)

    def test_host_rejects_bidirectional_or_unterminated_targets(self):
        batch = make_batch()
        ids, valid, question, answer = map(np.array, batch[:4])
        for q, a, tokens in [(valid, answer, ids), (question, answer, np.where(ids == 2, 11, ids)),
                              (question.astype(int), answer, ids)]:
            with self.assertRaises(ValueError):
                core.make_text_ce_batch(tokens, valid, q, a, eos_id=2, pad_id=0,
                                        vocab_size=gemma.PALIGEMMA_VOCAB_SIZE)

    def test_current_image_embeddings_have_live_gradient(self):
        batch = make_batch()
        gradient = jax.grad(lambda im: core.subtask_text_ce(self.policy.PaliGemma.llm, batch, im, image_mask())[0])(images())
        self.assertGreater(float(jnp.linalg.norm(gradient)), 0)
        np.testing.assert_array_equal(gradient[:, 1], 0)
        METRICS["image_embeddings_grad_norm"] = float(jnp.linalg.norm(gradient))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    import json
    (Path(__file__).parent / "text_ce_jax_toy_metrics.json").write_text(json.dumps({
        "status": "PASS_TINY_GEMMA_CPU_ONLY" if result.result.wasSuccessful() else "FAIL",
        "backend": jax.default_backend(), "metrics": METRICS,
        "actual_checkpoint_tested": False, "tokenizer_adapter_tested": False,
        "siglip_encoder_tested": False, "ar_runtime_implemented": False,
    }, indent=2) + "\n")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
