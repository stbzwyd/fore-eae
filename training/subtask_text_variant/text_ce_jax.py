"""NEW subtask CE computation using Pi05's existing dual-expert Gemma weights.

No model/config/trainer is patched and no parameters are added.  A NEW adapter
must supply native-tokenizer IDs, explicit question/answer masks, and current
image embeddings. This is a teacher-forced text objective, not AR runtime.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class TextCEBatch(NamedTuple):
    token_ids: jax.Array                 # [B,L], native IDs including BOS and answer EOS
    valid_mask: jax.Array                # [B,L], question + answer, right-padded
    question_mask: jax.Array             # [B,L], nonempty native BOS/question/delimiter
    answer_mask: jax.Array               # [B,L], answer plus final EOS
    target_batch: jax.Array              # [N], compact valid target positions, no padding slots
    predictor_text_positions: jax.Array  # [N], target position minus one
    target_ids: jax.Array                # [N]
    target_counts: jax.Array             # [B]


def make_text_ce_batch(
    token_ids, valid_mask, question_mask, answer_mask, *, eos_id: int, pad_id: int, vocab_size: int
) -> TextCEBatch:
    """Host validation/packing before jit; does not tokenize or establish provenance.

    Canonical layout is [nonempty question][nonempty answer][EOS][right pad].
    The question includes native BOS and a verified fixed answer delimiter.
    Native tokenization and semantic non-leakage remain the data adapter's job.
    Compact target count N is static per compiled batch; bucket layouts later.
    """
    ids = np.asarray(token_ids)
    raw_masks = tuple(np.asarray(x) for x in (valid_mask, question_mask, answer_mask))
    if ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] < 3 or ids.dtype.kind not in "iu":
        raise ValueError("token_ids must be nonempty integer [B,L] with room for question, answer and EOS")
    if any(x.shape != ids.shape or x.dtype != bool for x in raw_masks):
        raise ValueError("valid/question/answer masks must be explicit bool [B,L]")
    valid, question, answer = raw_masks
    if eos_id == pad_id or not 0 <= eos_id < vocab_size or not 0 <= pad_id < vocab_size:
        raise ValueError("invalid or identical EOS/pad IDs")
    if (ids < 0).any() or (ids >= vocab_size).any():
        raise ValueError("native token ID is outside the existing model vocabulary")
    if (question & answer).any() or not np.array_equal(question | answer, valid):
        raise ValueError("question and answer must be disjoint and exactly cover valid tokens")
    if (ids[~valid] != pad_id).any() or (ids[valid] == pad_id).any():
        raise ValueError("padding ID/valid mask disagree")
    for row in range(ids.shape[0]):
        n_question, n_answer, n_valid = int(question[row].sum()), int(answer[row].sum()), int(valid[row].sum())
        if n_question < 1 or n_answer < 2:
            raise ValueError("each sample requires a question, at least one answer token, and EOS")
        if not np.array_equal(valid[row], np.arange(ids.shape[1]) < n_valid):
            raise ValueError("valid tokens must be right padded")
        if not np.array_equal(question[row], np.arange(ids.shape[1]) < n_question):
            raise ValueError("question must precede the contiguous causal answer")
        if ids[row, n_valid - 1] != eos_id or (ids[row, :n_valid - 1] == eos_id).any():
            raise ValueError("exactly one EOS must terminate the answer")
    batch, positions = np.nonzero(answer)
    return TextCEBatch(
        jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(valid), jnp.asarray(question), jnp.asarray(answer),
        jnp.asarray(batch, dtype=jnp.int32), jnp.asarray(positions - 1, dtype=jnp.int32),
        jnp.asarray(ids[batch, positions], dtype=jnp.int32), jnp.asarray(answer.sum(axis=1), dtype=jnp.int32),
    )


def prefix_lm_attention(batch: TextCEBatch, image_valid_mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return [B,I+L,I+L] query/key attention and compressed valid positions.

    Images/questions are bidirectional. They cannot see any answer token.
    Each answer query sees itself and the past; its logit predicts NEXT token.
    Invalid image/text positions are neither queries nor keys.
    """
    if image_valid_mask.ndim != 2 or image_valid_mask.shape[0] != batch.token_ids.shape[0]:
        raise ValueError("image_valid_mask must be bool [B,I]")
    if image_valid_mask.dtype != jnp.bool_:
        raise ValueError("image valid mask must be bool")
    valid = jnp.concatenate([image_valid_mask, batch.valid_mask], axis=1)
    ar = jnp.concatenate([jnp.zeros_like(image_valid_mask), batch.answer_mask], axis=1)
    blocks = jnp.cumsum(ar, axis=1)
    attention = (blocks[:, None, :] <= blocks[:, :, None]) & valid[:, :, None] & valid[:, None, :]
    return attention, jnp.maximum(jnp.cumsum(valid, axis=1) - 1, 0)


def text_prelogits(llm, batch: TextCEBatch, image_embeddings: jax.Array, image_valid_mask: jax.Array) -> jax.Array:
    """Use the existing Pi05 ToNNX(gemma.Module); action expert is absent.

    image_embeddings are the current obs's SigLIP outputs, NOT action/policy
    suffix embeddings. No stop-gradient is imposed here: a caller can train
    the existing vision encoder too. The CPU tests use fixed toy image vectors.
    """
    if len(llm.module.configs) != 2:
        raise ValueError("expected the existing Pi05 dual-expert Gemma")
    batch_size, _, width = image_embeddings.shape
    if batch_size != batch.token_ids.shape[0] or width != llm.module.configs[0].width:
        raise ValueError("image/text batch or VLM width mismatch")
    if image_valid_mask.shape != image_embeddings.shape[:2]:
        raise ValueError("each image embedding needs an explicit valid mask")
    text_embeddings = llm(batch.token_ids, method="embed")
    prefix = jnp.concatenate([image_embeddings.astype(text_embeddings.dtype), text_embeddings], axis=1)
    full_valid = jnp.concatenate([image_valid_mask, batch.valid_mask], axis=1)
    prefix = jnp.where(full_valid[..., None], prefix, jnp.zeros_like(prefix))
    attention, positions = prefix_lm_attention(batch, image_valid_mask)
    (hidden, action_hidden), _ = llm(
        [prefix, None], positions=positions, mask=attention,
        adarms_cond=[None, None], deterministic=True,
    )
    if action_hidden is not None:
        raise RuntimeError("text objective unexpectedly executed an action-expert suffix")
    return hidden


def _decode_existing_embedding(module, hidden):
    """Linen method callable: exact original tied embedding, no new LM head."""
    return module.embedder.decode(hidden)


def target_logits(llm, batch: TextCEBatch, image_embeddings: jax.Array, image_valid_mask: jax.Array) -> jax.Array:
    """Decode only N actual target predictors, not all image/question/pad slots."""
    hidden = text_prelogits(llm, batch, image_embeddings, image_valid_mask)
    selected = hidden[batch.target_batch, image_embeddings.shape[1] + batch.predictor_text_positions]
    return llm(selected, method=_decode_existing_embedding).astype(jnp.float32)


def ce_from_target_logits(logits: jax.Array, batch: TextCEBatch) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Per-example mean CE, then mean across examples; answer EOS is included."""
    if logits.ndim != 2 or logits.shape[0] != batch.target_ids.shape[0]:
        raise ValueError("expected compact target logits [N,V]")
    logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    nll = -jnp.take_along_axis(logp, batch.target_ids[:, None], axis=-1)[:, 0]
    sums = jax.ops.segment_sum(nll, batch.target_batch, num_segments=batch.token_ids.shape[0])
    per_example = sums / batch.target_counts
    loss = jnp.mean(per_example)
    return loss, {"text_ce": loss, "text_ce_per_example": per_example,
                  "text_target_tokens": jnp.asarray(batch.target_ids.size, dtype=jnp.int32)}


def subtask_text_ce(llm, batch: TextCEBatch, image_embeddings: jax.Array, image_valid_mask: jax.Array):
    """Differentiable core: returns (loss, metrics), suitable for nnx.value_and_grad.

    Do NOT feed a default bidirectional Pi05 prompt containing the answer.
    Explicitly combine with matched FM in a NEW trainer; this does not schedule
    batches, change gradients/optimizer, generate text, or select action prompts.
    """
    return ce_from_target_logits(target_logits(llm, batch, image_embeddings, image_valid_mask), batch)
