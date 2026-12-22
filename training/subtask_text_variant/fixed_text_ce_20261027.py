"""Fixed-shape train-only subtask CE; no action prompt or model changes."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from text_ce_jax import text_prelogits, _decode_existing_embedding


class FixedTextBatch(NamedTuple):
    token_ids: jax.Array
    valid_mask: jax.Array
    question_mask: jax.Array
    answer_mask: jax.Array
    predictor_text_positions: jax.Array  # [B,A], including masked target slots
    target_ids: jax.Array
    target_valid: jax.Array
    target_counts: jax.Array


def pack_fixed(tokenizer, tasks, states, answers, *, question_slots=192, answer_slots=32):
    """Native question/answer tokenization on host, fixed [B,Q+A] layout.

    Question text never includes the answer; variable question lengths remain
    contiguous with their answers. Only the gather target slots are padded.
    """
    if not tasks or len(tasks) != len(answers) or len(states) != len(tasks):
        raise ValueError('Text batch must contain aligned task/state/answer rows')
    eos, bos = tokenizer.eos_id(), tokenizer.bos_id()
    pad = tokenizer.pad_id()
    pad = 0 if pad < 0 else pad
    if min(eos, bos) < 0 or eos == pad or question_slots < 2 or answer_slots < 2:
        raise ValueError('Invalid native token IDs or fixed capacities')
    b, length = len(tasks), question_slots + answer_slots
    ids = np.full((b, length), pad, np.int32)
    valid = np.zeros((b, length), bool)
    question = np.zeros_like(valid)
    answer = np.zeros_like(valid)
    positions = np.zeros((b, answer_slots), np.int32)
    targets = np.full((b, answer_slots), pad, np.int32)
    target_valid = np.zeros((b, answer_slots), bool)
    counts = np.zeros(b, np.int32)
    for i, (task, state, caption) in enumerate(zip(tasks, states, answers, strict=True)):
        task = str(task).strip().replace('_', ' ').replace('\n', ' ')
        caption = str(caption).strip().replace('_', ' ').replace('\n', ' ')
        if not task or not caption:
            raise ValueError('Empty task/subtask label')
        discrete = np.digitize(np.asarray(state), np.linspace(-1, 1, 257)[:-1]) - 1
        prompt = f"Task: {task}, State: {' '.join(map(str, discrete))};\nSubtask: "
        q = list(tokenizer.encode(prompt, add_bos=True))
        a = list(tokenizer.encode(caption, add_eos=True))
        if not q or q[0] != bos or not a or a[-1] != eos:
            raise ValueError('Native BOS/EOS mismatch')
        if len(q) > question_slots or len(a) > answer_slots:
            raise ValueError(f'CE text exceeds fixed capacity: question={len(q)}, answer={len(a)}')
        n, m = len(q), len(a)
        ids[i, :n+m] = q + a
        valid[i, :n+m] = True
        question[i, :n] = True
        answer[i, n:n+m] = True
        positions[i] = n + np.arange(answer_slots) - 1
        targets[i, :m] = a
        target_valid[i, :m] = True
        counts[i] = m
    return FixedTextBatch(ids, valid, question, answer, positions, targets, target_valid, counts)


def fixed_target_logits(llm, batch, image_embeddings, image_valid_mask):
    hidden = text_prelogits(llm, batch, image_embeddings, image_valid_mask)
    selected = hidden[jnp.arange(hidden.shape[0])[:, None],
                      image_embeddings.shape[1] + batch.predictor_text_positions]
    return llm(selected, method=_decode_existing_embedding).astype(jnp.float32)


def masked_ce(logits, batch):
    nll = -jnp.take_along_axis(jax.nn.log_softmax(logits, axis=-1), batch.target_ids[..., None], axis=-1)[..., 0]
    counts = jnp.maximum(batch.target_counts, 1)
    per_sample = jnp.sum(jnp.where(batch.target_valid, nll, 0.), axis=-1) / counts
    loss = jnp.mean(per_sample)
    return loss, dict(text_ce=loss, text_target_tokens=jnp.sum(batch.target_valid),
                      text_aux_samples=jnp.asarray(logits.shape[0]), text_ce_per_sample=per_sample)


def fixed_subtask_ce(llm, batch, image_embeddings, image_valid_mask):
    return masked_ce(fixed_target_logits(llm, batch, image_embeddings, image_valid_mask), batch)
