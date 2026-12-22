"""CPU-only contracts for task/observation -> active-subtask text supervision.

This is not a Pi05 trainer, tokenizer, inference controller, or model variant.
Token IDs are supplied by an independently verified native-tokenizer adapter.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


@dataclass(frozen=True)
class SubtaskRecord:
    episode_id: str
    split_group_id: str
    scene_seed: int
    split: str
    high_level_task: str
    subtask: str
    frame: int
    step_start: int
    step_end_exclusive: int
    observation_frame: int
    image_refs: tuple[str, ...]
    state_ref: str
    action_ref: str
    observation_equivalence_id: str
    subtask_semantic_key: str
    user_constraints: tuple[str, ...] = ()
    user_constraint_source: str = "none"
    branch_kind: str = "original_expert"
    task_prompt_scope: str = "episode"
    high_level_source: str = "episode_task_annotation"
    subtask_source: str = "executed_expert_step"
    target_semantics: str = "active_subtask_at_observation"
    expert_verified: bool = True

    def validate(self) -> None:
        if not self.episode_id or not self.split_group_id:
            raise ValueError("episode_id and split_group_id are required")
        if self.scene_seed < 0 or self.split not in {"train", "val", "test"}:
            raise ValueError("invalid scene seed or split")
        if self.step_start < 0 or not self.step_start <= self.frame < self.step_end_exclusive:
            raise ValueError("frame is outside the active step's half-open interval")
        if self.observation_frame != self.frame:
            raise ValueError("planner observation must be the current frame, never a future frame")
        if not self.image_refs or not all(self.image_refs) or not self.state_ref or not self.action_ref:
            raise ValueError("current images/state and executed action references are required")
        if not self.observation_equivalence_id or not self.subtask_semantic_key:
            raise ValueError("canonical observed-input identity and semantic target key are required")
        if self.branch_kind not in {"original_expert", "cf_expert"}:
            raise ValueError("unrecognized branch provenance")
        if self.user_constraints:
            if self.user_constraint_source != "recorded_user_request" or not all(map(_normalize, self.user_constraints)):
                raise ValueError("constraints require independently recorded user-request provenance")
        elif self.user_constraint_source != "none":
            raise ValueError("constraint provenance was declared without constraints")
        if self.branch_kind == "cf_expert" and not self.user_constraints:
            raise ValueError("CF branch needs recorded user constraints; task/obs alone cannot identify requested branch")
        if self.task_prompt_scope != "episode" or self.high_level_source != "episode_task_annotation":
            raise ValueError("step command cannot be reused as the planner question")
        if self.subtask_source != "executed_expert_step" or not self.expert_verified:
            raise ValueError("counterfactual candidate captions alone are not positive text targets")
        if self.target_semantics != "active_subtask_at_observation":
            raise ValueError("next/active-step semantics must not be silently mixed")
        task, subtask = _normalize(self.high_level_task), _normalize(self.subtask)
        if not task or not subtask:
            raise ValueError("task and subtask must be nonempty")
        if subtask in task:
            raise ValueError("verbatim target is already present in the high-level question")
        if any(subtask in _normalize(constraint) for constraint in self.user_constraints):
            raise ValueError("complete step command in constraints is direct execution, not planner supervision")

    def planner_inputs(self) -> dict:
        """Strict allowlist: no target caption, actions, next images, or step index."""
        self.validate()
        return {
            "task": self.high_level_task,
            "image_refs": self.image_refs,
            "state_ref": self.state_ref,
            "user_constraints": self.user_constraints,
        }

    def low_level_inputs(self) -> dict:
        self.validate()
        return {
            "step_command": self.subtask,
            "image_refs": self.image_refs,
            "state_ref": self.state_ref,
        }


def validate_records(records: Sequence[SubtaskRecord]) -> dict:
    groups: dict[str, str] = {}
    episodes: dict[str, str] = {}
    planner_targets: dict[tuple, str] = {}
    ids: set[tuple[str, int]] = set()
    counts = {"train": 0, "val": 0, "test": 0}
    for record in records:
        record.validate()
        if record.split_group_id in groups and groups[record.split_group_id] != record.split:
            raise ValueError("a scene/paired group crosses dataset splits")
        if record.episode_id in episodes and episodes[record.episode_id] != record.split:
            raise ValueError("an episode crosses dataset splits")
        groups[record.split_group_id] = record.split
        episodes[record.episode_id] = record.split
        planner_key = (record.observation_equivalence_id, _normalize(record.high_level_task),
                       tuple(_normalize(c) for c in record.user_constraints))
        previous = planner_targets.get(planner_key)
        if previous is not None and previous != record.subtask_semantic_key:
            raise ValueError("same planner input has incompatible single-target labels; recorded constraints or explicit multimodal supervision required")
        planner_targets[planner_key] = record.subtask_semantic_key
        key = record.episode_id, record.frame
        if key in ids:
            raise ValueError("duplicate episode/frame record")
        ids.add(key)
        counts[record.split] += 1
    return {"records": len(records), "split_groups": len(groups), "counts": counts}


@dataclass(frozen=True)
class PackedText:
    token_ids: np.ndarray
    valid_mask: np.ndarray
    ar_mask: np.ndarray
    target_token_mask: np.ndarray
    prefix_length: int
    answer_length: int


def pack_text(
    prefix_ids: Sequence[int], answer_ids: Sequence[int], *, eos_id: int, pad_id: int, max_length: int
) -> PackedText:
    """Prefix includes native BOS and answer delimiter; answer excludes BOS/EOS.

    All answer tokens, including EOS, are causal targets. No silent truncation.
    This low-level API cannot prove semantic non-leakage of caller-supplied IDs.
    """
    prefix, answer = list(prefix_ids), list(answer_ids)
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    if not prefix or not answer:
        raise ValueError("a nonempty prefix and answer are required")
    if eos_id == pad_id or eos_id in answer or pad_id in prefix + answer:
        raise ValueError("invalid padding/EOS placement")
    if any(not isinstance(t, (int, np.integer)) or t < 0 for t in prefix + answer + [eos_id, pad_id]):
        raise ValueError("token IDs must be nonnegative integers")
    ids = prefix + answer + [eos_id]
    if len(ids) > max_length:
        raise ValueError("sample overflows; do not truncate subtask or EOS silently")
    valid = np.arange(max_length) < len(ids)
    target = (np.arange(max_length) >= len(prefix)) & valid
    return PackedText(
        token_ids=np.asarray(ids + [pad_id] * (max_length - len(ids)), dtype=np.int32),
        valid_mask=valid,
        ar_mask=target.copy(),
        target_token_mask=target,
        prefix_length=len(prefix),
        answer_length=len(answer) + 1,
    )


def attention_mask(pack: PackedText, *, image_tokens: int = 0) -> np.ndarray:
    """[query,key] mask: image/question prefix bidirectional, answer causal.

    Image count refers to current valid image tokens. An integration adapter must
    propagate native per-camera masks, rather than marking absent images valid.
    """
    if image_tokens < 0:
        raise ValueError("negative image-token count")
    valid = np.concatenate([np.ones(image_tokens, dtype=bool), pack.valid_mask])
    ar = np.concatenate([np.zeros(image_tokens, dtype=bool), pack.ar_mask])
    blocks = np.cumsum(ar)
    return (blocks[None, :] <= blocks[:, None]) & valid[:, None] & valid[None, :]


def shifted_targets(pack: PackedText) -> tuple[np.ndarray, np.ndarray]:
    """Logit at text position i predicts token i+1, not its own input token."""
    return pack.token_ids[1:], pack.target_token_mask[1:] & pack.valid_mask[:-1]


def next_token_ce(logits: np.ndarray, pack: PackedText) -> float:
    """Reference CE for text-only pre-logits already aligned after image tokens.

    Input shape [L-1,V]. A model adapter must remove image positions explicitly.
    Stable NumPy implementation is an executable contract, not a training loss.
    """
    targets, supervised = shifted_targets(pack)
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != len(targets):
        raise ValueError("expected text-aligned logits [max_length-1,vocab]")
    if not np.isfinite(scores).all() or scores.shape[1] <= int(pack.token_ids.max()):
        raise ValueError("non-finite logits or vocabulary smaller than token IDs")
    if not supervised.any():
        raise ValueError("sample has no text targets")
    scores = scores[supervised]
    selected = targets[supervised]
    maximum = scores.max(axis=1)
    log_z = maximum + np.log(np.exp(scores - maximum[:, None]).sum(axis=1))
    return float((log_z - scores[np.arange(len(selected)), selected]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="NEW JSONL contract manifest; no media are loaded")
    args = parser.parse_args()
    records = []
    for line in args.manifest.read_text().splitlines():
        item = json.loads(line)
        item["image_refs"] = tuple(item["image_refs"])
        item["user_constraints"] = tuple(item.get("user_constraints", ()))
        records.append(SubtaskRecord(**item))
    result = validate_records(records)
    result["scope"] = "metadata contract only; paths/media/annotations not validated against source"
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
