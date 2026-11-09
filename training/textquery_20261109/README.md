# Command-only 32-query input

One s42 exploration: replace the existing multimodal skill input with a fresh
command-only VLM forward. Keep the original 32 state queries and the 64-query
action interface. There is no new layer, auxiliary loss, verb parser, or
hand/object/verb split.

| Interface | First path | Second path | Action expert reads |
| --- | --- | --- | --- |
| Existing full bottleneck | Image + command + numerical state → 32 queries | Image + numerical state, no command → 32 queries | 64 query KV positions |
| C, compression only | One image + command + state encoding → 64 queries | Same shared encoding | 64 query KV positions |
| S, separation only | Full image + command + state encoding, retain instruction-token KV | Image + state encoding without command | Uncompressed state-prefix + instruction KV |
| This variant | **Raw command tokens only → fresh VLM → 32 queries** | Exact existing image + state branch → 32 queries | 64 query KV positions |

S's retained instruction tokens are already multimodally contextualized; S
therefore does not establish an image-independent command path. The new variant
isolates the input before the transformer. The state branch is unchanged in
architecture and information access; its weights are trained with FM as before.

## Data and initialization

- Experiment: `ioq_20261109_bn32_s42` (canonical G4 name; source directory stays `textquery_20261109`).
- Reuse `coverage_20261109/data_manifests/small8.json`, the exact old 82,800-frame
  CF pack including push; native frame sampler, 75% standard / 25% CF.
- B0 initialization, seed 42, same `craft_skill` and `craft_state` parameter
  names, each 32×2048. Reuse the existing embedding mean + seeded N(0, .02)
  loader. Do not multiply queries by √2048 or reuse a trained bn checkpoint as
  the new initialization.
- S1 1,000 updates → main 9,000 updates; same batch 64, FM-only loss,
  AdamW/schedule/EMA and stage-boundary optimizer reset as the matching recipe.
- Existing P9000/bn9000 are the comparisons. No additional baseline is created.
- Training authorization is `claude-ioq-arm-20261109`: next four truly idle H20
  cards before pending B bn43. `ioq_queue.py` holds the shared job and GPU leases
  through smoke50 → S1 → main. Existing trainers are not interrupted; C/D stay
  paused. `--mode inspect` remains the launcher default.

## Prompt and positions

π0.5's normal prompt is `Task: <command>, State: <discretized state>; Action:`.
Reuse the existing SentencePiece source-offset annotation to keep exactly the
command token IDs, excluding headers, state values, suffix, BOS and padding.
The tokenizer and ordinary full prompt are unchanged. Non-command IDs are
replaced by zero and masked before the fresh instruction forward. No image
embedding, numerical state or previously fused cache enters this forward.

Instruction RoPE positions are compact command-content positions, followed by
its 32 query positions. Reusing the old skill positions would retain image-mask
and numerical-state **length** dependencies. The state KV and its original
positions are unchanged. The action start position is reconstructed exactly
from the state branch end and full/state-only prompt-length difference, so the
action suffix keeps the old schedule. This experiment tests the command-only
input as a whole: it removes visual and numeric-state access from the first
branch and necessarily changes that branch's positional coordinates. It does
not isolate visual access as the only changed factor.

The two branches share the original VLM weights, but each receives an
independent forward input. At fixed weights, changing images or numerical state
cannot change command KV. Action generation can still combine both branches.

## Interfaces

```bash
python training/textquery_20261109/launch.py --stage s1 --mode inspect
python training/textquery_20261109/launch.py --stage main --mode inspect
python training/textquery_20261109/check_cpu.py
```

The same launcher accepts `--mode train --fsdp-devices 4` (or 8) and isolated
`--smoke-steps 50` after scheduling. It reuses the existing trainer and save
schedule, without modifying their source. `serve.py` accepts the ordinary EAE
server arguments and installs the same model plus prompt-boundary transform;
the frozen evaluation protocol and four evaluation files remain unchanged.

`CPU_CHECK.json` records three actual tiny-Gemma forward checks: command KV
invariance to images/state, exact state-path preservation under command swaps,
and nonzero action response to either query branch with no raw-input bypass.
Tokenizer and train/serve configuration equality are checked in the same run.
