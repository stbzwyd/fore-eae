# Muon implementation provenance (2026-11-09)

The runnable module is `../muon_optimizer.py`. The two `.py.txt` files here are
immutable source references, not imported code. Nothing is installed or upgraded
in the shared Python environment.

## Primary sources and licenses

1. Official Optax `optax/contrib/_muon.py`, commit
   `67cfab4cf13806731277b4a71aa800df9d27517b`, Apache-2.0.
   Source: https://github.com/google-deepmind/optax/blob/67cfab4cf13806731277b4a71aa800df9d27517b/optax/contrib/_muon.py
   Local `optax_muon_reference.py.txt` SHA256:
   `7997fb5103db495cccc959317e1268dcc78494c462d6e719325dd0d33a64deee`.
   License saved as `OPTAX_LICENSE`, SHA256:
   `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.
   The semantic reduction/output/batch-axis treatment and consistent RMS scaling
   follow this implementation. It explicitly attributes the latter scaling to
   *Muon is Scalable for LLM Training*, https://arxiv.org/abs/2502.16982.

2. Original KellerJordan/Muon `muon.py`, commit
   `64560829f70a216f8263ea8ae0fefeac8b451d36`, MIT.
   Source: https://github.com/KellerJordan/Muon/blob/64560829f70a216f8263ea8ae0fefeac8b451d36/muon.py
   Local `keller_muon_reference.py.txt` SHA256:
   `2479665a90124f62e4df557816665851ca317e42fcfda2af1da02c1f44ab5f3d`.
   License saved as `KELLER_MUON_LICENSE`, SHA256:
   `8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b`.
   Momentum and Nesterov follow this source: m = .95m + .05g,
   direction = .95m + .05g. No Adam-style momentum bias correction is added.

## Local recipe and adaptations

- Compatibility: JAX 0.5.3 / Optax 0.2.4 / Flax 0.10.2. Only public APIs used.
- Five Newton–Schulz iterations, coefficients `(3.4445,-4.7750,2.0315)`.
- Normalize each matrix separately by Frobenius norm + 1e-7.
- **NS and momentum use float32**, deliberately unlike the original bfloat16
  implementation; no AOL, spectral preconditioning, adaptive norm or Polar
  Express variant is enabled.
- Shape scaling is `.2*sqrt(max(fan_in,fan_out))` (nominal matched update RMS),
  not the original width-only scaling. This is not exact per-update RMS clipping.
- Same learning-rate schedule as AdamW, same global gradient clip 1 applied once
  before partitioning. Weight decay is 1e-10 on both partitions. The AdamW
  partition retains beta1=.9, beta2=.95, epsilon=1e-8.
- Query token tables, embeddings, action input/output projections, all norm
  parameters, biases, LoRA parameters and unrecognized tensors retain AdamW.
- No raw rank-2 heuristic: only known Transformer block linear maps enter Muon.

## Parameter semantics

All unspecified axes below are independent batch axes. In Gemma, `L` is scanned
depth; `B` is fused Q/K/V or gated-MLP branch. Neither is flattened into a matrix.
The VLM and action expert use the same rules (names may have expert suffix `_1`).

| Parameter | Layout | Matrix input | Matrix output | Independent batch |
|---|---|---|---|---|
| Gemma q_einsum/w | L,N,D,H | D | N*H | L |
| Gemma kv/qkv_einsum/w | L,B,N,D,H | D | N*H | L,B |
| Gemma attn_vec_einsum/w | L,N,H,D | N*H | D | L |
| Gemma mlp/gating_einsum | L,B,D,F | D | F | L,B |
| Gemma mlp/linear | L,F,D | F | D | L |
| SigLIP attention query/key/value kernel | [L,]D,N,H | D | N*H | [L] |
| SigLIP attention out kernel | [L,]N,H,D | N*H | D | [L] |
| SigLIP MLP Dense kernel | [L,]D,F | D | F | [L] |

Layouts checked against local frozen `code/pi05/src/openpi/models/gemma.py` and
`siglip.py`. Heads are combined as one linear map's output/input dimensions;
fused Q/K/V and gate branches are orthogonalized separately. Unknown shape or
path falls back to AdamW and is visible in `parameter_report(actual_nnx_state)`.

## Validation scope

`../test_optimizer_cpu.py` checks routing, independent scanned layers and fused
branches, attention reshaping, exact AdamW behavior on its partition, zero
gradients, finite updates, schedule, JIT and NNX State compatibility. A later
50-step GPU smoke can establish finite training and obvious drift only. It
cannot establish absence of forgetting or improved RoboTwin behavior.
