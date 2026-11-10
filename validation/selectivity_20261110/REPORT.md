# Existing-result CPU analysis, 2026-11-10

Snapshot UTC: 2026-11-10T06:24:46.572565+00:00. No training, simulation or inference was launched.

## Plain coverage comparison

All three have160 common scene/seed/episode keys and matching language,rep0,execute25,and official noise contract. Plain4 ran on A100-1; plain8/16 on A100-2. Therefore comparisons involving plain4 are exploratory across A100 nodes, not the requested same-machine confirmation.

| First → second | Success | Δ pp | Paired95% CI pp | Wins/losses | Exact sign p |
|---|---:|---:|---:|---:|---:|
| plain4 → plain8 | 114→105/160 | -5.62 | [-13.75, +2.50] | 18/27 | 0.2327 |
| plain4 → plain16 | 114→106/160 | -5.00 | [-12.50, +2.50] | 19/27 | 0.3020 |
| plain8 → plain16 | 105→106/160 | +0.62 | [-6.88, +8.12] | 22/21 | 1.0000 |

The three point estimates do not establish a monotonic decrease or a causal data-volume effect: task coverage also changes. CIs describe scene sampling only; they do not incorporate hardware or training-seed variation.

## Successful-scene calls

Each cell is successful n; median [Q1,Q3]. Only complete160-models are in this table. bn4 is recorded separately as partial until all160 complete. Success subsets differ, so this is descriptive efficiency, not a matched-scene speed claim.

| Task | plain4 | plain8 | plain16 | bn8 | bn16 |
|---|---|---|---|---|---|
| beat_block_hammer | 16; 5 [5,5] | 12; 5 [5,5] | 18; 5 [5,5.75] | 20; 5 [5,5] | 19; 5 [5,5] |
| blocks_ranking_size | 8; 19.5 [19,20.5] | 7; 22 [20,38] | 8; 24.5 [20,29.5] | 8; 21.5 [20,23] | 6; 26.5 [20.75,27] |
| click_alarmclock | 12; 3 [3,3] | 13; 3 [3,6] | 17; 3 [3,4] | 19; 3 [3,6] | 20; 3.5 [3,5.5] |
| click_bell | 14; 3 [3,8.75] | 10; 3.5 [3,4] | 6; 4 [3.25,4.75] | 17; 4 [3,5] | 15; 4 [3,6.5] |
| handover_block | 19; 11 [11,11] | 16; 12 [12,12.25] | 14; 11 [11,12] | 15; 12 [11,12] | 15; 12 [11.5,13] |
| move_can_pot | 17; 6 [6,6] | 17; 6 [6,7] | 14; 6 [6,6.75] | 18; 6 [6,6] | 17; 6 [6,6] |
| move_pillbottle_pad | 17; 6 [6,7] | 19; 7 [6.5,7.5] | 20; 6 [6,7] | 19; 6 [6,6.5] | 20; 6 [6,6.25] |
| move_stapler_pad | 11; 6 [6,7] | 11; 6 [6,7] | 9; 6 [6,7] | 8; 6 [6,6.25] | 10; 7 [6,7] |

Partial models: bn4 68/160.

## Bell and pressing-task failures

| Model | Hammer success/failure | Clock success/failure | Bell success/failure | Failures reaching budget, all3 |
|---|---:|---:|---:|---:|
| plain4 | 16/4 | 12/8 | 14/6 | 18/18 |
| plain8 | 12/8 | 13/7 | 10/10 | 25/25 |
| plain16 | 18/2 | 17/3 | 6/14 | 19/19 |
| bn8 | 20/0 | 19/1 | 17/3 | 4/4 |
| bn16 | 19/1 | 20/0 | 15/5 | 6/6 |
| bn4 | 17/3 | 17/3 | 6/2 | 8/8 |

All physical failure causes remain UNKNOWN. Joint-only traces cannot establish hover/raise, wrong object, wrong hand, or contact. Exhausting the command budget can coexist with any of those causes and must not be called their alternative.

Core and blank-original bell wording matches exactly on the10 common scenes. Training CF captions are per-step hover/press/raise commands, unlike full-task instructions. Bell CF segment counts/kinds:
- plain4: 0 segments, {}.
- small8: 118 segments, {'true': 89, 'arm': 29}.
- expanded16: 313 segments, {'true': 238, 'arm': 75}.

This metadata does not establish press↔raise counterfactual contamination: bell has no positive motion-CF segment in these packs. Correct hover/press/raise expert steps are not themselves wrong-action demonstrations. Whether cross-task data causes interference remains unproven.

Artifacts: SOURCE_CONTRACTS.json, EPISODE_SNAPSHOT.json, SUCCESS_CALLS.json, PLAIN_COVERAGE_PAIRED.json, FAILURE_OBSERVABLES.json, BELL_LANGUAGE.json.
