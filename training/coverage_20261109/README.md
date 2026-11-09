# Coverage, seed and bottleneck development batch (2026-11-09)

Approved by `claude-curve-seed-sweep-20261109` and `claude-accept-qlr-muon-20261109` in `docs/G4_PROGRESS.md`.

- `REGISTRY.json`: ten finite arms, A → B → C → D. Dispatch skips unavailable inputs while preserving this order among ready jobs.
- `data_manifests/`: frozen task/segment/frame lists and source hashes. A is a coverage expansion curve; task composition also changes.
- `launch.py`: B0 → S1 1000 → fresh optimizer → main 9000. Standard/CF 75/25, batch64, FM only. Independent 50-step smoke outputs.
- `worker.py`: existing host GPU locks + shared per-arm lock, four genuinely idle cards per run, inherited locks and durable trainer exits. Each failure preserves its logs and stops dependent stages; other approved arms continue.
- `READY_H20.json`: host data/code readiness. The extra26 transfer releases only the two curveall jobs after complete verification.
- `query_optimizer.py`: multiply query updates by 3 after Adam normalization; pretrained updates unchanged.
- `muon_optimizer.py`, `vendor/`: semantically selected transformer matrix updates with pinned source provenance; other parameters use AdamW. No shared environment upgrade.
- `serve_coverage.py`: raw-prefix/bottleneck model service, including 16/32/64 query configurations.

Runtime receipts are in `training/coverage_20261109/runtime/` on the H20 shared filesystem. Parameters and metrics are physically under `/data/yandong.wang/workspace/fore/h20_shared_20261104/`. Current work is displayed in the existing five-minute `task_runing.md` board.

`python3 training/coverage_20261109/start_workers.py --host h20-3 --slots 2` starts idempotent persistent workers using the already-authenticated connection. It does not reauthenticate, preempt an occupied GPU, or modify older queues. H20-1/2 workers wait until cards are genuinely free.

A/B evaluate held8 twice and core160. C/D evaluate only old-dev E0 twice and core160; their held8 panels remain locked until configuration selection. Smoke tests establish technical stability, not absence of forgetting or improved instruction following.
