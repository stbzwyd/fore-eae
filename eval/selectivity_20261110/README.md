# Step-boundary proxy sensitivity

This is a small offline diagnostic, below R1, s43 and IOQ in priority. It creates no training data and starts no simulator. Preparation alone is not an inference result.

`probe.py --prepare` freezes PANEL.json, COVERAGE.json and PLAN.json from existing core8 RGB observations. There are320 unique frames:20 boundary and20 middle frames per task. Boundary means within5 frames of the current annotated step's start or last frame; middle is more than10 frames from either endpoint. Cameras were cached every10 frames. **This proxy is not measured divergence between two counterfactual trajectories.** Hammer uses the explicitly labelled training-expert cache fallback; it is not a held-out observation source.

Each frame supplies its current step caption, empty text, and same-step arm/object/motion counterfactual captions. `other_step` is excluded. All instructions and five models share the same Gaussian noise at that frame. Metrics use the50×14 real action output, with both L2 and RMS. A frame's multiple captions of the same kind are averaged before computing the stratum mean. Results include numerator, denominator, their ratio and per-task statistics, so a larger ratio caused only by a smaller denominator remains visible.

```
python probe.py --role P9000 --out /absolute/path/to/new_attempt
```

Roles and existing checkpoint paths are in MODELS.json; every role uses one GPU and its existing service's configuration. No shared environment upgrade or model-source modification is required. A controller must acquire the usual empty-GPU/job locks; this script itself does not allocate a GPU or create a keeper. A fresh output attempt preserves previous results. PROGRESS.json reports completed frames; RESULT.json ends with `COMPLETE_CORE_PROXY_ONLY`. This does **not** mean held8 or behavior evaluation completed.

Held8 remains `INPUT_MISSING_RGB`: its frozen expert pickle contains replay/planner information, not RGB samples for this diagnostic. Do not silently substitute the old core panel. Changes in output magnitude are neither correctness of the new action nor proof that the model selectively understands a command.
