"""Build paper tables from completed, versioned result reports; no evaluation."""
from pathlib import Path
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP

ROOT = Path(__file__).resolve().parent
E = ROOT.parent.parent
sources = {}


def read(rel):
    path = E / rel
    blob = path.read_bytes()
    sources[rel] = hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def bold(text, enabled):
    return r"\textbf{" + text + "}" if enabled else text


def num(value, signed=False):
    x = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(x, "+.2f" if signed else ".2f")


trend = read("validation/live_results_20261111_0143/TREND.json")
closure = read("validation/live_results_20261111_0143/CLOSURE_REPORT.json")
coverage = read("validation/live_results_20261111_0143/COVERAGE.json")
held_models = closure["held160"]["models"]
held_pairs = {"8_tasks_s42": ("P9000", "bn9000"),
              "16_tasks_s42": ("expanded_plain", "expanded_bn")}
rows = []
core_data = []
for key, group in trend["per_group"].items():
    n = group["n"]
    assert n == 160
    p, b = group["plain"], group["bottleneck"]
    lo, hi = group["ci95_pp"]
    hp = hb = "--"
    held_counts = None
    if key in held_pairs:
        a, c = [held_models[k] for k in held_pairs[key]]
        assert a["completed"] and c["completed"]
        assert a["episodes"] == c["episodes"] == 160
        hp = bold(num(100*a["successes"]/160), a["successes"] > c["successes"])
        hb = bold(num(100*c["successes"]/160), c["successes"] > a["successes"])
        held_counts = [a["successes"], c["successes"]]
    pack = group["sources"]["nominal_pack_tasks"]
    seed = group["sources"]["seed"]
    cells = [str(pack), str(seed), bold(num(100*p/n), p > b),
             bold(num(100*b/n), b > p), num(group['delta_pp'], True),
             f"[{num(lo, True)}, {num(hi, True)}]", hp, hb]
    rows.append(" & ".join(cells) + r" \\")
    core_data.append(dict(group=key, n=n, plain=p, dual=b,
                          delta_pp=group["delta_pp"], ci95_pp=[lo,hi],
                          held_counts=held_counts,
                          execution_hosts=group.get("execution_hosts")))

core = r"""\begin{table}[ht]
\centering
\caption{\textbf{Matched RoboTwin execution results.} Success rates (\%) on two
distinct eight-task panels, each with 160 episodes. Each row compares the same
CF training package, training seed, and recipe. Bold marks the better model
within each panel and row; it does not denote statistical significance.}
\label{tab:matched-execution}
\resizebox{\linewidth}{!}{%
\begin{tabular}{cccccccc}
\toprule
\makecell{CF package\\(tasks)} & Seed & \multicolumn{2}{c}{Core160 SR $\uparrow$} &
\makecell{Dual--Plain\\(pp)} & \makecell{Paired 95\% CI\\(pp)} & \multicolumn{2}{c}{Held160 SR $\uparrow$} \\
\cmidrule(lr){3-4}\cmidrule(lr){7-8}
& & Plain & Dual-route & & & Plain & Dual-route \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Core160 and Held160 are not the full RoboTwin 50-task benchmark. Held160
contains tasks with standard demonstrations but no CF demonstrations in the
compared 8/16-task packages. Package sizes 4/8/16/35 contain CF-positive
demonstrations for 4/7/14/29 tasks, respectively; coverage and sample count
both change. CIs are paired scene-bootstrap intervals at fixed training seeds.
The same 160 core scenes are reused across rows. ``--'' means no complete result
in this snapshot. Existing A100 runs are matched by scene/protocol; some pairs
use different physical nodes (recorded in the provenance file).
\end{minipage}
\end{table}
"""
(ROOT / "table_matched_execution.tex").write_text(core)

metric_keys = ["arm", "object_endpoint", "grasp_push", "remaining_motion", "step"]
denoms = [73, 78, 220, 80, 820]
unseen = [read(f"validation/unseen_e0_20261106/reports/r{r}_eab1dfcef033/SIX_PANEL.json") for r in range(2)]
small = [read(f"validation/p_continue_20261107/reports/HELD8_R{r}_1a76dd231e5b.json") for r in range(2)]
e0_data = []


def add_report_row(label, package, seed, reports, model):
    values = []
    for key, n in zip(metric_keys, denoms):
        assert all(x["panels"][key]["n"] == n for x in reports)
        values.append([x["panels"][key]["successes"][model] for x in reports])
    e0_data.append(dict(method=label, package=package, seed=seed, counts=values))


def add_coverage_row(label, package, seed, block, model_index):
    keys = ["arm", "object", "push", "motion_other", "original_step"]
    assert block["complete"]
    values=[]
    for key, n in zip(keys, denoms):
        assert all(block["replicates"][str(r)][key]["n"] == n for r in range(2))
        values.append([block["replicates"][str(r)][key]["successes"][model_index] for r in range(2)])
    e0_data.append(dict(method=label, package=package, seed=seed, counts=values))


add_report_row("B0", "0", "42", unseen, "B0")
for label, model in [("Plain", "P9000"), ("Dual-route", "bn9000")]:
    add_report_row(label, "8", "42", small, model)
for label, i in [("Plain",0), ("Dual-route",1)]:
    add_coverage_row(label, "8", "43", coverage["small8_s43_held8"], i)
for label, model in [("Plain", "expanded_plain"), ("Dual-route", "expanded_bn")]:
    add_report_row(label, "16", "42", unseen, model)
for label, i in [("Plain",0), ("Dual-route",1)]:
    add_coverage_row(label, "35", "42", coverage["curveall35_held8"], i)

e0_rows=[]
for i, row in enumerate(e0_data):
    if i in (1,3,5,7):
        e0_rows.append(r"\midrule")
    label = row["method"]
    cells = [f'{row["package"]} / {row["seed"]}', label]
    cells += [f"{v[0]} / {v[1]}" for v in row["counts"]]
    e0_rows.append(" & ".join(cells) + r" \\")
e0 = r"""\begin{table}[ht]
\centering
\caption{\textbf{Fine-grained instruction following on CF-held-out tasks.}
Each cell gives successful rows in evaluation-noise repeats $r_0/r_1$;
the denominator in each column applies separately to each repeat.}
\label{tab:held-e0}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\makecell{CF package\\/ training seed} & Method & \makecell{Arm\\/73} &
\makecell{Object\\/78} & \makecell{Grasp$\to$Push\\/220} &
\makecell{Other motion\\/80} & \makecell{Original step\\/820} \\
\midrule
""" + "\n".join(e0_rows) + r"""
\bottomrule
\end{tabular}}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Held-out refers to CF demonstrations, not standard task demonstrations.
The two numbers in each cell are noise repeats, not two training seeds.
Multiple instruction rows may share a scene; row counts are not independent
scene counts. B0 is the RoboTwin-finetuned $\pi_{0.5}$ checkpoint, not the
unadapted public model. Plain/Dual rows use the 9000-step main-stage checkpoint.
In particular, small-data s42 Plain has 4/6 successful other-motion rows;
these entries must not be replaced by zero.
\end{minipage}
\end{table}
"""
(ROOT / "table_instruction_following.tex").write_text(e0)

(ROOT / "RESULTS_DATA.json").write_text(json.dumps(dict(
    source_snapshot="2026-11-11", units="core/held percentages; E0 raw counts",
    core=core_data, e0=e0_data, e0_denominators=denoms, source_sha256=sources,
    note="Existing completed results only. No GPU jobs were launched."
),ensure_ascii=False,indent=2)+"\n")
print("Generated two completed-result tables and RESULTS_DATA.json")
