"""Refresh the central Spatial comparison from completed rollouts on the frozen panel."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

RUN = Path(__file__).resolve().parent
FORE = RUN.parents[2]
EVAL = RUN / "eval_plus"
REPORT = FORE / "log" / "LIBERO_PLUS_SPATIAL_COMPARE.md"
MODELS = ("bottleneck", "official")
REFERENCES = {
    "Background Textures": ("背景纹理", 95.7),
    "Camera Viewpoints": ("相机视角", 79.3),
    "Language Instructions": ("指令措辞", 90.0),
    "Light Conditions": ("光照", 94.5),
    "Objects Layout": ("物体布局", 97.9),
    "Robot Initial States": ("机器人初始姿态", 82.6),
    "Sensor Noise": ("传感器噪声", 91.2),
}


def cell(successes, count, total):
    if not count:
        return "待测"
    if count < total:
        return f"{successes}/{count}（已测 {count}/{total}）"
    return f"{successes}/{total}（{100 * successes / total:.1f}%）"


def main():
    panel = json.loads((EVAL / "scenes.json").read_text())
    scenes = {s["task_index"]: s for s in panel if s["suite"] == "libero_spatial"}
    totals = Counter(s["category"] for s in scenes.values())
    if len(scenes) != 2402 or set(totals) != set(REFERENCES):
        raise ValueError("Unexpected Spatial panel")

    def read_rollout(path):
        record = json.loads(path.read_text())
        scene = scenes[int(path.stem)]
        if (record["model"] != path.parent.parent.name or record["suite"] != scene["suite"]
                or record["task_index"] != scene["task_index"] or record["task"] != scene["task"]
                or record["category"] != scene["category"]
                or record["initial_state_sha256"] != scene["initial_state_sha256"][0]
                or type(record["success"]) is not bool):
            raise ValueError(f"Result does not match panel: {path}")
        return record

    successes = Counter()
    measured = Counter()
    timestamps = []
    paired_settings = {}
    for model in MODELS:
        paths = (EVAL / model / "libero_spatial").glob("[0-9]*.json")
        with ThreadPoolExecutor(max_workers=12) as pool:
            for r in pool.map(read_rollout, paths):
                for group in (r["category"], "total"):
                    measured[model, group] += 1
                    successes[model, group] += int(r["success"])
                timestamps.append(datetime.fromisoformat(r["finished_utc"]))
                settings = (r["reset_seed"], r["noise_seed"], r["renderer"], r["replan_steps"])
                if paired_settings.setdefault(r["task_index"], settings) != settings:
                    raise ValueError(f"Unpaired rollout settings on task {r['task_index']}")

    rows = []
    totals["total"] = len(scenes)
    for category, (label, reference) in {**REFERENCES, "total": ("Spatial 全部", 89.8)}.items():
        total = totals[category]
        bn, official = [(successes[model, category], measured[model, category]) for model in MODELS]
        diff = f"{100 * (bn[0] - official[0]) / total:+.1f}" if bn[1] == official[1] == total else "待两组跑满"
        paper_diff = f"{100 * bn[0] / total - reference:+.1f}" if bn[1] == total else "待双路跑满"
        rows.append(f"| {label} | {total} | {cell(*bn, total)} | {cell(*official, total)} | {diff} | {reference:.1f}% | {paper_diff} |")

    latest = max(timestamps).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M") if timestamps else "待测"
    header = "# LIBERO-Plus Spatial 官方权重对照"
    lines = [
        header, "",
        f"表内最近一场完成于北京时间 {latest}。每个变体使用一个固定初态，每个模型各测一次。",
        "",
        "| Spatial 扰动 | 计划场次 | 双路 | 官方 π0.5 同场实测 | 双路减官方（pp） | 论文 π0.5 | 双路减论文（pp） |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows, "",
        "同场实测使用 A100-3、相同的 Plus 指令、初始状态和噪声种子，每 5 个动作重新调用策略。"
        "双路使用标准 LIBERO 训练 30,000 步的 checkpoint，官方列使用 OpenPI 发布的 π0.5 LIBERO 权重。"
        "两者均零样本评测 Plus。[本轮评测登记](../v2/runs/20261116_pi05_libero_bottleneck/eval_plus/REGISTRATION.json)",
        "",
        "论文参照取《Seeing Realism from Simulation》表 3 的 π0.5「Ori.」列。作者用原始 LIBERO 数据微调 30,000 步，"
        "在 Spatial 的 2,402 个变体上测试。双路总计按场次汇总，论文总计取原表报告的 89.8%。最后一列是与论文百分比的算术差。"
        "[原论文表 3](https://arxiv.org/html/2605.02757v1#S4.T3)",
        "",
        "《ELAN4D》表 1 另报 π0.5 在 Spatial、Object、Goal、Long 四套件的成功率依次为 "
        "79.9%、87.8%、69.0%、64.9%。Spatial 的 79.9% 和上表 89.8% 来自两篇独立论文。"
        "[ELAN4D 表 1](https://arxiv.org/html/2605.30484v1#S4.T1) · [本机分套件汇总](LIBERO_PLUS_RESULTS.md)",
        "",
        "完整四套件共 10,030 个变体。《Do World Action Models Generalize Better than VLAs?》"
        "表 4 用官方公开 JAX π0.5 权重测得全套件成功率 85.7%。"
        "[原论文表 4](https://arxiv.org/html/2603.22078v5#S3.T4)",
        "",
        "LIBERO-Plus 官方榜给出 π0 的全套件成绩 53.6%、π0-FAST 的成绩 61.6%。榜上未列 π0.5。"
        "[LIBERO-Plus 官方榜](https://github.com/sylvestf/LIBERO-plus#-libero-plus-benchmark-leaderboard)",
        "",
    ]
    report = "\n".join(lines)
    if REPORT.exists():
        previous = REPORT.read_text()
        if previous == report:
            return
        if not previous.startswith(header + "\n"):
            raise ValueError(f"Unrecognized report already exists: {REPORT}")
    with NamedTemporaryFile("w", encoding="utf-8", dir=REPORT.parent, delete=False) as out:
        out.write(report)
    temporary = Path(out.name)
    temporary.chmod(0o644)
    temporary.replace(REPORT)


if __name__ == "__main__":
    main()
