"""Refresh the central Spatial comparison from completed rollouts on the frozen panel."""
import json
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
    "Robot Initial States": ("机器人初始姿态", 82.6),
}


def cell(successes, count, total):
    if not count:
        return "待测"
    if count < total:
        return f"{successes}/{count}（已测 {count}/{total}）"
    return f"{successes}/{total}（{100 * successes / total:.1f}%）"


def main():
    panel = json.loads((EVAL / "scenes.json").read_text())
    rows = []
    timestamps = []
    for category, (label, reference) in REFERENCES.items():
        scenes = [s for s in panel if s["suite"] == "libero_spatial" and s["category"] == category]
        if not scenes:
            raise ValueError(f"No Spatial variants for {category}")
        total = len(scenes)
        counts = []
        for model in MODELS:
            n = hits = 0
            for s in scenes:
                path = EVAL / model / s["suite"] / f"{s['task_index']}.json"
                if not path.is_file():
                    continue
                r = json.loads(path.read_text())
                if (r["model"] != model or r["task"] != s["task"] or r["category"] != category
                        or r["initial_state_sha256"] != s["initial_state_sha256"][0]
                        or type(r["success"]) is not bool):
                    raise ValueError(f"Result does not match panel: {path}")
                n += 1
                hits += int(r["success"])
                timestamps.append(datetime.fromisoformat(r["finished_utc"]))
            counts.append((hits, n))
        bn, official = counts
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
        "在 Spatial 的 2,402 个变体上测试。最后一列是与论文百分比的算术差。"
        "[原论文表 3](https://arxiv.org/html/2605.02757v1#S4.T3)",
        "",
        "LIBERO-Plus 官方榜列出了 π0 和 π0-FAST，π0.5 的这两项采用上表的同场实测作对照。"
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
