"""Save this review and append result events; never mutate an experiment."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

E = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
now = dt.datetime.now(dt.timezone.utc).isoformat()
manifest = {}
for name in ("IDEA_20261104.md", "IDEA_20261104_v2.md"):
    source = E / "docs" / name
    target = HERE / (name.removesuffix(".md") + ".snapshot.md")
    if not target.exists():
        shutil.copyfile(source, target)
    manifest[name] = {"snapshot": str(target.relative_to(E)), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
(HERE / "IDEA_SNAPSHOTS.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

result = json.loads((HERE / "E1_LATEST.json").read_text())
entries = []
for group, batch in (("cmdchan_e1", "h20_cmdchan_dev_20261103"), ("craft_e1", "h20_craft_dev_20261101")):
    data = result[group]
    stats = data["paired_stats"]
    baseline = data["names"][0]
    for name in data["names"]:
        entries.append({
            "evaluation_id": name,
            "name": name + " review snapshot",
            "status": data["status"],
            "seed": "train42; E1 noise rep0",
            "eval_machine": "H20-4",
            "eval_batch": batch,
            "data_change": "Frozen existing model; no training or protocol change",
            "train_machine_batch": "H20-4 cmdchan" if group == "cmdchan_e1" and "fm42" not in name else "A100-3 existing checkpoint",
            "eval_set_n": f"screen2 ep20..39; common {stats['n']}/160",
            "whole": {"successes": stats["successes"][name], "n": stats["n"], "baseline": baseline,
                      "baseline_successes": stats["successes"][baseline],
                      "delta_pp": 100 * stats["delta_vs_first"][name],
                      "delta_ci95_pp": [100 * x for x in stats["delta_ci95"][name]],
                      "wins_losses": stats["wins_losses"][name]},
            "verdict": "Same-batch paired complete scenes only; current recipe behavior, not architecture causality. " + ("COMPLETE" if data["status"] == "COMPLETE" else "PARTIAL; do not extrapolate to160"),
            "sources": [str(HERE / "E1_LATEST.json"), str(HERE / "REVIEW.md")],
            "observed_utc": result["utc"],
        })
(HERE / "LEDGER_ENTRIES.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n")
subprocess.run(["python3", str(E / "eval/results_ledger_20261030.py"), "append", "--input", str(HERE / "LEDGER_ENTRIES.json")], check=True)

marker = "<!-- gpt-idea-v2-review-20261104 -->"
note = f"""\n\n### 2026-11-04 GPT：最新 idea 复核，保留简单瓶颈主线
{marker}

- 复核时刻 UTC `{now}`；全文 `validation/idea_review_20261104/REVIEW.md`，含原文文献核对、代码机制核对和 idea 快照。
- 支持继续32+32 query、FM-only候选，完成已批准s43、E1和变体联合执行。A–D/M1–M5不变成新工作矩阵，不为归因问题停止探索。
- E0：control4000 对本批FM，arm78→97/98，push60→94/180，remaining25→50/118；object99→95/102，step643→628/658。剩余动作+25中+20来自release→close；直接夹爪轨迹证明原release/新close两命令同时正确20/20，排除始终夹紧。
- 最新E1(03:29:46Z)：cmdchan已完成，FM96、channel100、shared94，各160。CRAFT共同104场，本批FM58、control63、full9000为21，仍PARTIAL。Claude11:40的63对60使用的是另一批cmddev FM；此处沿用craftdev本批FM，不能混成同一基线。
- 新发现：历史“FM42”实际还有check辅助训练（ck_queries4，nce/progress/done权重各.1，旧日志ck_nce非零）；瓶颈fm_only没有。还有S1后重置优化器和两段LR日程，故文档“只差结构和峰值LR”应改为“简化瓶颈配方比较”。这不新增训练门槛，LR对照仍按用户意见暂缓。
- 2.5%是近似分岔窗口估计，不是全部语言监督占比；state不看文字不保证模型必听命令；当前cmdchan失败不证明所有旁路不可行。full是本项目CRAFT步骤适配版，不能称原CRAFT被否定。
- 原文CRAFT已含双query/KV通路；LangForce也有无LLR和query-only正结果。创新应围绕我们的细粒度命令问题、配对监督、跟随/保持边界，不把已有query结构重新命名为原创。
- 最新资源授权以 `claude-e1-h20-20261104` 为准：s43准备使用H20-4空闲0/1/3/4四卡、fsdp4/batch64；20步通过自动正式训练，既有E1/AUX03不动。实际启动状态由单独记录报告，不在此提前声称已开训。
"""
with (E / "validation/g4_weekend_monitor/progress.lock").open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for path in (E / "docs/G4_PROGRESS.md", E / "docs/RESEARCH_DECISIONS_20261026.md"):
        if marker not in path.read_text():
            with path.open("a") as f:
                f.write(note)
print(json.dumps({"status": "RECORDED", "entries": len(entries), "review": str(HERE / "REVIEW.md")}, ensure_ascii=False))
