"""Render a read-only Bouchet progress dashboard that refreshes from saved checkpoints."""

import argparse
import json
import re
import shlex
import subprocess
import time
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent / "artifacts/formal-eval"
REMOTE = r'''
set -eu
cd "$SCRATCH/$1"
job="$2"
run="artifacts/formal-eval/runs/$3"
job_details=$(squeue -h -j "$job" -o '%T|%M|%L|%R' 2>/dev/null | head -1)
printf '%s\n' "$job_details"
for condition in clean controlled; do
  find "$run/pairs/$condition" -name records.json -type f 2>/dev/null | wc -l
done
if [ -d "$run/failures" ]; then
  find "$run/failures" -name '*.json' -type f | wc -l
else
  echo 0
fi
if [ -f "$3.exit" ]; then cat "$3.exit"; else echo waiting; fi
if [ -f "$run/run-config.json" ]; then echo yes; else echo no; fi
'''
RERANK_REMOTE = r'''
set -eu
cd "$SCRATCH/$1"
job="$2"
run="artifacts/formal-eval/rerank/runs/$3"
job_details=$(squeue -h -j "$job" -o '%T|%M|%L|%R' 2>/dev/null | head -1)
accounting=$(sacct -j "$job" -n -P -o JobIDRaw,State,Elapsed,NodeList,ExitCode |
  awk -F'|' -v id="$job" '$1 == id {print $2 "|" $3 "|—|" $4 "|" $5; exit}')
if [ -n "$job_details" ]; then
  printf '%s|waiting\n' "$job_details"
elif [ -n "$accounting" ]; then
  printf '%s\n' "$accounting"
else
  printf 'UNKNOWN|—|—|—|waiting\n'
fi
for policy in original reranked; do
  for condition in clean controlled; do
    path="$run/$policy/pairs/$condition"
    if [ -d "$path" ]; then
      find "$path" -name records.json -type f | wc -l
    else
      echo 0
    fi
  done
done
for policy in original reranked; do
  path="$run/$policy/failures"
  if [ -d "$path" ]; then find "$path" -name '*.json' -type f | wc -l; else echo 0; fi
done
'''
RERANK_GROUPS = (
    ("original.clean", "原排序 · 干净语料"),
    ("original.controlled", "原排序 · 受控语料"),
    ("reranked.clean", "重排 · 干净语料"),
    ("reranked.controlled", "重排 · 受控语料"),
)


def stamp():
    return datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def query(args):
    invocation = shlex.join(["bash", "-s", "--", args.remote_dir, args.job_id, args.run_id])
    proc = subprocess.run(
        ["ssh", "-S", str(args.socket), "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
         args.remote, invocation], input=RERANK_REMOTE if args.rerank else REMOTE,
        text=True, capture_output=True, timeout=18,
    )
    if proc.returncode:
        raise OSError("Bouchet 连接暂不可用")
    lines = proc.stdout.splitlines()
    if args.rerank:
        if len(lines) != 7:
            raise OSError("Bouchet 重排状态输出不完整")
        state, elapsed, remaining, node, exit_code = lines[0].split("|")
        counts = [int(line) for line in lines[1:5]]
        failure_counts = [int(line) for line in lines[5:]]
        if any(not 0 <= count <= 300 for count in counts) or min(failure_counts) < 0:
            raise ValueError("Bouchet 检查点数量超出预期")
        group_counts = dict(zip((key for key, _ in RERANK_GROUPS), counts, strict=True))
        return dict(state=state, elapsed=elapsed, remaining=remaining, node=node, groups=group_counts,
                    failures=sum(failure_counts), exit=exit_code.partition(":")[0], captured=stamp())
    if len(lines) != 6:
        raise OSError("Bouchet 状态输出不完整")
    job = lines[0].split("|")
    state, elapsed, remaining, node = job if len(job) == 4 else ("离开队列", "—", "—", "—")
    clean, controlled, failures = (int(line) for line in lines[1:4])
    if not (0 <= clean <= 300 and 0 <= controlled <= 300 and failures >= 0):
        raise ValueError("Bouchet 检查点数量超出预期")
    return dict(state=state, elapsed=elapsed, remaining=remaining, node=node, clean=clean,
                controlled=controlled, failures=failures, exit=lines[4],
                started=lines[5] == "yes", captured=stamp())


def local_summary(run_id, rerank=False):
    directory = (ROOT / "rerank" if rerank else ROOT) / "runs" / run_id
    if (directory / "report.md").is_file() and (directory / "metrics.json").is_file():
        try:
            metrics = json.loads((directory / "metrics.json").read_text())
            if (metrics.get("records") == 2400 if rerank else metrics["checks"]["logical_record_count"] == 1200):
                return "报告已生成"
        except (OSError, KeyError, ValueError):
            pass
    records = (directory / "original/records.jsonl" if rerank else directory / "records.jsonl")
    if records.is_file():
        return "本地已有记录"
    return "等待同步"


def progress(state, name, key):
    count = state.get(key)
    if count is None:
        return f'<section class="condition"><div><strong>{name}</strong><b>待同步</b></div></section>'
    return f'''<section class="condition">
      <div><strong>{name}</strong><b>{count} / 300 <small>题</small></b></div>
      <progress max="300" value="{count}" aria-label="{name}已完成 {count} 题"></progress>
    </section>'''


def render(args, state, error):
    clean, controlled = state.get("clean"), state.get("controlled")
    done = clean + controlled if clean is not None and controlled is not None else None
    records = "—" if done is None else f"{2 * done:,}"
    summary = local_summary(args.run_id, args.rerank)
    title = "T015 证据重排运行进度" if args.rerank else "T006 运行进度"
    bars = progress(state, "干净语料", "clean") + progress(state, "受控语料", "controlled")
    if summary == "报告已生成":
        phase = "已完成"
    elif error:
        phase = "等待重新连接"
    elif state.get("exit") == "0":
        phase = "推理结束，离线验收中"
    elif state.get("exit", "waiting").isdigit():
        phase = f"推理退出，状态码 {state['exit']}"
    elif state.get("started") and not clean:
        phase = "干净语料索引与首题"
    elif clean == 300:
        phase = "受控语料索引与配对推理" if not controlled else "受控语料配对推理"
    elif clean:
        phase = "干净语料配对推理"
    else:
        phase = "等待模型或运行配置"
    if args.rerank:
        counts = state.get("groups", {})
        bars = "".join(progress(counts, label, key) for key, label in RERANK_GROUPS)
        done = sum(counts.values()) if counts else None
        records = "—" if done is None else f"{2 * done:,}"
        if summary != "报告已生成" and not error and state.get("state") in {"RUNNING", "PENDING"}:
            phase = "等待 GPU 分配" if state["state"] == "PENDING" else "加载模型并复用已核验候选"
            if state["state"] == "RUNNING":
                phase = next((label + "推理" for key, label in RERANK_GROUPS if 0 < counts.get(key, 0) < 300),
                             "等待下一组检查点" if done else phase)
    captured = state.get("captured", "—").replace("T", " ")
    feature = f'''<div class="warning" role="status">{escape(error)}。保留最后一次确认的数据。</div>''' if error else ""
    row = f'{records} / {"2,400" if args.rerank else "1,200"}'
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="45"><title>{title}</title>
<style>
:root{{color-scheme:light dark;--paper:light-dark(#f4f6f7,#13191d);--panel:light-dark(#fff,#1d252b);
--ink:light-dark(#172732,#edf4f7);--muted:light-dark(#52636c,#aab9c1);--line:light-dark(#d8e0e5,#364650);
--accent:light-dark(#006560,#6cd7bf);--track:light-dark(#e6edec,#33464a)}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}}
main{{width:min(850px,100% - 32px);margin:clamp(24px,6vw,72px) auto}}header{{margin-bottom:22px}}
h1{{font-size:clamp(1.7rem,4vw,2.4rem);letter-spacing:-.04em;margin:.15rem 0}}
p{{margin:.25rem 0}}.muted,small{{color:var(--muted)}}.phase{{color:var(--accent);font-weight:650}}
.card,.condition,.warning{{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:17px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin:15px 0}}
.card dt{{color:var(--muted);font-size:.88rem}}.card dd{{margin:3px 0 0;font-size:1.35rem;font-weight:700;font-variant-numeric:tabular-nums}}
.condition{{margin-top:10px}}.condition div,.footer{{display:flex;gap:10px;justify-content:space-between;flex-wrap:wrap}}
progress{{width:100%;height:12px;margin-top:12px;accent-color:var(--accent);border:0;border-radius:10px;overflow:hidden;background:var(--track)}}
progress::-webkit-progress-bar{{background:var(--track)}}progress::-webkit-progress-value{{background:var(--accent)}}
.footer{{margin:18px 0;color:var(--muted);font-size:.87rem}}.warning{{margin:12px 0}}
</style></head><body><main>
<header><p class="muted">{escape(args.run_id)} · Slurm {escape(args.job_id)} · RTX A5000</p>
<h1>{title}</h1><p class="phase">{escape(phase)}</p></header>
{feature}
<dl class="metrics">
<div class="card"><dt>已完成逻辑记录</dt><dd>{row}</dd></div>
<div class="card"><dt>作业已运行</dt><dd>{escape(state.get("elapsed","—"))}</dd></div>
<div class="card"><dt>分配剩余时间</dt><dd>{escape(state.get("remaining","—"))}</dd></div>
<div class="card"><dt>离线评分</dt><dd>{escape(summary)}</dd></div>
</dl>
{bars}
<div class="footer"><span>最近确认 {escape(captured)} · 每 45 秒刷新</span>
<span>归档运行异常 {state.get("failures","—")} · 节点 {escape(state.get("node","—"))}</span></div>
</main></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--remote-dir", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--rerank", action="store_true", help="Monitor four evidence-reranking groups")
    args = parser.parse_args()
    if (not re.fullmatch(r"[0-9]+", args.job_id)
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v)
                   for v in (args.run_id, args.remote_dir))):
        parser.error("invalid job, run ID or remote directory")
    path = ROOT / "monitor" / f"{args.run_id}-progress.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = path.with_suffix(".json")
    state = json.loads(saved.read_text()) if saved.is_file() else {}
    print(path, flush=True)
    for _ in range(320 if args.watch else 1):
        try:
            state = query(args)
            saved.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
            error = None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            error = str(exc) if isinstance(exc, OSError) else "暂时无法读取 Bouchet 状态"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(render(args, state, error), encoding="utf-8")
        tmp.replace(path)
        if not args.watch or local_summary(args.run_id, args.rerank) == "报告已生成":
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
