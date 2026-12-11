#!/usr/bin/env python3
"""Run every SCAP experiment and build one results PDF.

    1. pip install -r requirements.txt
    2. set OPENROUTER_API_KEY (see README_RUN.md)
    3. python run_all.py

Steps: unit tests -> offline experiments (tokens, ablation, break-even,
tamper, losslessness, speed) -> LLM reading-accuracy study on free
OpenRouter models -> analysis -> results/SCAP_results_<date>.pdf and
SCAP_results_<date>.zip (send both back).

The LLM step is resumable: if the provider's daily quota runs out, the
script stops cleanly and says so; run the same command again later (e.g.
tomorrow) and it continues where it stopped. Offline steps are skipped on
re-runs when their results already exist (use --redo-offline to force).
The API key is read from the environment only and is never printed or saved.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PY = sys.executable
# UTF-8 file I/O in every child process (Windows defaults to a legacy code page).
os.environ["PYTHONUTF8"] = "1"
FORMATS = 8          # 7 formats + scap_guided (see api_experiments.READ_FORMATS)
RUN_TAG = ""
T0 = time.time()         # set from --run-tag; keeps separate runs in separate files


def run_info_name():
    return f"run_info{'_' + RUN_TAG if RUN_TAG else ''}.json"


def mtag(m):
    t = m.replace("/", "_").replace(":", "-")
    return t + ("__" + RUN_TAG if RUN_TAG else "")
WORKLOADS = 3

# Soft preference when picking free models automatically (first match wins);
# anything else free, text-only and with a large enough context is a fallback.
PREFER = ["llama-3.3-70b", "deepseek-chat", "deepseek-v3", "qwen3", "qwen-2.5-72b",
          "gpt-oss", "mistral-small", "gemma-3-27b", "nemotron", "glm", "kimi"]
AVOID = ["vision", "-vl", "guard", "embed", "image", "audio", "tts", "coder", "math",
         "moderation", "ocr"]


def say(*a):
    print("[run_all]", *a, flush=True)


STEPS = ["tests", "offline experiments", "pick models", "LLM reading test",
         "analysis", "results PDF"]


def step(i):
    from rich.console import Console
    Console().rule(f"[bold]Step {i + 1}/{len(STEPS)}: {STEPS[i]}")


def sh(args, allow_fail=False, label=None):
    """Run a child process with a live spinner showing elapsed time and its
    latest output line; full output goes to results/log_steps.txt."""
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    name = label or " ".join(os.path.basename(x) for x in args[1:3])
    log = open(os.path.join(RES, "log_steps.txt"), "a", encoding="utf-8")
    log.write(f"\n### {' '.join(args[1:])}\n")
    tail = []
    with Progress(SpinnerColumn(), TextColumn("[bold]{task.fields[name]}"), TimeElapsedColumn(),
                  TextColumn("{task.description}"), transient=False) as prog:
        t = prog.add_task("", name=name, total=None)
        p = subprocess.Popen(args, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            log.write(line)
            line = line.strip()
            if line:
                tail = (tail + [line])[-15:]
                prog.update(t, description=line[:90])
        p.wait()
        ok = p.returncode == 0
        prog.update(t, description="[green]done" if ok else f"[red]failed (exit {p.returncode})")
    log.close()
    if not ok:
        print("\n".join(tail))
        if not allow_fail:
            sys.exit(f"step failed (exit {p.returncode}); full output in results/log_steps.txt")
    return p.returncode


def check_deps():
    missing = []
    for mod in ["tiktoken", "numpy", "scipy", "matplotlib", "pytest", "hypothesis", "rich"]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"Missing packages: {' '.join(missing)}\n"
                 f"Install with:  {PY} -m pip install -r requirements.txt")


def offline(a):
    if not a.redo_offline and os.path.exists(os.path.join(RES, "summary.json")) \
            and os.path.exists(os.path.join(RES, ".offline_done")):
        say("offline results exist; skipping (use --redo-offline to recompute)")
        return
    # tiktoken downloads its vocabularies into ./tokcache on first use.
    step(0)
    sh([PY, "-m", "pytest", "-q", "tests"], label="unit tests")
    step(1)
    sh([PY, "run_experiments.py", "--seeds", str(a.offline_seeds),
        "--tamper-trials", str(a.tamper_trials)], label="offline experiments (~3-5 min)")
    open(os.path.join(RES, ".offline_done"), "w").write(datetime.datetime.now().isoformat())


def pick_models(client, a, info):
    if a.models:
        return a.models, []
    free = client.list_models(free_only=True)
    say(f"{len(free)} free models listed by OpenRouter")
    ok = []
    for m in free:
        n = m["name"].lower()
        if m["context"] < a.min_context or any(x in n for x in AVOID):
            continue
        if m["input"] and "text" not in m["input"]:
            continue
        if m["output"] and m["output"] != ["text"]:
            continue
        ok.append(m)

    def rank(m):
        n = m["name"].lower()
        for i, p in enumerate(PREFER):
            if p in n:
                return (i, -m["context"])
        return (len(PREFER), -m["context"])
    ok.sort(key=rank)
    say("candidates:", ", ".join(m["name"] for m in ok[:12]) or "none")
    import providers
    chosen, tried = [], []
    vendors = set()
    for m in ok:
        if len(chosen) >= a.n_models:
            break
        vendor = m["name"].split("/")[0]
        if vendor in vendors:
            continue
        try:
            c = providers.make(f"openrouter:{m['name']}")
            ans = c.ask('Reply with the JSON string "ok" and nothing else.', max_tokens=2048)
            good = "ok" in ans.text.lower()
            tried.append(dict(model=m["name"], works=good, reply=ans.text[:40]))
            if good:
                chosen.append(m["name"])
                vendors.add(vendor)
                say(f"  using {m['name']} (context {m['context']:,})")
            else:
                say(f"  skip {m['name']}: odd reply {ans.text[:40]!r}")
        except providers.DailyLimitError:
            sys.exit("OpenRouter daily free-model limit already reached. Try again tomorrow.")
        except Exception as e:  # noqa: BLE001
            tried.append(dict(model=m["name"], works=False, error=str(e)[:120]))
            say(f"  skip {m['name']}: {str(e)[:120]}")
    if not chosen:
        sys.exit("No working free model found. Pass --models <id> explicitly "
                 "(see https://openrouter.ai/models?q=free).")
    return chosen, tried


def llm(a, run):
    import providers
    if not os.environ.get("OPENROUTER_API_KEY"):
        say("OPENROUTER_API_KEY is not set: skipping the LLM study (offline results only).")
        run["llm"] = "skipped: no OPENROUTER_API_KEY"
        return
    client = providers.make("openrouter:probe")
    info = {}
    try:
        k = client.key_info()
        info = {x: k.get(x) for x in ("is_free_tier", "limit", "limit_remaining", "usage",
                                      "free_model_daily_requests", "rate_limit") if x in k}
    except Exception as e:  # noqa: BLE001
        info = {"error": str(e)[:200]}
    say("key limits:", json.dumps(info))
    step(2)
    prev = {}
    if os.path.exists(os.path.join(RES, run_info_name())):
        try:
            prev = json.load(open(os.path.join(RES, run_info_name())))
        except ValueError:
            pass
    if not a.models and prev.get("models"):
        a.models = prev["models"]
        say("re-using the models of the previous run:", ", ".join(a.models))
    models, tried = pick_models(client, a, info)
    per_model = WORKLOADS * len(a.seeds) * a.questions * FORMATS * 2
    run.update(models=models, model_probe=tried, key_limits=info,
               questions_per_seed=a.questions, seeds=a.seeds,
               requests_planned_per_model=per_model, rpm_total=a.rpm)
    say(f"plan: {len(models)} model(s) x {per_model} requests "
        f"(3 workloads x {len(a.seeds)} seeds x {a.questions} questions x {FORMATS} formats x 2 conditions)")
    daily = (info.get("free_model_daily_requests") or {}) if isinstance(info, dict) else {}
    if isinstance(daily, dict) and daily.get("remaining") is not None:
        say(f"free-model requests left today: {daily['remaining']} of {daily.get('limit')}")
        if daily["remaining"] < per_model * len(models):
            say("this will take more than one day of quota; the run resumes when re-started.")
    json.dump(run, open(os.path.join(RES, run_info_name()), "w"), indent=1)

    step(3)
    attempt = 0
    while True:
        attempt += 1
        status = run_models(a, models, per_model)
        run["llm_status"] = status
        json.dump(run, open(os.path.join(RES, run_info_name()), "w"), indent=1)
        left = {m: remaining(m, a) for m in models}
        if all(v == 0 for v in left.values()):
            say("all LLM requests are complete.")
            run["llm_complete"] = True
            return
        if not a.until_done:
            say("not finished:", ", ".join(f"{m}: {v} left" for m, v in left.items()),
                "- run the same command again (or use --until-done).")
            return
        daily = any(v.startswith("stopped at daily") for v in status.values())
        wait = a.retry_minutes if daily else 2
        nxt = datetime.datetime.now() + datetime.timedelta(minutes=wait)
        say(f"pass {attempt}: " + ", ".join(f"{m}: {v} left" for m, v in left.items()))
        say(("daily limit reached" if daily else "some requests failed") +
            f"; waiting {wait} min, next try at {nxt:%Y-%m-%d %H:%M}. Leave this window open "
            "(Ctrl+C stops; running the command again resumes).")
        time.sleep(wait * 60)


def remaining(m, a):
    sys.path.insert(0, HERE)
    import api_experiments as A
    path = os.path.join(RES, f"reading_openrouter_{mtag(m)}.jsonl")
    have = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                have.add(json.loads(line)["id"])
            except ValueError:
                pass
    ids = [it["id"] for c in (False, True) for it in A.make_items(a.seeds, a.questions, numbered=c)]
    if not ids:
        return 0
    return sum(i not in have for i in ids)


def run_models(a, models, per_model):
    global T0
    T0 = time.time()
    procs = []
    rpm = max(1.0, a.rpm / len(models))
    for m in models:
        log = open(os.path.join(RES, f"log_openrouter_{mtag(m)}.txt"), "a")
        log.write(f"=== run started {datetime.datetime.now().isoformat(timespec='seconds')} ===\n")
        log.flush()
        args = [PY, "api_experiments.py", "read", "--provider", f"openrouter:{m}", "--both",
                "--seeds", *map(str, a.seeds), "--questions", str(a.questions),
                "--max-tokens", str(a.max_tokens), *(["--run-tag", RUN_TAG] if RUN_TAG else []),
                "--workers", "2", "--rpm", f"{rpm:.2f}"]
        say("start", m)
        procs.append((m, subprocess.Popen(args, cwd=HERE, stdout=log, stderr=subprocess.STDOUT), log))
    watch(procs, per_model, getattr(a, "max_minutes", 0))
    status = {}
    for m, p, log in procs:
        log.close()
        status[m] = "complete" if p.returncode == 0 else (
            "stopped at daily limit - run again later to resume" if p.returncode == 3 else
            f"exit {p.returncode}")
        say(m, "->", status[m])
    return status


def watch(procs, per_model, max_minutes=0):
    """Live progress bars: one per model plus a total, with accuracy so far."""
    from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn,
                               TextColumn, TimeElapsedColumn, TimeRemainingColumn)
    files = {m: os.path.join(RES, f"reading_openrouter_{mtag(m)}.jsonl")
             for m, _, _ in procs}
    logs = {m: os.path.join(RES, f"log_openrouter_{mtag(m)}.txt")
            for m, _, _ in procs}
    stats = {m: dict(n=0, pos=0, plain=[0, 0], num=[0, 0]) for m in files}

    def refresh(m):
        st = stats[m]
        if os.path.exists(files[m]):
            with open(files[m], encoding="utf-8") as f:
                f.seek(st["pos"])
                for line in f:
                    if not line.endswith("\n"):
                        break
                    st["pos"] += len(line.encode("utf-8"))
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    st["n"] += 1
                    c = st["num"] if r.get("numbered") else st["plain"]
                    c[0] += bool(r.get("correct"))
                    c[1] += 1
        errs, daily = 0, False
        if os.path.exists(logs[m]):
            with open(logs[m], encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("=== run started"):
                        errs, daily = 0, False
                    errs += line.startswith("error ")
                    daily |= line.startswith("DAILY LIMIT")
        return errs, daily

    def acc(c):
        return f"{100 * c[0] / c[1]:.0f}%" if c[1] else "-"

    cols = [TextColumn("[bold]{task.fields[name]:<44}"), BarColumn(bar_width=30),
            MofNCompleteColumn(), TaskProgressColumn(), TimeElapsedColumn(),
            TextColumn("eta"), TimeRemainingColumn(), TextColumn("{task.fields[info]}")]
    with Progress(*cols, refresh_per_second=2) as prog:
        tasks = {m: prog.add_task("", total=per_model, name=m[:44], info="") for m in files}
        total = prog.add_task("", total=per_model * len(files), name="TOTAL", info="")
        while True:
            running = any(p.poll() is None for _, p, _ in procs)
            if running and max_minutes and time.time() - T0 > max_minutes * 60:
                say(f"time limit of {max_minutes} min reached; stopping (answers so far are kept)")
                for _, p, _ in procs:
                    if p.poll() is None:
                        p.terminate()
                for _, p, _ in procs:
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        p.kill()
                running = False
            for m, p, _ in procs:
                errs, daily = refresh(m)
                st = stats[m]
                state = ("[red]daily limit - rerun later" if daily else
                         "[green]finished" if p.poll() == 0 else
                         f"[red]exit {p.poll()}" if p.poll() is not None else "")
                prog.update(tasks[m], completed=min(st["n"], per_model),
                            info=f"acc plain {acc(st['plain'])} | numbered {acc(st['num'])}"
                                 f" | errors {errs} {state}")
            prog.update(total, completed=sum(min(s["n"], per_model) for s in stats.values()))
            if not running:
                break
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", help="OpenRouter model ids (default: pick free ones)")
    ap.add_argument("--n-models", type=int, default=2, help="free models to pick automatically")
    ap.add_argument("--questions", type=int, default=8, help="questions per workload and seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rpm", type=float, default=16, help="total requests/minute (free limit is 20)")
    ap.add_argument("--min-context", type=int, default=32000)
    ap.add_argument("--offline-seeds", type=int, default=10)
    ap.add_argument("--tamper-trials", type=int, default=2000)
    ap.add_argument("--redo-offline", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="output-token limit per answer, same for every format (reasoning included)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop the LLM step after this many minutes (0 = no limit); re-run to resume")
    ap.add_argument("--run-tag", default="run2",
                    help="name of this run; results go to files ending in __<tag>")
    ap.add_argument("--until-done", action="store_true",
                    help="keep retrying (after daily-limit resets) until every request is done, "
                         "then build the PDF")
    ap.add_argument("--retry-minutes", type=float, default=60,
                    help="with --until-done: wait this long after a daily-limit stop")
    ap.add_argument("--report-only", action="store_true", help="only rebuild the PDF from results/")
    a = ap.parse_args()
    global RUN_TAG
    RUN_TAG = a.run_tag

    check_deps()
    os.makedirs(RES, exist_ok=True)
    run = {"started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "provider": "OpenRouter (free models)", "python": sys.version.split()[0],
           "platform": sys.platform}
    old = os.path.join(RES, run_info_name())
    if os.path.exists(old):
        try:
            prev = json.load(open(old))
            run["first_started"] = prev.get("first_started", prev.get("started"))
        except Exception:  # noqa: BLE001
            pass
    if not a.report_only:
        offline(a)
        if not a.skip_llm:
            llm(a, run)
    run["finished"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    json.dump(run, open(old, "w"), indent=1)

    step(4)
    only = []
    if run.get("models") or a.models:
        only = ["--models", *(run.get("models") or a.models)]
    sh([PY, "analyze_api.py", "--questions", str(a.questions), *only,
        *(["--run-tag", RUN_TAG] if RUN_TAG else [])], allow_fail=True,
       label="analysis")
    sh([PY, "make_tables.py"], allow_fail=True, label="paper tables")
    sh([PY, "make_figures.py"], allow_fail=True, label="paper figures")
    step(5)
    stamp = datetime.date.today().isoformat()
    pdf = os.path.join(RES, f"SCAP_results_{RUN_TAG + '_' if RUN_TAG else ''}{stamp}.pdf")
    sh([PY, "make_report.py", "--out", pdf, "--run-info", run_info_name()], allow_fail=True,
       label="results PDF")
    zpath = os.path.join(HERE, f"SCAP_results_{RUN_TAG + '_' if RUN_TAG else ''}{stamp}.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(RES):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, HERE))
    if run.get("llm_complete"):
        open(os.path.join(RES, f"ALL_DONE{'_' + RUN_TAG if RUN_TAG else ''}.txt"), "w").write(
            f"Finished {run['finished']}. Send {os.path.basename(pdf)} and {os.path.basename(zpath)}.\n")
    say("DONE" + ("" if run.get("llm_complete") or a.skip_llm or a.report_only
                  else " (LLM test not complete yet - this PDF is partial)"))
    say("results PDF :", pdf)
    say("results zip :", zpath)
    say("Send both files back. If a model stopped at the daily limit, run this again tomorrow.")


if __name__ == "__main__":
    main()
