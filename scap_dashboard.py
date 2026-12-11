#!/usr/bin/env python3
"""SCAP live demo dashboard (terminal).

    python3 scap_dashboard.py                         # offline parts only
    GEMINI_API_KEY=... python3 scap_dashboard.py --llm gemini:gemini-3.5-flash-lite
    python3 scap_dashboard.py --llm openrouter:meta-llama/llama-3.3-70b-instruct:free gemini \
        --workload incident --questions 12

Panels, all updating live:
  * Providers  - which API keys are present (values are never shown) and models in use
  * Wire       - each record as compact JSON and as the SCAP line actually sent
  * Tokens     - cumulative tokens per format (o200k_base), saving vs compact JSON,
                 and the break-even point including each format's specification
  * Integrity  - auth-tag verification of every line plus a live tamper test
                 (substitution, replay, reorder, forged append, truncation)
  * LLM reading - each model answers "what is field f of record k?" from the encoded
                 transcript; accuracy, latency and input tokens per format

LLM answers are appended to results/dashboard_<time>.jsonl. Keys are read from
environment variables only (see providers.py) and are never printed or saved.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from collections import defaultdict

from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import providers
import scap
import tokenizers_local as tk
from api_experiments import PROMPT, score, _stratum
from formats import FORMATS, AUTH_KEY
from run_experiments import spec, encode, _mutate, _same
from workloads import WORKLOADS, DOMAINS

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = "o200k_base"
SHOW = ["json_pretty", "json_compact", "natural_language", "aacp_style", "accp_style",
        "scap", "scap_alias"]
LABEL = {"json_pretty": "JSON pretty", "json_compact": "JSON compact",
         "natural_language": "NL template", "aacp_style": "AACP-style*",
         "accp_style": "ACCP-style*", "scap": "SCAP", "scap_alias": "SCAP+alias"}


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.wire = []                       # (json, scap) pairs
        self.n = 0
        self.cum = {f: 0 for f in SHOW}
        self.spec = {f: tk.count(spec(f), TOK) for f in SHOW}
        self.breakeven = None
        self.verified = 0
        self.tamper = defaultdict(lambda: [0, 0])   # kind -> [trials, rejected]
        self.llm = defaultdict(lambda: dict(asked=0, correct=0, lat=0.0, tin=0, err=0))
        self.last_qa = []
        self.status = "starting"
        self.done_encoding = False
        self.done_llm = False


def encode_loop(st: State, msgs, wl, delay):
    enc = {f: None for f in SHOW}
    auth_enc = scap.Encoder(aliases=True, auth_key=AUTH_KEY)
    auth_dec = scap.Decoder(auth_key=AUTH_KEY)
    auth_dec.feed(auth_enc.header())
    for i in range(1, len(msgs) + 1):
        prefix = msgs[:i]
        line = auth_enc.encode(msgs[i - 1])
        ok = auth_dec.feed(line) is not None
        costs = {f: tk.count(encode(f, prefix, wl), TOK) for f in SHOW}
        sc = encode("scap", prefix, wl).split("\n")[-1]
        with st.lock:
            st.n = i
            st.cum = costs
            st.verified += ok
            st.wire.append((json.dumps(msgs[i - 1], separators=(",", ":")), sc))
            st.wire = st.wire[-9:]
            a = costs["scap"] + st.spec["scap"]
            b = costs["json_compact"] + st.spec["json_compact"]
            if a <= b and st.breakeven is None:
                st.breakeven = i
            elif a > b:
                st.breakeven = None
            st.status = f"encoding record {i}/{len(msgs)}"
        time.sleep(delay)
    st.done_encoding = True


def tamper_loop(st: State, msgs, trials):
    lines = scap.encode_stream(msgs, aliases=True, auth_key=AUTH_KEY).split("\n")
    r = random.Random(1)
    kinds = ["substitute", "replay", "reorder", "drop_middle", "forge_append", "truncate_tail"]
    for t in range(trials):
        k = kinds[t % len(kinds)]
        L = _mutate(lines, k, r)
        try:
            scap.decode_stream("\n".join(L), auth_key=AUTH_KEY)
            rej = 0
        except scap.SCAPError:
            rej = 1
        with st.lock:
            st.tamper[k][0] += 1
            st.tamper[k][1] += rej
        time.sleep(0.01)


def llm_loop(st: State, msgs, wl, seed, specs, formats, nq, out_path):
    clients = []
    for sp in specs:
        try:
            clients.append(providers.make(sp))
        except providers.ProviderError as e:
            with st.lock:
                st.last_qa.append(f"[red]{sp}: {e}[/red]")
    r = random.Random(f"dash-{wl}-{seed}")
    qs = [(k, r.choice(list(msgs[k]))) for k in (r.randrange(len(msgs)) for _ in range(nq))]
    scap_lines = scap.encode_stream(msgs, aliases=True).split("\n")
    transcripts = {f: encode(f, msgs, wl) for f in formats}
    with open(out_path, "a") as fh:
        for qi, (k, field) in enumerate(qs):
            gold = msgs[k][field]
            strat = _stratum(scap_lines, k + 1, list(msgs[k]).index(field), list(msgs[k]))
            for c in clients:
                for f in formats:
                    prompt = PROMPT.format(spec=spec(f), transcript=transcripts[f], k=k + 1,
                                           field=field)
                    key = (f"{c.name}:{c.model}", f)
                    try:
                        a = c.ask(prompt)
                    except Exception as e:  # keep the demo running
                        with st.lock:
                            st.llm[key]["err"] += 1
                            st.last_qa = (st.last_qa + [f"[red]{key[0]} {f}: {str(e)[:80]}[/red]"])[-4:]
                        continue
                    ok = score(a.text, gold)
                    with st.lock:
                        d = st.llm[key]
                        d["asked"] += 1
                        d["correct"] += ok
                        d["lat"] += a.latency_s
                        d["tin"] += a.input_tokens or 0
                        mark = "[green]OK[/green]" if ok else "[red]WRONG[/red]"
                        st.last_qa = (st.last_qa + [
                            f"{mark} {c.model} | {LABEL[f]} | rec {k + 1}.{field} ({strat}) "
                            f"gold={json.dumps(gold)[:30]} got={a.text.strip()[:30]!r}"])[-4:]
                    fh.write(json.dumps(dict(workload=wl, seed=seed, q=qi, record=k + 1,
                                             field=field, stratum=strat, format=f,
                                             provider=c.name, model=a.model, gold=gold,
                                             answer=a.text, correct=ok,
                                             input_tokens=a.input_tokens,
                                             output_tokens=a.output_tokens,
                                             latency_s=round(a.latency_s, 3)),
                                        ensure_ascii=False) + "\n")
                    fh.flush()
    st.done_llm = True


def bar(frac, width=22):
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return "█" * full + "░" * (width - full)


def render(st: State, args, specs):
    with st.lock:
        # providers
        pt = Table.grid(padding=(0, 2))
        det = providers.detected()
        envs = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
        for p, ok in det.items():
            used = [s for s in specs if s.split(":")[0] == p]
            pt.add_row(f"[bold]{p}[/bold]", "[green]key set[/green]" if ok else "[dim]no key[/dim]",
                       f"[dim]{envs[p]}[/dim]", ", ".join(used) or "[dim]-[/dim]")
        prov = Panel(pt, title="Providers (key values never shown)", border_style="cyan")

        # wire
        wt = Table(show_header=True, header_style="bold", expand=True, box=None)
        wt.add_column("compact JSON", ratio=3, overflow="ellipsis", no_wrap=True)
        wt.add_column("SCAP line sent", ratio=2, overflow="ellipsis", no_wrap=True, style="green")
        for j, s in st.wire:
            wt.add_row(j, s)
        wire = Panel(wt, title=f"Wire - {args.workload} seed {args.seed} - {st.status}",
                     border_style="blue")

        # tokens
        tt = Table(expand=True, box=None)
        for h in ["format", "tokens", "+spec", "saved vs JSON", ""]:
            tt.add_column(h, justify="right" if h not in ("format", "") else "left")
        base = st.cum["json_compact"] or 1
        mx = max(st.cum.values()) or 1
        for f in SHOW:
            v = st.cum[f]
            pct = 100 * (1 - v / base)
            col = "green" if pct > 0 else ("white" if pct == 0 else "red")
            tt.add_row(LABEL[f], f"{v:,}", f"{v + st.spec[f]:,}", f"[{col}]{pct:+.1f}%[/{col}]",
                       f"[{col}]{bar(v / mx)}[/{col}]")
        be = (f"SCAP (+{st.spec['scap']}-token spec) cheaper than compact JSON since record "
              f"{st.breakeven}" if st.breakeven else
              f"SCAP not yet below compact JSON (spec costs {st.spec['scap']} tokens)")
        tok = Panel(Group(tt, Text(be, style="bold")),
                    title=f"Tokens ({TOK}) after {st.n} records   *style-of re-implementations",
                    border_style="magenta")

        # integrity
        it = Table(expand=True, box=None)
        it.add_column("attack"); it.add_column("trials", justify="right")
        it.add_column("rejected", justify="right")
        for k, (n, rej) in st.tamper.items():
            rate = 100 * rej / n if n else 0
            col = "green" if rate == 100 else ("red" if rate == 0 else "yellow")
            it.add_row(k, str(n), f"[{col}]{rate:.0f}%[/{col}]")
        integ = Panel(Group(Text(f"24-bit tag verified on {st.verified} live lines"), it,
                            Text("Truncation is not detectable without an end marker.",
                                 style="dim")),
                      title="Integrity (HMAC-SHA256/24 + counter)", border_style="yellow")

        # llm
        lt = Table(expand=True, box=None)
        for h in ["model", "format", "asked", "acc", "avg s", "in tok/q", "err"]:
            lt.add_column(h, justify="left" if h in ("model", "format") else "right")
        for (m, f), d in sorted(st.llm.items()):
            acc = 100 * d["correct"] / d["asked"] if d["asked"] else 0
            lt.add_row(m, LABEL[f], str(d["asked"]), f"{acc:.0f}%",
                       f"{d['lat'] / d['asked']:.1f}" if d["asked"] else "-",
                       f"{d['tin'] // d['asked']:,}" if d["asked"] else "-", str(d["err"]))
        llm_title = ("LLM reading accuracy (live)" if specs else
                     "LLM reading accuracy - no --llm given (offline demo)")
        llm = Panel(Group(lt, *[Text.from_markup(x) for x in st.last_qa]), title=llm_title,
                    border_style="green")

    lay = Layout()
    lay.split_column(Layout(prov, size=6), Layout(name="mid", ratio=3), Layout(llm, ratio=2))
    lay["mid"].split_row(Layout(name="l", ratio=3), Layout(integ, ratio=2))
    lay["mid"]["l"].split_column(Layout(wire), Layout(tok))
    return lay


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=list(WORKLOADS), default="payroll")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--records", type=int, default=60, help="records to stream (0 = all)")
    ap.add_argument("--delay", type=float, default=0.08, help="seconds between records")
    ap.add_argument("--llm", nargs="*", default=None,
                    help="provider[:model] list; default: every provider whose key is set")
    ap.add_argument("--formats", nargs="+", default=["json_compact", "scap", "scap_alias"])
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--tamper-trials", type=int, default=300)
    ap.add_argument("--once", action="store_true", help="print one final frame and exit")
    a = ap.parse_args()

    specs = a.llm if a.llm is not None else [p for p, ok in providers.detected().items() if ok]
    msgs = WORKLOADS[a.workload](a.seed)
    if a.records:
        msgs = msgs[: a.records]
    st = State()
    out = os.path.join(HERE, "results", f"dashboard_{time.strftime('%Y%m%dT%H%M%S')}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    threads = [threading.Thread(target=encode_loop, args=(st, msgs, a.workload, a.delay), daemon=True),
               threading.Thread(target=tamper_loop, args=(st, msgs, a.tamper_trials), daemon=True)]
    if specs:
        threads.append(threading.Thread(target=llm_loop, args=(st, msgs, a.workload, a.seed, specs,
                                                               a.formats, a.questions, out), daemon=True))
    else:
        st.done_llm = True
    for t in threads:
        t.start()
    if a.once:
        for t in threads:
            t.join()
        from rich.console import Console
        Console(width=160, height=48).print(render(st, a, specs))
        return
    with Live(render(st, a, specs), refresh_per_second=6, screen=True) as live:
        try:
            while any(t.is_alive() for t in threads):
                live.update(render(st, a, specs))
                time.sleep(0.15)
            live.update(render(st, a, specs))
            time.sleep(2)
        except KeyboardInterrupt:
            pass
    if specs:
        print("LLM answers saved to", out)


if __name__ == "__main__":
    main()
