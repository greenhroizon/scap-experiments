"""Experiments that need the Anthropic API (NOT run by the authors yet).

0. List models:               python3 api_experiments.py models --provider gemini
1. Provider token counts:     python3 api_experiments.py count  --provider gemini:gemini-3.5-flash-lite
2. LLM reading accuracy:      python3 api_experiments.py read   --provider gemini:gemini-3.5-flash-lite \
                                   --questions 50 --seeds 0 1 2
3. Prompts only (no API):     python3 api_experiments.py prompts --out results/prompts.jsonl

Credentials come from environment variables only (see providers.py). Every API call costs
money; `read` with the defaults issues 3 workloads x 7 formats x
len(seeds) x questions requests.

Reading task: the model receives the format's specification, an encoded
transcript and one question of the form "In record k, what is the value of
field f?" It must answer with the value as compact JSON. Scoring is exact
match after JSON parsing (strings compared verbatim, numbers by value).
Questions (record, field) are sampled uniformly and shared by all formats.
Each item is labelled with how SCAP+alias carries the asked value
(`stratum`: literal, delta-elided, or alias) so accuracy can be reported
per stratum.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import scap
from formats import FORMATS
from run_experiments import spec as _base_spec

# Formats used in the reading study: the seven of the offline experiments plus
# `scap_guided`, which is SCAP (delta coding, no aliases) given a longer
# specification with a step-by-step lookup procedure and a worked example.
# Only SCAP received a revised specification; the paper says so.
READ_FORMATS = list(FORMATS) + ["scap_guided"]
HERE_SPECS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs")


def read_spec(fmt):
    if fmt == "scap_guided":
        return open(os.path.join(HERE_SPECS, "scap_guided.txt"), encoding="utf-8").read()
    return _base_spec(fmt)


def read_encode(fmt, msgs, wl):
    return encode("scap" if fmt == "scap_guided" else fmt, msgs, wl)
from run_experiments import spec, encode
from workloads import WORKLOADS

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = ("{spec}\n\n<transcript>\n{transcript}\n</transcript>\n\n"
          "Question: In record {k}, what is the value of the field \"{field}\"?\n"
          "Answer with only the value written as compact JSON (a JSON string in "
          "double quotes, a number, true, false, null, a list or an object).")
# Numbered condition: every record line is prefixed with "[k] " so that the
# question no longer requires the model to count lines; isolates decoding from
# locating the record. The prefix is explained in the prompt, not in the spec.
NUM_NOTE = ("Note: in the transcript below, each record's first line is prefixed with "
            "its record number in square brackets, e.g. \"[7] \". The prefix is not part "
            "of the format; ignore it when decoding.\n\n")


def number_lines(fmt, msgs, transcript):
    """Prefix the first line of every record with [k]. SCAP formats have one
    header line; json_pretty spans several lines per record."""
    lines = transcript.split("\n")
    if fmt == "json_pretty":
        out, k = [], 0
        for ln in lines:
            if ln.startswith("{"):
                k += 1
                ln = f"[{k}] " + ln
            out.append(ln)
        assert k == len(msgs)
        return "\n".join(out)
    off = len(lines) - len(msgs)
    assert off in (0, 1), (fmt, off)
    return "\n".join(lines[:off] + [f"[{i + 1}] {ln}" for i, ln in enumerate(lines[off:])])


def _stratum(enc_lines, k, field_idx, schema_keys):
    """How SCAP carries the asked field in record k: literal, delta, alias."""
    line = enc_lines[k]  # enc_lines[0] is the header
    if line.startswith("@"):
        return "literal"
    # split top-level fields cheaply by re-parsing
    body = line.split("|", 1)
    if len(body) == 1:
        return "delta"
    fields, cur, esc, depth, inq = [], "", False, 0, False
    for ch in body[1]:
        if esc:
            cur += ch; esc = False; continue
        if ch == "\\":
            cur += ch; esc = True; continue
        if ch == '"':
            inq = not inq
        if not inq and ch in "[{":
            depth += 1
        if not inq and ch in "]}":
            depth -= 1
        if ch == "|" and depth == 0 and not inq:
            fields.append(cur); cur = ""; continue
        cur += ch
    fields.append(cur)
    if field_idx >= len(fields) or fields[field_idx] == "":
        return "delta"
    return "alias" if fields[field_idx].startswith("~") else "literal"


def make_items(seeds, n_questions, rng_seed=99, numbered=False, formats=None):
    items = []
    for wl, gen in WORKLOADS.items():
        for s in seeds:
            msgs = gen(s)
            r = random.Random(f"{rng_seed}-{wl}-{s}")
            scap_lines = scap.encode_stream(msgs, aliases=True).split("\n")
            qs = []
            for _ in range(n_questions):
                k = r.randrange(len(msgs))
                field = r.choice(list(msgs[k]))
                qs.append((k, field))
            for fmt in (formats or READ_FORMATS):
                transcript = read_encode(fmt, msgs, wl)
                if numbered:
                    transcript = number_lines(fmt, msgs, transcript)
                for qi, (k, field) in enumerate(qs):
                    idx = list(msgs[k]).index(field)
                    items.append(dict(
                        id=f"{wl}-{s}-{qi}-{fmt}" + ("-num" if numbered else ""),
                        workload=wl, seed=s, format=fmt, numbered=numbered,
                        record=k + 1, field=field, gold=msgs[k][field],
                        stratum=_stratum(scap_lines, k + 1, idx, list(msgs[k])),
                        prompt=(NUM_NOTE if numbered else "") + PROMPT.format(spec=read_spec(fmt), transcript=transcript,
                                             k=k + 1, field=field)))
    return items


def _strip(answer: str) -> str:
    a = answer.strip()
    if "</think>" in a:          # some open models print their reasoning inline
        a = a.rsplit("</think>", 1)[1].strip()
    if a.startswith("```"):
        a = a.strip("`")
        a = a[a.find("\n") + 1:] if "\n" in a else a
    return a.strip()


def _eq(x, y):
    if type(x) is not type(y):
        return isinstance(x, (int, float)) and isinstance(y, (int, float)) \
            and not isinstance(x, bool) and not isinstance(y, bool) and x == y
    if isinstance(x, list):
        return len(x) == len(y) and all(map(_eq, x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_eq(x[k], y[k]) for k in x)
    return x == y


def score(answer: str, gold) -> bool:
    """Exact match after JSON parsing. Numbers compare by value (4200 == 4200.0),
    everything else must match in type and value."""
    try:
        return _eq(json.loads(_strip(answer)), gold)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "count", "read", "prompts"])
    ap.add_argument("--provider", default="gemini",
                    help="provider[:model], e.g. gemini:gemini-3.5-flash-lite, "
                         "anthropic:claude-opus-5-5, openai:gpt-4o-mini")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--questions", type=int, default=50)
    ap.add_argument("--formats", nargs="+", default=READ_FORMATS)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="output-token limit per answer (reasoning included); same for all formats")
    ap.add_argument("--run-tag", default="",
                    help="suffix for the results file, to keep separate runs apart (e.g. run2)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel requests for `read` (mind the provider's rate limits)")
    ap.add_argument("--rpm", type=float, default=0,
                    help="client-side cap on requests per minute for `read` (0 = none)")
    ap.add_argument("--numbered", action="store_true",
                    help="prefix each record with [k] (isolates decoding from line counting)")
    ap.add_argument("--both", action="store_true",
                    help="`read`: run the plain and the numbered condition, interleaved")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.cmd == "prompts":
        items = make_items(a.seeds, a.questions, numbered=a.numbered)
        with open(os.path.join(a.out, "prompts.jsonl"), "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(len(items), "prompts written")
        return

    import providers
    client = providers.make(a.provider)
    tag = f"{client.name}_{client.model}".replace("/", "_").replace(":", "-")
    if getattr(a, "run_tag", ""):
        tag += "__" + a.run_tag

    if a.cmd == "models":
        for m in client.list_models():
            print(m)
        return

    if a.cmd == "count":
        rows = []
        for wl, gen in WORKLOADS.items():
            for s in a.seeds:
                msgs = gen(s)
                for fmt in a.formats:
                    text = read_encode(fmt, msgs, wl)
                    for with_spec in (False, True):
                        content = (read_spec(fmt) + "\n\n" + text) if with_spec else text
                        n = client.count(content)
                        rows.append(dict(workload=wl, seed=s, format=fmt, spec=with_spec,
                                         provider=client.name, model=client.model,
                                         input_tokens=n))
                        print(wl, s, fmt, with_spec, n, flush=True)
        json.dump(rows, open(os.path.join(a.out, f"count_{tag}.json"), "w"), indent=1)
        return

    # read
    conds = [False, True] if a.both else [a.numbered]
    items = [it for c in conds for it in make_items(a.seeds, a.questions, numbered=c, formats=a.formats)
             if it["format"] in a.formats]
    # Question-major order: if a run stops early (daily quota), every finished
    # question already has all formats and both conditions, and all workloads
    # are covered evenly.
    wl_order = list(WORKLOADS)
    qidx = {}
    for it in items:
        qidx[it["id"]] = int(it["id"].split("-")[2])
    items.sort(key=lambda it: (qidx[it["id"]], it["seed"], wl_order.index(it["workload"]),
                               it["numbered"], a.formats.index(it["format"])))
    path = os.path.join(a.out, f"reading_{tag}.jsonl")
    done = set()
    if os.path.exists(path):
        # drop a half-written last line (e.g. the run was stopped mid-write)
        with open(path, "rb+") as f:
            data = f.read()
            if data and not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
        for l in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except ValueError:
                pass
    todo = [it for it in items if it["id"] not in done]

    import threading
    import time
    gate = threading.Lock()
    last = [0.0]

    stop = threading.Event()

    def run(it):
        if stop.is_set():
            return None
        if a.rpm:
            with gate:
                wait = last[0] + 60.0 / a.rpm - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last[0] = time.monotonic()
        if stop.is_set():
            return None
        try:
            ans = client.ask(it["prompt"], max_tokens=a.max_tokens)
        except providers.DailyLimitError as e:
            if not stop.is_set():
                print("DAILY LIMIT reached; stopping. Re-run later to resume.", str(e)[:200], flush=True)
            stop.set()
            return None
        except providers.ProviderError as e:
            print("error", it["id"], str(e)[:300], flush=True)
            return None
        rec = {k: v for k, v in it.items() if k != "prompt"}
        rec.update(answer=ans.text, correct=score(ans.text, it["gold"]),
                   input_tokens=ans.input_tokens, output_tokens=ans.output_tokens,
                   latency_s=round(ans.latency_s, 3), stop_reason=ans.stop,
                   provider=client.name, model=ans.model)
        return rec

    from concurrent.futures import ThreadPoolExecutor
    with open(path, "a") as f, ThreadPoolExecutor(max(1, a.workers)) as pool:
        for rec in pool.map(run, todo):
            if rec is None:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(rec["id"], rec["correct"], flush=True)
    have = set()
    for l in open(path, encoding="utf-8"):
        try:
            have.add(json.loads(l)["id"])
        except ValueError:
            pass
    left = sum(it["id"] not in have for it in items)
    print(f"remaining items for {tag}: {left}", flush=True)
    return 3 if stop.is_set() else 0

if __name__ == "__main__":
    sys.exit(main())
