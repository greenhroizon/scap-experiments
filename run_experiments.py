"""Run every offline experiment in the paper and write results/*.json.

Usage: python3 run_experiments.py [--seeds 10] [--out results]

Offline = needs no API key: token counts with local tiktoken encodings,
bytes, round-trip losslessness, break-even, ablations, tamper/replay
detection, forgery trials and encode/decode speed. The Anthropic token
counts and the LLM reading-accuracy study are in api_experiments.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import sys
import time

import numpy as np
from scipy import stats

import scap
import tokenizers_local as tk
from formats import FORMATS, ABLATIONS, AUTH_KEY
from workloads import WORKLOADS, DOMAINS

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_FILE = {"json_pretty": "json_pretty", "json_compact": "json_compact",
             "natural_language": "natural_language", "aacp_style": "aacp_style",
             "accp_style": "accp_style", "scap": "scap", "scap_alias": "scap"}


def spec(fmt):
    return open(os.path.join(HERE, "specs", SPEC_FILE[fmt] + ".txt")).read()


def ci95(xs):
    xs = list(xs)
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return dict(mean=m, lo=m, hi=m, sd=0.0, n=n)
    sd = statistics.stdev(xs)
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return dict(mean=m, lo=m - h, hi=m + h, sd=sd, n=n)


def encode(fmt, msgs, wl):
    return FORMATS[fmt](msgs, domain=DOMAINS[wl])


# ----------------------------------------------------------------- tokens

def exp_tokens(seeds):
    rows = []
    for wl, gen in WORKLOADS.items():
        for s in seeds:
            msgs = gen(s)
            for fmt in FORMATS:
                text = encode(fmt, msgs, wl)
                r = dict(workload=wl, seed=s, format=fmt, n_msgs=len(msgs),
                         bytes=len(text.encode("utf-8")),
                         spec_bytes=len(spec(fmt).encode("utf-8")))
                for t in tk.TOKENIZERS:
                    r[f"tok_{t}"] = tk.count(text, t)
                    r[f"spec_{t}"] = tk.count(spec(fmt), t)
                rows.append(r)
    return rows


def exp_ablation(seeds):
    rows = []
    for wl, gen in WORKLOADS.items():
        for s in seeds:
            msgs = gen(s)
            for name, opts in ABLATIONS.items():
                text = scap.encode_stream(msgs, **opts)
                r = dict(workload=wl, seed=s, config=name, bytes=len(text.encode()))
                for t in tk.TOKENIZERS:
                    r[f"tok_{t}"] = tk.count(text, t)
                rows.append(r)
    return rows


# ----------------------------------------------------------------- break-even

def _prefix_costs(fmt, msgs, wl, tok, with_spec):
    """Cumulative token cost of the first n records, n = 1..N."""
    sp = tk.count(spec(fmt), tok) if with_spec else 0
    if fmt.startswith("scap"):
        lines = encode(fmt, msgs, wl).split("\n")
        return [tk.count("\n".join(lines[: n + 1]), tok) + sp for n in range(1, len(lines))]
    return [tk.count(encode(fmt, msgs[:n], wl), tok) + sp for n in range(1, len(msgs) + 1)]


def break_even(a, b):
    """Smallest n (1-based) such that a[m] <= b[m] for all m >= n; None if
    a never stays at or below b."""
    n = None
    for i in range(len(a) - 1, -1, -1):
        if a[i] <= b[i]:
            n = i + 1
        else:
            break
    return n


def exp_breakeven(seeds, tok="o200k_base"):
    rows, curves = [], {}
    for wl, gen in WORKLOADS.items():
        for s in seeds:
            msgs = gen(s)
            for with_spec in (True, False):
                c = {f: _prefix_costs(f, msgs, wl, tok, with_spec)
                     for f in ["scap", "scap_alias", "json_compact", "json_pretty",
                               "aacp_style", "accp_style"]}
                for f in ["scap", "scap_alias"]:
                    for base in ["json_compact", "json_pretty", "aacp_style", "accp_style"]:
                        rows.append(dict(workload=wl, seed=s, spec=with_spec, format=f,
                                         baseline=base, n_msgs=len(msgs),
                                         break_even=break_even(c[f], c[base])))
                if s == seeds[0] and with_spec:
                    curves[wl] = c
    return rows, curves


# ----------------------------------------------------------------- losslessness

def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is float:
        return (math.isnan(a) and math.isnan(b)) or (
            a == b and math.copysign(1, a) == math.copysign(1, b))
    if type(a) is list:
        return len(a) == len(b) and all(map(_same, a, b))
    if type(a) is dict:
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    return a == b


ADV = ["", "T", "F", "N", "~0", "~12", "!nan", "1", "-1", "1.0", "a|b", "a\nb", "a\rb",
       "\\", "#abcdef", "[x]", "{k:v}", "@0:x", "\"q\"", "x,y", "x:y", "x]y", "x}y",
       "naïve", "日本語", " ", "\x00", "  spaced  ", "longer repeated value"]


def _rand_value(r, depth=0):
    k = r.randrange(10 if depth < 3 else 7)
    if k == 0: return None
    if k == 1: return r.random() < 0.5
    if k == 2: return r.choice([0, -1, 7, 2 ** 70, -(2 ** 65), r.randint(-10 ** 6, 10 ** 6)])
    if k == 3: return r.choice([0.0, -0.0, 1.5, 1e-300, 1e300, math.inf, -math.inf,
                                math.nan, r.uniform(-1e6, 1e6)])
    if k in (4, 5, 6):
        if r.random() < 0.5:
            return r.choice(ADV)
        return "".join(chr(r.choice([r.randint(32, 126), r.randint(0, 0x2FFF)]))
                       for _ in range(r.randint(0, 12)))
    if k in (7, 8): return [_rand_value(r, depth + 1) for _ in range(r.randint(0, 4))]
    return {r.choice(ADV + ["a", "b", "c"]): _rand_value(r, depth + 1)
            for _ in range(r.randint(0, 4))}


def _rand_stream(r):
    pool = []
    for _ in range(r.randint(1, 5)):
        keys = r.sample(["a", "b", "c", "d", "", "x|y", "k:1", "id"], r.randint(0, 5))
        pool.append({k: _rand_value(r) for k in keys})
    out = []
    for _ in range(r.randint(1, 30)):
        m = dict(r.choice(pool))
        for k in m:
            if r.random() < 0.3:
                m[k] = _rand_value(r)
        out.append(m)
    return out


def _clean_strings(v):
    """Drop lone surrogates (not valid Unicode text, cannot be UTF-8 encoded)."""
    if isinstance(v, str):
        return v.encode("utf-8", "replace").decode("utf-8")
    if isinstance(v, list):
        return [_clean_strings(x) for x in v]
    if isinstance(v, dict):
        return {_clean_strings(k): _clean_strings(x) for k, x in v.items()}
    return v


def exp_lossless(seeds, n_random=10000):
    res = {}
    configs = {f"d{int(d)}a{int(a)}t{int(t)}": dict(delta=d, aliases=a,
                                                     auth_key=AUTH_KEY if t else None)
               for d in (0, 1) for a in (0, 1) for t in (0, 1)}
    # workload records
    for wl, gen in WORKLOADS.items():
        for name, o in configs.items():
            ok = tot = 0
            for s in seeds:
                msgs = gen(s)
                out = scap.decode_stream(scap.encode_stream(msgs, **o), auth_key=o["auth_key"])
                tot += len(msgs)
                ok += sum(_same(a, b) for a, b in zip(msgs, out)) if len(out) == len(msgs) else 0
            res[f"{wl}/{name}"] = dict(records=tot, exact=ok)
        ok = tot = 0
        for s in seeds:
            msgs = gen(s)
            out = [json.loads(l) for l in FORMATS["json_compact"](msgs).split("\n")]
            tot += len(msgs)
            ok += sum(_same(a, b) for a, b in zip(msgs, out))
        res[f"{wl}/json_compact"] = dict(records=tot, exact=ok)
    # random adversarial streams
    r = random.Random(12345)
    for name, o in configs.items():
        ok = tot = streams = 0
        errors = 0
        for _ in range(n_random // len(configs)):
            msgs = [_clean_strings(m) for m in _rand_stream(r)]
            streams += 1
            try:
                out = scap.decode_stream(scap.encode_stream(msgs, **o), auth_key=o["auth_key"])
            except Exception:
                errors += 1
                continue
            tot += len(msgs)
            ok += sum(_same(a, b) for a, b in zip(msgs, out)) if len(out) == len(msgs) else 0
        res[f"random/{name}"] = dict(streams=streams, records=tot, exact=ok, errors=errors)
    return res


# ----------------------------------------------------------------- tamper

def _decode_scap(lines, key):
    return scap.decode_stream("\n".join(lines), auth_key=key)


def _decode_json(lines, key=None):
    return [json.loads(l) for l in lines]


def _mutate(lines, kind, r):
    """Return mutated copy; lines[0] is the header for SCAP streams."""
    L = list(lines)
    first = 1 if L[0].startswith("%S1") else 0
    body = list(range(first, len(L)))
    if kind == "substitute":
        i = r.choice(body)
        line = L[i]
        j = r.randrange(len(line))
        alphabet = [chr(c) for c in range(32, 127) if chr(c) != line[j]]
        L[i] = line[:j] + r.choice(alphabet) + line[j + 1:]
    elif kind == "replay":
        i = r.choice(body[:-1])
        k = r.randint(i + 1, len(L))
        L.insert(k, L[i])
    elif kind == "reorder":
        cands = [i for i in body[:-1] if L[i] != L[i + 1]]
        i = r.choice(cands)
        L[i], L[i + 1] = L[i + 1], L[i]
    elif kind == "drop_middle":
        i = r.choice(body[:-1])
        del L[i]
    elif kind == "truncate_tail":
        del L[-1]
    elif kind == "forge_append":
        # An attacker without the key appends a plausible record. With the
        # auth tag on, it must also guess a 24-bit tag.
        src = L[-1]
        if L[0].startswith("%S1") and "t" in L[0][:-7].split(" ")[-1]:
            L.append(src[:-7] + "#%06x" % r.getrandbits(24))
        else:
            L.append(src)
    return L


def exp_tamper(seeds, trials=1000):
    kinds = ["substitute", "replay", "reorder", "drop_middle", "truncate_tail", "forge_append"]
    systems = {
        "scap+auth": (lambda m: scap.encode_stream(m, aliases=True, auth_key=AUTH_KEY).split("\n"),
                      lambda L: _decode_scap(L, AUTH_KEY)),
        "scap": (lambda m: scap.encode_stream(m, aliases=True).split("\n"),
                 lambda L: _decode_scap(L, None)),
        "json_compact": (lambda m: FORMATS["json_compact"](m).split("\n"), _decode_json),
    }
    out = []
    r = random.Random(777)
    for wl, gen in WORKLOADS.items():
        streams = [gen(s) for s in seeds]
        for sysname, (enc, dec) in systems.items():
            encoded = [enc(m) for m in streams]
            for kind in kinds:
                rejected = silent_changed = unchanged = 0
                for t in range(trials):
                    k = t % len(streams)
                    orig = streams[k]
                    L = _mutate(encoded[k], kind, r)
                    try:
                        got = dec(L)
                    except Exception:
                        rejected += 1
                        continue
                    if len(got) == len(orig) and all(map(_same, got, orig)):
                        unchanged += 1
                    else:
                        silent_changed += 1
                out.append(dict(workload=wl, system=sysname, mutation=kind, trials=trials,
                                rejected=rejected, accepted_altered=silent_changed,
                                accepted_identical=unchanged))
    return out


def exp_forgery(n=1_000_000):
    """Online guessing: an attacker without the key submits a fixed body with
    random 24-bit tags; count how many verify."""
    body = "0|E-1234|9999"
    counter = 7
    correct = scap._tag(AUTH_KEY, counter, body)
    r = random.Random(4242)
    hits = sum(("%06x" % r.getrandbits(24)) == correct for _ in range(n))
    return dict(trials=n, accepted=hits, expected=n / 2 ** 24, tag_bits=24)


# ----------------------------------------------------------------- speed

def exp_speed(seeds, reps=5):
    res = []
    for wl, gen in WORKLOADS.items():
        msgs = [m for s in seeds for m in gen(s)]
        for name, opts in ABLATIONS.items():
            best_e = best_d = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                text = scap.encode_stream(msgs, **opts)
                t1 = time.perf_counter()
                scap.decode_stream(text, auth_key=opts["auth_key"])
                t2 = time.perf_counter()
                best_e, best_d = min(best_e, t1 - t0), min(best_d, t2 - t1)
            res.append(dict(workload=wl, config=name, records=len(msgs),
                            enc_us_per_rec=1e6 * best_e / len(msgs),
                            dec_us_per_rec=1e6 * best_d / len(msgs)))
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            text = FORMATS["json_compact"](msgs)
            [json.loads(l) for l in text.split("\n")]
            best = min(best, time.perf_counter() - t0)
        res.append(dict(workload=wl, config="json_compact_roundtrip", records=len(msgs),
                        enc_us_per_rec=None, dec_us_per_rec=1e6 * best / len(msgs)))
    return res


# ----------------------------------------------------------------- summary

def summarise(tokens, ablation, be):
    summ = {"tokens": {}, "ablation": {}, "break_even": {}}
    for wl in WORKLOADS:
        for fmt in FORMATS:
            rows = [r for r in tokens if r["workload"] == wl and r["format"] == fmt]
            base = {r["seed"]: r for r in tokens if r["workload"] == wl
                    and r["format"] == "json_compact"}
            d = {"bytes": ci95(r["bytes"] for r in rows),
                 "n_msgs": ci95(r["n_msgs"] for r in rows)}
            for t in tk.TOKENIZERS:
                d[t] = ci95(r[f"tok_{t}"] for r in rows)
                d[t + "_with_spec"] = ci95(r[f"tok_{t}"] + r[f"spec_{t}"] for r in rows)
                d[t + "_vs_json_compact_pct"] = ci95(
                    100 * (1 - r[f"tok_{t}"] / base[r["seed"]][f"tok_{t}"]) for r in rows)
                d[t + "_spec_tokens"] = rows[0][f"spec_{t}"]
            summ["tokens"][f"{wl}/{fmt}"] = d
        for cfg in ABLATIONS:
            rows = [r for r in ablation if r["workload"] == wl and r["config"] == cfg]
            summ["ablation"][f"{wl}/{cfg}"] = {t: ci95(r[f"tok_{t}"] for r in rows)
                                               for t in tk.TOKENIZERS}
        for f in ["scap", "scap_alias"]:
            for base in ["json_compact", "json_pretty", "aacp_style", "accp_style"]:
                for sp in (True, False):
                    rows = [r for r in be if r["workload"] == wl and r["format"] == f
                            and r["baseline"] == base and r["spec"] == sp]
                    vals = [r["break_even"] for r in rows]
                    reached = [v for v in vals if v is not None]
                    summ["break_even"][f"{wl}/{f}/{base}/spec={sp}"] = dict(
                        reached=len(reached), runs=len(vals),
                        median=statistics.median(reached) if reached else None,
                        min=min(reached) if reached else None,
                        max=max(reached) if reached else None)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--tamper-trials", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seeds))

    def dump(name, obj):
        with open(os.path.join(a.out, name), "w") as f:
            json.dump(obj, f, indent=1)
        print("wrote", name, flush=True)

    env = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
               tiktoken=__import__("tiktoken").__version__, seeds=seeds,
               tokenizers=tk.TOKENIZERS, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    dump("env.json", env)
    tokens = exp_tokens(seeds); dump("tokens.json", tokens)
    abl = exp_ablation(seeds); dump("ablation.json", abl)
    be, curves = exp_breakeven(seeds); dump("breakeven.json", be); dump("curves.json", curves)
    dump("summary.json", summarise(tokens, abl, be))
    dump("lossless.json", exp_lossless(seeds))
    dump("tamper.json", exp_tamper(seeds, a.tamper_trials))
    dump("forgery.json", exp_forgery())
    dump("speed.json", exp_speed(seeds))


if __name__ == "__main__":
    main()
