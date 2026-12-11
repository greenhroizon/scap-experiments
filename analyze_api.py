"""Summarise provider experiments (api_experiments.py count/read) into
results/api_summary.json and LaTeX tables/macros in paper/generated/.

    python3 analyze_api.py [--questions 10]

Only questions answered for ALL formats (same model, same condition) are
used, so every format is scored on the same set of questions.
"""
import argparse
import collections
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
GEN = os.path.join(HERE, "paper", "generated")
FMTS = ["json_pretty", "json_compact", "natural_language", "aacp_style",
        "accp_style", "scap", "scap_alias"]
NAMES = {"json_pretty": "JSON (pretty)", "json_compact": "JSON (compact)",
         "natural_language": "NL template", "aacp_style": "AACP-style$^\\dagger$",
         "accp_style": "ACCP-style$^\\dagger$", "scap": "SCAP", "scap_alias": "SCAP + aliases"}
WL = ["payroll", "incident", "research"]
STRATA = ["literal", "delta", "alias"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def parse_id(i):
    m = re.match(r"^(\w+)-(\d+)-(\d+)-(.+?)(-num)?$", i)
    return m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), bool(m.group(5))


def macro_name(*parts):
    s = "".join(p[:1].upper() + p[1:] for p in parts)
    s = re.sub(r"[^A-Za-z0-9]", "", s)
    for d, w in zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five",
                                   "Six", "Seven", "Eight", "Nine"]):
        s = s.replace(d, w)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=10)
    ap.add_argument("--models", nargs="+", help="only these model ids (others are ignored)")
    a = ap.parse_args()
    os.makedirs(GEN, exist_ok=True)
    out, macros = {"reading": {}, "count": {}}, []

    # ---------------------------------------------------------------- counts
    for path in sorted(glob.glob(os.path.join(RES, "count_*.json"))):
        rows = json.load(open(path))
        model = rows[0]["model"]
        agg = collections.defaultdict(list)
        for r in rows:
            agg[(r["workload"], r["format"], r["spec"])].append(r["input_tokens"])
        cnt = {}
        for wl in WL:
            for f in FMTS:
                for sp in (False, True):
                    v = agg[(wl, f, sp)]
                    cnt[f"{wl}/{f}/spec={sp}"] = sum(v) / len(v)
        # paired (per-seed) reduction vs compact JSON, spec excluded
        red = {}
        for wl in WL:
            for f in FMTS:
                per = []
                seeds = sorted({r["seed"] for r in rows})
                for s in seeds:
                    x = [r["input_tokens"] for r in rows if (r["workload"], r["seed"], r["format"], r["spec"]) == (wl, s, f, False)][0]
                    j = [r["input_tokens"] for r in rows if (r["workload"], r["seed"], r["format"], r["spec"]) == (wl, s, "json_compact", False)][0]
                    per.append(100 * (1 - x / j))
                red[f"{wl}/{f}"] = sum(per) / len(per)
        out["count"][model] = dict(mean_tokens=cnt, reduction_vs_json_compact_pct=red,
                                   seeds=sorted({r["seed"] for r in rows}))
        lines = []
        for f in FMTS:
            row = [NAMES[f]]
            for wl in WL:
                row.append(f"{cnt[f'{wl}/{f}/spec=False']:,.0f} ({red[f'{wl}/{f}'] + 0.0:+.1f}\\%)")
            lines.append(" & ".join(row) + "\\\\")
        open(os.path.join(GEN, "tab_gemini_tokens.tex"), "w").write("\n".join(lines) + "\n")
        for wl in WL:
            for f in ("scap", "scap_alias", "accp_style", "aacp_style"):
                macros.append(f"\\newcommand{{\\{macro_name('gRed', f, wl)}}}{{{red[f'{wl}/{f}']:.1f}}}")
        macros.append(f"\\newcommand{{\\GCountModel}}{{\\texttt{{{model}}}}}")
        for f in ("scap", "json_compact", "aacp_style", "accp_style"):
            sp = cnt[f"payroll/{f}/spec=True"] - cnt[f"payroll/{f}/spec=False"]
            macros.append(f"\\newcommand{{\\{macro_name('gSpec', f)}}}{{{sp:.0f}}}")

    # --------------------------------------------------------------- reading
    keep = None
    if a.models:
        keep = {m.replace("/", "_").replace(":", "-") for m in a.models}
    for path in sorted(glob.glob(os.path.join(RES, "reading_*.jsonl"))):
        if keep is not None and not any(path.endswith("_" + k + ".jsonl") for k in keep):
            print("ignoring", os.path.basename(path))
            continue
        recs = [json.loads(l) for l in open(path)]
        by = {}
        for r in recs:
            wl, s, qi, fmt, num = parse_id(r["id"])
            if qi >= a.questions:
                continue
            by[(num, wl, s, qi, fmt)] = r
        model = recs[0]["model"] if recs else "?"
        tag = os.path.basename(path)[len("reading_"):-len(".jsonl")]
        res_model = {}
        for num in (False, True):
            qs = sorted({k[1:4] for k in by if k[0] == num})
            full = [q for q in qs if all((num,) + q + (f,) in by for f in FMTS)]
            if not full:
                continue
            cond = "numbered" if num else "plain"
            fm = {}
            for f in FMTS:
                rs = [by[(num,) + q + (f,)] for q in full]
                k = sum(r["correct"] for r in rs)
                p, lo, hi = wilson(k, len(rs))
                tin = sum(r["input_tokens"] or 0 for r in rs)
                strata = {}
                for st in STRATA:
                    ss = [r for r in rs if r["stratum"] == st]
                    ks = sum(r["correct"] for r in ss)
                    ps, los, his = wilson(ks, len(ss))
                    strata[st] = dict(n=len(ss), k=ks, acc=ps, lo=los, hi=his)
                per_wl = {}
                for wl in WL:
                    ss = [r for r in rs if r["workload"] == wl]
                    per_wl[wl] = dict(n=len(ss), k=sum(r["correct"] for r in ss))
                fm[f] = dict(n=len(rs), k=k, acc=p, lo=lo, hi=hi,
                             input_tokens=tin,
                             tokens_per_correct=(tin / k) if k else None,
                             mean_input_tokens=tin / len(rs),
                             max_tokens_stops=sum(r.get("stop_reason") == "MAX_TOKENS" for r in rs),
                             strata=strata, per_workload=per_wl,
                             models_reported=sorted({r["model"] for r in rs}))
            # paired tests vs compact JSON
            for f in FMTS:
                if f == "json_compact":
                    continue
                b = c = 0
                for q in full:
                    x = by[(num,) + q + (f,)]["correct"]
                    j = by[(num,) + q + ("json_compact",)]["correct"]
                    b += (x and not j)
                    c += (j and not x)
                fm[f]["vs_json_compact"] = dict(fmt_only=b, json_only=c, p=mcnemar_exact(b, c))
            res_model[cond] = dict(questions=len(full), formats=fm,
                                   strata_counts={st: fm["scap"]["strata"][st]["n"] for st in STRATA})
        out["reading"][tag] = dict(model=model, file=os.path.basename(path),
                                   provider=recs[0].get("provider") if recs else None,
                                   n_records=len(recs),
                                   models_reported=sorted({r["model"] for r in recs}),
                                   **res_model)

    json.dump(out, open(os.path.join(RES, "api_summary.json"), "w"), indent=1)

    # ------------------------------------------------------------ LaTeX tables
    tags = sorted(out["reading"])
    acc_lines, st_lines = [], []
    for tag in tags:
        R = out["reading"][tag]
        mname = tag.split("_", 1)[1]
        mtex = mname.replace("_", "\\_")
        for cond in ("plain", "numbered"):
            if cond not in R:
                continue
            fm = R[cond]["formats"]
            acc_lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{mtex}, {cond}}} "
                             f"({R[cond]['questions']} questions per format)}}\\\\")
            for f in FMTS:
                d = fm[f]
                tpc = f"{d['tokens_per_correct']:,.0f}" if d["tokens_per_correct"] else "--"
                pv = d.get("vs_json_compact")
                pstr = "--" if pv is None else (f"{pv['p']:.3f}" if pv["p"] >= 0.001 else "$<$0.001")
                acc_lines.append(f"\\quad {NAMES[f]} & {100 * d['acc']:.1f} & "
                                 f"[{100 * d['lo']:.1f}, {100 * d['hi']:.1f}] & {tpc} & {pstr}\\\\")
            acc_lines.append("\\midrule")
            st_lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{mtex}, {cond}}}}}\\\\")
            n_st = R[cond]["strata_counts"]
            for f in FMTS:
                cells = [NAMES[f]]
                for st in STRATA:
                    s = fm[f]["strata"][st]
                    cells.append(f"{100 * s['acc']:.0f} [{100 * s['lo']:.0f}, {100 * s['hi']:.0f}]")
                st_lines.append("\\quad " + " & ".join(cells) + "\\\\")
            st_lines.append("\\midrule")
            # macros
            p = macro_name("r", mname, cond)
            macros.append(f"\\newcommand{{\\{p}N}}{{{R[cond]['questions']}}}")
            for st in STRATA:
                macros.append(f"\\newcommand{{\\{p}N{macro_name(st)}}}{{{n_st[st]}}}")
            for f in FMTS:
                d = fm[f]
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}}}{{{100 * d['acc']:.1f}}}")
                if d["tokens_per_correct"]:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}TPC}}{{{d['tokens_per_correct']:,.0f}}}")
                for st in STRATA:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f, st)}}}{{{100 * d['strata'][st]['acc']:.0f}}}")
                pv = d.get("vs_json_compact")
                if pv:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}P}}{{{pv['p']:.3f}}}")
    open(os.path.join(GEN, "tab_reading.tex"), "w").write("\n".join(acc_lines[:-1]) + "\n")
    open(os.path.join(GEN, "tab_strata.tex"), "w").write("\n".join(st_lines[:-1]) + "\n")
    open(os.path.join(GEN, "macros_api.tex"), "w").write("\n".join(macros) + "\n")
    for tag in tags:
        for cond in ("plain", "numbered"):
            if cond in out["reading"][tag]:
                fm = out["reading"][tag][cond]["formats"]
                print(tag, cond, out["reading"][tag][cond]["questions"],
                      {f: f"{100 * fm[f]['acc']:.0f}%" for f in FMTS})


if __name__ == "__main__":
    main()
