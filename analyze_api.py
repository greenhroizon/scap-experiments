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
        "accp_style", "scap", "scap_alias", "scap_guided"]
NAMES = {"json_pretty": "JSON (pretty)", "json_compact": "JSON (compact)",
         "natural_language": "NL template", "aacp_style": "AACP-style$^\\dagger$",
         "accp_style": "ACCP-style$^\\dagger$", "scap": "SCAP", "scap_alias": "SCAP + aliases",
         "scap_guided": "SCAP, guided spec$^\\ddagger$"}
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
    ap.add_argument("--run-tag", default="", help="only results files of this run")
    a = ap.parse_args()
    os.makedirs(GEN, exist_ok=True)
    out, macros = {"reading": {}, "count": {}}, []

    # ---------------------------------------------------------------- counts
    for path in sorted(glob.glob(os.path.join(RES, "count_*.json"))):
        rows = json.load(open(path))
        model = rows[0]["model"]
        CF = [f for f in FMTS if any(r["format"] == f for r in rows)]
        agg = collections.defaultdict(list)
        for r in rows:
            agg[(r["workload"], r["format"], r["spec"])].append(r["input_tokens"])
        cnt = {}
        for wl in WL:
            for f in CF:
                for sp in (False, True):
                    v = agg[(wl, f, sp)]
                    cnt[f"{wl}/{f}/spec={sp}"] = sum(v) / len(v)
        # paired (per-seed) reduction vs compact JSON, spec excluded
        red = {}
        for wl in WL:
            for f in CF:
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
        for f in CF:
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
        keep = {m.replace("/", "_").replace(":", "-") + ("__" + a.run_tag if a.run_tag else "")
                for m in a.models}
    for path in sorted(glob.glob(os.path.join(RES, "reading_*.jsonl"))):
        if keep is not None and not any(path.endswith("_" + k + ".jsonl") for k in keep):
            print("ignoring", os.path.basename(path))
            continue
        recs = []
        for l in open(path, encoding="utf-8"):
            try:
                recs.append(json.loads(l))
            except ValueError:
                pass
        by = {}
        for r in recs:
            wl, s, qi, fmt, num = parse_id(r["id"])
            if qi >= a.questions:
                continue
            by[(num, wl, s, qi, fmt)] = r
        if not recs:
            print("no answers yet in", os.path.basename(path), "- skipped")
            continue
        model = recs[0]["model"]
        RF = [f for f in FMTS if any(k[4] == f for k in by)]
        tag = os.path.basename(path)[len("reading_"):-len(".jsonl")]
        res_model = {}
        for num in (False, True):
            qs = sorted({k[1:4] for k in by if k[0] == num})
            full = [q for q in qs if all((num,) + q + (f,) in by for f in RF)]
            if not full:
                continue
            cond = "numbered" if num else "plain"
            fm = {}
            for f in RF:
                rs = [by[(num,) + q + (f,)] for q in full]
                k = sum(r["correct"] for r in rs)
                p, lo, hi = wilson(k, len(rs))
                tin = sum(r["input_tokens"] or 0 for r in rs)
                tout = sum(r["output_tokens"] or 0 for r in rs)
                cut = [r for r in rs if r.get("stop_reason") in ("length", "MAX_TOKENS", "max_tokens")]
                fin = [r for r in rs if r not in cut]
                kf = sum(r["correct"] for r in fin)
                pf, lof, hif = wilson(kf, len(fin))
                outs_fin = sorted(r["output_tokens"] or 0 for r in fin)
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
                             max_tokens_stops=len(cut),
                             output_tokens=tout, mean_output_tokens=tout / len(rs),
                             median_output_tokens_finished=(outs_fin[len(outs_fin) // 2] if outs_fin else None),
                             total_tokens_per_correct=((tin + tout) / k) if k else None,
                             finished=len(fin), correct_if_finished=kf,
                             acc_if_finished=pf, acc_if_finished_lo=lof, acc_if_finished_hi=hif,
                             wrong_finished=len(fin) - kf,
                             mean_latency_s=sum(r.get("latency_s") or 0 for r in rs) / len(rs),
                             strata=strata, per_workload=per_wl,
                             models_reported=sorted({r["model"] for r in rs}))
            # paired tests vs compact JSON
            for f in RF:
                if f == "json_compact":
                    continue
                b = c = 0
                for q in full:
                    x = by[(num,) + q + (f,)]["correct"]
                    j = by[(num,) + q + ("json_compact",)]["correct"]
                    b += (x and not j)
                    c += (j and not x)
                fm[f]["vs_json_compact"] = dict(fmt_only=b, json_only=c, p=mcnemar_exact(b, c))
                # paired difference in total (input + output) tokens per question
                d = [(by[(num,) + q + (f,)]["input_tokens"] or 0) + (by[(num,) + q + (f,)]["output_tokens"] or 0)
                     - (by[(num,) + q + ("json_compact",)]["input_tokens"] or 0)
                     - (by[(num,) + q + ("json_compact",)]["output_tokens"] or 0) for q in full]
                try:
                    from scipy.stats import wilcoxon
                    pw = float(wilcoxon(d).pvalue) if any(d) else 1.0
                except Exception:  # noqa: BLE001
                    pw = None
                ds = sorted(d)
                fm[f]["tokens_vs_json_compact"] = dict(mean_diff=sum(d) / len(d),
                                                       median_diff=ds[len(ds) // 2],
                                                       wilcoxon_p=pw)
            # accuracy on fields that every encoding carries under its own name
            # (our AACP-/ACCP-style encoders move `type` and `from` into
            # positional slots, so those questions test naming, not reading)
            for f in RF:
                rs = [by[(num,) + q + (f,)] for q in full]
                fr = [r for r in rs if r["field"] not in ("type", "from")]
                kf2 = sum(r["correct"] for r in fr)
                pf2, lo2, hi2 = wilson(kf2, len(fr))
                fm[f]["named_fields"] = dict(n=len(fr), k=kf2, acc=pf2, lo=lo2, hi=hi2)
            res_model[cond] = dict(questions=len(full), formats=fm,
                                   strata_counts={st: fm["scap"]["strata"][st]["n"] for st in STRATA})
        if not res_model:
            print("no complete questions yet in", os.path.basename(path), "- skipped")
            continue
        out["reading"][tag] = dict(model=model, file=os.path.basename(path),
                                   provider=recs[0].get("provider") if recs else None,
                                   n_records=len(recs),
                                   models_reported=sorted({r["model"] for r in recs}),
                                   **res_model)

    json.dump(out, open(os.path.join(RES, "api_summary.json"), "w"), indent=1)

    # ------------------------------------------------------------ LaTeX tables
    tags = sorted(out["reading"])
    acc_lines, st_lines = [], []
    per_tag = {}
    for tag in tags:
        start_acc, start_st = len(acc_lines), len(st_lines)
        R = out["reading"][tag]
        mname = tag.split("_", 1)[1]
        mtex = mname.replace("_", "\\_")
        for cond in ("plain", "numbered"):
            if cond not in R:
                continue
            fm = R[cond]["formats"]
            acc_lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{cond} condition}} "
                             f"({R[cond]['questions']} questions per format)}}\\\\")
            for f in [f for f in FMTS if f in fm]:
                d = fm[f]
                tpc = f"{d['tokens_per_correct']:,.0f}" if d["tokens_per_correct"] else "--"
                pv = d.get("vs_json_compact")
                pstr = "--" if pv is None else (f"{pv['p']:.3f}" if pv["p"] >= 0.001 else "$<$0.001")
                ttc = f"{d['total_tokens_per_correct']:,.0f}" if d["total_tokens_per_correct"] else "--"
                acc_lines.append(f"\\quad {NAMES[f]} & {d['k']}/{d['n']} [{100 * d['lo']:.0f}, {100 * d['hi']:.0f}] & "
                                 f"{d['max_tokens_stops']} & {d['mean_input_tokens']:,.0f} & "
                                 f"{d['mean_output_tokens']:,.0f} & {ttc} & {pstr}\\\\")
            acc_lines.append("\\midrule")
            st_lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{cond}}}}}\\\\")
            n_st = R[cond]["strata_counts"]
            for f in [f for f in FMTS if f in fm]:
                cells = [NAMES[f]]
                for st in STRATA:
                    s = fm[f]["strata"][st]
                    cells.append(f"{s['k']}/{s['n']}")
                st_lines.append("\\quad " + " & ".join(cells) + "\\\\")
            st_lines.append("\\midrule")
            # macros
            p = macro_name("r", mname, cond)
            macros.append(f"\\newcommand{{\\{p}N}}{{{R[cond]['questions']}}}")
            for st in STRATA:
                macros.append(f"\\newcommand{{\\{p}N{macro_name(st)}}}{{{n_st[st]}}}")
            for f in [f for f in FMTS if f in fm]:
                d = fm[f]
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}}}{{{100 * d['acc']:.1f}}}")
                if d["tokens_per_correct"]:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}TPC}}{{{d['tokens_per_correct']:,.0f}}}")
                if d["total_tokens_per_correct"]:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}TTC}}{{{d['total_tokens_per_correct']:,.0f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}K}}{{{d['k']}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Cut}}{{{d['max_tokens_stops']}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Fin}}{{{d['finished']}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}KFin}}{{{d['correct_if_finished']}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}In}}{{{d['mean_input_tokens']:,.0f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Out}}{{{d['mean_output_tokens']:,.0f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}OutMed}}{{{d['median_output_tokens_finished'] or 0:,.0f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Lo}}{{{100 * d['lo']:.1f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Hi}}{{{100 * d['hi']:.1f}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Lat}}{{{d['mean_latency_s']:.1f}}}")
                nf = d.get("named_fields")
                if nf:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}NamedK}}{{{nf['k']}}}")
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}NamedN}}{{{nf['n']}}}")
                macros.append(f"\\newcommand{{\\{p}{macro_name(f)}Tot}}{{{d['mean_input_tokens'] + d['mean_output_tokens']:,.0f}}}")
                tv = d.get("tokens_vs_json_compact")
                if tv:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}TotDiffPct}}"
                                  f"{{{(100 * tv['mean_diff'] / (fm['json_compact']['mean_input_tokens'] + fm['json_compact']['mean_output_tokens'])):+.1f}}}".replace("{-", "{$-$"))
                    if tv["wilcoxon_p"] is not None:
                        pv2 = tv["wilcoxon_p"]
                        macros.append(f"\\newcommand{{\\{p}{macro_name(f)}TotP}}"
                                      f"{{{'$<$0.001' if pv2 < 0.001 else f'{pv2:.3f}'}}}")
                for st in STRATA:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f, st)}}}{{{100 * d['strata'][st]['acc']:.0f}}}")
                pv = d.get("vs_json_compact")
                if pv:
                    macros.append(f"\\newcommand{{\\{p}{macro_name(f)}P}}{{{pv['p']:.3f}}}")
        per_tag[tag] = (start_acc, len(acc_lines), start_st, len(st_lines))
    open(os.path.join(GEN, "tab_reading.tex"), "w").write("\n".join(acc_lines[:-1]) + "\n")
    # one table body per results file as well (e.g. tab_reading_run2.tex)
    for tag, (a0, a1, s0, s1) in per_tag.items():
        suffix = macro_name(tag)   # e.g. OpenroutermetamuseemberOneOnefreerunTwo
        open(os.path.join(GEN, f"tab_reading_{suffix}.tex"), "w").write("\n".join(acc_lines[a0:a1 - 1]) + "\n")
        open(os.path.join(GEN, f"tab_strata_{suffix}.tex"), "w").write("\n".join(st_lines[s0:s1 - 1]) + "\n")
    open(os.path.join(GEN, "tab_strata.tex"), "w").write("\n".join(st_lines[:-1]) + "\n")
    open(os.path.join(GEN, "macros_api.tex"), "w").write("\n".join(macros) + "\n")
    for tag in tags:
        for cond in ("plain", "numbered"):
            if cond in out["reading"][tag]:
                fm = out["reading"][tag][cond]["formats"]
                print(tag, cond, out["reading"][tag][cond]["questions"],
                      {f: f"{100 * fm[f]['acc']:.0f}%" for f in FMTS if f in fm})


if __name__ == "__main__":
    main()
