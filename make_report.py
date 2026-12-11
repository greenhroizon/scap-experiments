"""Build one results PDF from results/*.json (offline experiments) and
results/api_summary.json (LLM experiments). Needs only matplotlib, no LaTeX.

    python3 make_report.py [--out results/SCAP_results.pdf]

The last pages repeat every number as plain text (JSON) so the paper can be
written from this PDF alone.
"""
import argparse
import datetime
import glob
import json
import os
import platform
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
WL = ["payroll", "incident", "research"]
FMTS = ["json_pretty", "json_compact", "natural_language", "aacp_style",
        "accp_style", "scap", "scap_alias", "scap_guided"]
NAME = {"json_pretty": "JSON pretty", "json_compact": "JSON compact",
        "natural_language": "NL template", "aacp_style": "AACP-style*",
        "accp_style": "ACCP-style*", "scap": "SCAP", "scap_alias": "SCAP+aliases",
        "scap_guided": "SCAP guided**"}
A4 = (8.27, 11.69)
LINES_PER_PAGE = 78


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def text_pages(pdf, title, lines):
    """Monospaced text, paginated."""
    wrapped = []
    for ln in lines:
        wrapped.extend(textwrap.wrap(ln, 110, subsequent_indent="    ") or [""])
    for i in range(0, max(1, len(wrapped)), LINES_PER_PAGE):
        fig = plt.figure(figsize=A4)
        fig.text(0.06, 0.965, title + (f" (cont.)" if i else ""), fontsize=12, weight="bold")
        fig.text(0.06, 0.945, "\n".join(wrapped[i:i + LINES_PER_PAGE]), va="top",
                 family="monospace", fontsize=6.6)
        pdf.savefig(fig)
        plt.close(fig)


def flat(d, prefix=""):
    """One line per leaf object: 'a/b/c: {compact json}'."""
    if isinstance(d, dict) and d and any(isinstance(v, (dict, list)) for v in d.values()):
        out = []
        for k, v in d.items():
            out += flat(v, f"{prefix}{k}/" if prefix or True else k)
        return out
    def r(x):
        if isinstance(x, float):
            return round(x, 4)
        if isinstance(x, dict):
            return {k: r(v) for k, v in x.items()}
        if isinstance(x, list):
            return [r(v) for v in x]
        return x
    return [f"{prefix.rstrip('/')}: {json.dumps(r(d), separators=(',', ':'))}"]


def table(rows, header):
    w = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    fmt = "  ".join("{:<%d}" % w[0:1][0] if i == 0 else "{:>%d}" % w[i] for i in range(len(header)))
    out = [fmt.format(*header), "-" * (sum(w) + 2 * (len(w) - 1))]
    out += [fmt.format(*map(str, r)) for r in rows]
    return out


OFF = FMTS[:7]   # offline experiments cover the seven base formats


def offline_section(pdf, S, env):
    L = []
    if env:
        L += ["Environment: " + json.dumps(env)[:600], ""]
    L += ["TOKENS PER WORKFLOW (spec excluded). Reduction vs compact JSON, paired per seed; "
          "positive = fewer tokens.", ""]
    for wl in WL:
        n = S["tokens"][f"{wl}/json_compact"]["n_msgs"]["mean"]
        rows = []
        for f in OFF:
            d = S["tokens"][f"{wl}/{f}"]
            o = d["o200k_base"]
            rows.append([NAME[f], f"{o['mean']:,.0f}", f"[{o['lo']:,.0f}, {o['hi']:,.0f}]",
                         f"{d['o200k_base_vs_json_compact_pct']['mean']:+.1f}%",
                         f"{d['cl100k_base_vs_json_compact_pct']['mean']:+.1f}%",
                         f"{d['bytes']['mean']:,.0f}", d.get("o200k_base_spec_tokens", "")])
        L += [f"{wl} (mean {n:.1f} records, {S['tokens'][f'{wl}/json_compact']['o200k_base']['n']} seeds)"]
        L += table(rows, ["format", "o200k", "95% CI", "red. o200k", "red. cl100k", "bytes", "spec tok"])
        L += [""]
    L += ["ABLATION (o200k_base mean tokens; change vs compact JSON)"]
    rows = []
    for key in ["schema_only", "+delta", "+aliases", "+auth"]:
        r = [key]
        for wl in WL:
            d = S["ablation"][f"{wl}/{key}"]["o200k_base"]["mean"]
            b = S["tokens"][f"{wl}/json_compact"]["o200k_base"]["mean"]
            r.append(f"{d:,.0f} ({100 * (1 - d / b):+.1f}%)")
        rows.append(r)
    L += table(rows, ["config"] + WL) + [""]
    L += ["BREAK-EVEN record count, spec included: median [min-max] (runs that reached it / runs)"]
    rows = []
    for base in ["json_compact", "json_pretty", "aacp_style", "accp_style"]:
        for f in ["scap", "scap_alias"]:
            r = [f"{NAME[f]} vs {NAME[base]}"]
            for wl in WL:
                d = S["break_even"].get(f"{wl}/{f}/{base}/spec=True")
                r.append("-" if not d else f"{d['median']} [{d['min']}-{d['max']}] ({d['reached']}/{d['runs']})")
            rows.append(r)
    L += table(rows, ["comparison"] + WL) + [""]
    T = load("tamper.json") or []
    if T:
        L += ["TAMPER DETECTION (rejected / trials)"]
        rows = [[r["workload"], r["system"], r["mutation"], f"{r['rejected']}/{r['trials']}"] for r in T]
        L += table(rows, ["workload", "system", "mutation", "rejected"]) + [""]
    F = load("forgery.json")
    if F:
        L += [f"FORGERY: {F['accepted']} of {F['trials']:,} random {F['tag_bits']}-bit tags accepted "
              f"(expected {F['expected']:.3f})", ""]
    LS = load("lossless.json")
    if LS:
        tot = sum(v["records"] for v in LS.values())
        ex = sum(v["exact"] for v in LS.values())
        L += [f"LOSSLESSNESS: {ex:,} of {tot:,} records round-tripped exactly (all entries below)"]
        L += [f"  {k}: {v}" for k, v in LS.items()] + [""]
    SP = load("speed.json")
    if SP:
        L += ["SPEED (microseconds per record)"]
        def us(x):
            return "-" if x is None else f"{x:.1f}"
        L += table([[r.get("workload"), r.get("config"), us(r.get("enc_us_per_rec")),
                     us(r.get("dec_us_per_rec"))] for r in SP], ["workload", "config", "encode", "decode"])
    text_pages(pdf, "Part A - Offline experiments (no API)", L)

    # chart: token reduction
    fig, ax = plt.subplots(figsize=(8.27, 4.5))
    w = 0.12
    for i, f in enumerate(OFF):
        ys = [S["tokens"][f"{wl}/{f}"]["o200k_base_vs_json_compact_pct"]["mean"] for wl in WL]
        ax.bar([x + (i - 3) * w for x in range(3)], ys, w, label=NAME[f])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3), WL)
    ax.set_ylabel("token reduction vs compact JSON (%)")
    ax.set_title("o200k_base, spec excluded (positive = fewer tokens)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def api_section(pdf, A):
    R = A.get("reading", {})
    L = []
    if not R:
        text_pages(pdf, "Part B - LLM reading accuracy", ["No LLM results found (no API key, or not run)."])
        return
    L += ["Task: model gets the format spec + full transcript + 'In record k, what is the value of field f?'",
          "and answers in compact JSON; exact match after JSON parsing. Same questions for every format.",
          "plain = transcript as encoded (model must count records); numbered = each record prefixed '[k] '.",
          "Only questions answered for ALL 7 formats are counted. tok/correct = provider-reported prompt",
          "tokens summed over all questions / number correct (spec included). p = exact McNemar vs JSON compact.",
          "Stratum = how SCAP+aliases carries the asked value (literal / delta-elided / alias).",
          "in/q, out/q = mean input / output tokens per question; tot/correct = (in+out) tokens / correct;",
          "cut = answers stopped by the output-token limit; ok/finished = correct among finished answers.",
          "**SCAP guided = SCAP (delta, no aliases) with a longer spec incl. a lookup procedure and example.", ""]
    for tag, r in R.items():
        L += [f"MODEL {tag}   provider={r.get('provider')}   model ids reported by API: "
              f"{', '.join(r.get('models_reported', []))}   records in file: {r.get('n_records')}"]
        for cond in ("plain", "numbered"):
            if cond not in r:
                continue
            c = r[cond]
            L += [f"  condition={cond}: {c['questions']} questions per format; strata "
                  f"{c['strata_counts']}"]
            rows = []
            PF = [f for f in FMTS if f in c["formats"]]
            for f in PF:
                d = c["formats"][f]
                v = d.get("vs_json_compact")
                ttc = d.get("total_tokens_per_correct")
                rows.append([NAME[f], f"{d['k']}/{d['n']}", f"{100 * d['acc']:.1f}%",
                             f"[{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]",
                             f"{d['mean_input_tokens']:,.0f}",
                             f"{d.get('mean_output_tokens', 0):,.0f}",
                             f"{ttc:,.0f}" if ttc else "-",
                             "-" if not v else f"{v['fmt_only']}/{v['json_only']}",
                             "-" if not v else f"{v['p']:.4f}",
                             d["max_tokens_stops"],
                             f"{d.get('correct_if_finished', '-')}/{d.get('finished', '-')}"])
            L += table(rows, ["format", "correct", "acc", "Wilson 95%", "in/q", "out/q",
                              "tot/correct", "b/c", "p", "cut", "ok/finished"])
            rows = []
            for f in PF:
                st = c["formats"][f]["strata"]
                rows.append([NAME[f]] + [f"{s['k']}/{s['n']} {100 * s['acc']:.0f}% [{100 * s['lo']:.0f},{100 * s['hi']:.0f}]"
                                         if s["n"] else "-" for s in (st["literal"], st["delta"], st["alias"])])
            L += ["", "  per stratum:"] + table(rows, ["format", "literal", "delta", "alias"])
            rows = []
            for f in PF:
                pw = c["formats"][f]["per_workload"]
                rows.append([NAME[f]] + [f"{pw[w]['k']}/{pw[w]['n']}" for w in WL])
            L += ["", "  per workload (correct/asked):"] + table(rows, ["format"] + WL) + [""]
        L += [""]
    text_pages(pdf, "Part B - LLM reading accuracy", L)

    for tag, r in R.items():
        conds = [c for c in ("plain", "numbered") if c in r]
        if not conds:
            continue
        fig, axes = plt.subplots(len(conds), 1, figsize=(8.27, 3.6 * len(conds)), squeeze=False)
        for ax, cond in zip(axes[:, 0], conds):
            fm = r[cond]["formats"]
            PF = [f for f in FMTS if f in fm]
            acc = [100 * fm[f]["acc"] for f in PF]
            err = [[max(0.0, 100 * (fm[f]["acc"] - fm[f]["lo"])) for f in PF],
                   [max(0.0, 100 * (fm[f]["hi"] - fm[f]["acc"])) for f in PF]]
            ax.bar(range(len(PF)), acc, yerr=err, capsize=3, color="#4C78A8")
            ax.set_xticks(range(len(PF)), [NAME[f] for f in PF], fontsize=6)
            ax.set_ylim(0, 105)
            ax.set_ylabel("exact match (%)")
            ax.set_title(f"{tag} - {cond} ({r[cond]['questions']} questions, Wilson 95% CI)", fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    C = A.get("count", {})
    if C:
        L = ["Provider countTokens (spec excluded); reduction vs compact JSON, positive = fewer."]
        for model, c in C.items():
            L += ["", f"model {model}, seeds {c['seeds']}"]
            rows = [[NAME[f]] + [f"{c['mean_tokens'][f'{w}/{f}/spec=False']:,.0f} "
                                 f"({c['reduction_vs_json_compact_pct'][f'{w}/{f}']:+.1f}%)" for w in WL]
                    for f in FMTS if f"payroll/{f}/spec=False" in c["mean_tokens"]]
            L += table(rows, ["format"] + WL)
        text_pages(pdf, "Part C - Provider token counts", L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-info", default="run_info.json")
    ap.add_argument("--out", default=os.path.join(
        RES, f"SCAP_results_{datetime.date.today().isoformat()}.pdf"))
    a = ap.parse_args()
    S, A, env = load("summary.json"), load("api_summary.json") or {}, load("env.json")
    run = load(a.run_info) or {}
    with PdfPages(a.out) as pdf:
        L = [f"Generated: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
             f"Machine: {platform.platform()} / Python {platform.python_version()}", ""]
        L += ["Run settings and notes:"] + [f"  {k}: {v}" for k, v in run.items()] + [""]
        L += ["Contents: A offline experiments (tokens, ablation, break-even, tamper, losslessness,",
              "speed) / B LLM reading accuracy / C provider token counts / D raw JSON of all summaries.",
              "*AACP-style and ACCP-style are our re-implementations, not the official protocols."]
        text_pages(pdf, "SCAP experiment results", L)
        if S:
            offline_section(pdf, S, env)
        api_section(pdf, A)
        raw = []
        for name in [a.run_info, "api_summary.json", "summary.json", "env.json"]:
            d = load(name)
            if d is not None:
                raw += [f"===== {name} ====="] + flat(d) + [""]
        text_pages(pdf, "Part D - Raw summaries (all numbers)", raw)
        info = pdf.infodict()
        info["Title"] = "SCAP experiment results"
    print("wrote", a.out)


if __name__ == "__main__":
    main()
