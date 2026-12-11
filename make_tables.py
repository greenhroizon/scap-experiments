"""Write LaTeX table bodies and a macro file from results/*.json, so that no
number in the paper is typed by hand."""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper", "generated")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(RES, "summary.json")))
WL = ["payroll", "incident", "research"]
NAMES = {"json_pretty": "JSON (pretty)", "json_compact": "JSON (compact)",
         "natural_language": "NL template", "aacp_style": "AACP-style$^\\dagger$",
         "accp_style": "ACCP-style$^\\dagger$", "scap": "SCAP", "scap_alias": "SCAP + aliases"}


def pm(d, nd=0):
    h = (d["hi"] - d["lo"]) / 2
    return f"{d['mean']:,.{nd}f} $\\pm$ {h:,.{nd}f}"


def sgn(d):
    return f"{d['mean']:+.1f}"


# Table: tokens per workflow (o200k), reduction vs compact JSON (both tokenizers)
lines = []
for wl in WL:
    n = S["tokens"][f"{wl}/json_compact"]["n_msgs"]["mean"]
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{wl}}} (mean {n:.1f} records)}}\\\\")
    for f, name in NAMES.items():
        d = S["tokens"][f"{wl}/{f}"]
        lines.append(f"\\quad {name} & {pm(d['o200k_base'])} & {sgn(d['o200k_base_vs_json_compact_pct'])}"
                     f" & {sgn(d['cl100k_base_vs_json_compact_pct'])} & {d['o200k_base_spec_tokens']}\\\\")
    lines.append("\\midrule")
open(os.path.join(OUT, "tab_tokens.tex"), "w").write("\n".join(lines[:-1]) + "\n")

# Table: ablation
abl = [("schema_only", "Schema cache only"), ("+delta", "+ delta coding"),
       ("+aliases", "+ implicit aliases"), ("+auth", "+ auth tag")]
lines = []
for key, name in abl:
    row = [name]
    for wl in WL:
        d = S["ablation"][f"{wl}/{key}"]["o200k_base"]
        base = S["tokens"][f"{wl}/json_compact"]["o200k_base"]["mean"]
        row.append(f"{d['mean']:,.0f} ({100 * (1 - d['mean'] / base):+.1f}\\%)")
    lines.append(" & ".join(row) + "\\\\")
open(os.path.join(OUT, "tab_ablation.tex"), "w").write("\n".join(lines) + "\n")

# Table: break-even (median [min,max]) spec included
lines = []
for base, bname in [("json_compact", "JSON (compact)"), ("json_pretty", "JSON (pretty)"),
                    ("aacp_style", "AACP-style$^\\dagger$"), ("accp_style", "ACCP-style$^\\dagger$")]:
    for f, fname in [("scap", "SCAP"), ("scap_alias", "SCAP + aliases")]:
        row = [f"{fname} vs.\\ {bname}"]
        for wl in WL:
            d = S["break_even"][f"{wl}/{f}/{base}/spec=True"]
            d0 = S["break_even"][f"{wl}/{f}/{base}/spec=False"]
            row.append(f"{d['median']:g} [{d['min']}--{d['max']}] / {d0['median']:g}")
        lines.append(" & ".join(row) + "\\\\")
open(os.path.join(OUT, "tab_breakeven.tex"), "w").write("\n".join(lines) + "\n")

# Table: tamper
agg = collections.defaultdict(lambda: [0, 0, 0])
for r in json.load(open(os.path.join(RES, "tamper.json"))):
    a = agg[(r["system"], r["mutation"])]
    a[0] += r["trials"]; a[1] += r["rejected"]; a[2] += r["accepted_altered"]
kinds = [("substitute", "1-char substitution"), ("replay", "Replay earlier line"),
         ("reorder", "Swap adjacent lines"), ("drop_middle", "Delete inner line"),
         ("forge_append", "Append forged line"), ("truncate_tail", "Truncate last line")]
lines = []
for k, name in kinds:
    row = [name]
    for sysn in ["json_compact", "scap", "scap+auth"]:
        t, rej, alt = agg[(sysn, k)]
        row.append(f"{100 * rej / t:.1f}")
    lines.append(" & ".join(row) + "\\\\")
trials = agg[("scap+auth", "substitute")][0]
open(os.path.join(OUT, "tab_tamper.tex"), "w").write("\n".join(lines) + "\n")

# Lossless + forgery + speed + misc macros
L = json.load(open(os.path.join(RES, "lossless.json")))
F = json.load(open(os.path.join(RES, "forgery.json")))
SP = json.load(open(os.path.join(RES, "speed.json")))
wl_recs = sum(v["records"] for k, v in L.items() if not k.startswith("random") and "json" not in k)
wl_ok = sum(v["exact"] for k, v in L.items() if not k.startswith("random") and "json" not in k)
rnd_recs = sum(v["records"] for k, v in L.items() if k.startswith("random"))
rnd_ok = sum(v["exact"] for k, v in L.items() if k.startswith("random"))
rnd_streams = sum(v["streams"] for k, v in L.items() if k.startswith("random"))
rnd_err = sum(v["errors"] for k, v in L.items() if k.startswith("random"))


def ab(wl, key):
    return S["ablation"][f"{wl}/{key}"]["o200k_base"]["mean"]


M = {}
for wl in WL:
    W = wl.capitalize()
    t = S["tokens"]
    M[f"Red{W}"] = f"{t[f'{wl}/scap']['o200k_base_vs_json_compact_pct']['mean']:.1f}"
    M[f"RedAlias{W}"] = f"{t[f'{wl}/scap_alias']['o200k_base_vs_json_compact_pct']['mean']:.1f}"
    M[f"RedACCP{W}"] = f"{t[f'{wl}/accp_style']['o200k_base_vs_json_compact_pct']['mean']:.1f}"
    M[f"RedAACP{W}"] = f"{t[f'{wl}/aacp_style']['o200k_base_vs_json_compact_pct']['mean']:.1f}"
    M[f"NRec{W}"] = f"{t[f'{wl}/json_compact']['n_msgs']['mean']:.1f}"
    M[f"AuthOver{W}"] = f"{100 * (ab(wl, '+auth') / ab(wl, '+aliases') - 1):.1f}"
    M[f"AliasGain{W}"] = f"{100 * (1 - ab(wl, '+aliases') / ab(wl, '+delta')):.1f}"
    M[f"DeltaGain{W}"] = f"{100 * (1 - ab(wl, '+delta') / ab(wl, 'schema_only')):.1f}"
    M[f"BE{W}"] = f"{S['break_even'][f'{wl}/scap/json_compact/spec=True']['median']:g}"
    M[f"BytesJson{W}"] = f"{t[f'{wl}/json_compact']['bytes']['mean']:,.0f}"
    M[f"BytesScap{W}"] = f"{t[f'{wl}/scap']['bytes']['mean']:,.0f}"
    M[f"BytesRed{W}"] = f"{100 * (1 - t[f'{wl}/scap']['bytes']['mean'] / t[f'{wl}/json_compact']['bytes']['mean']):.1f}"
    nrec = t[f'{wl}/json_compact']['n_msgs']['mean']
    M[f"TagTokPerLine{W}"] = f"{(ab(wl, '+auth') - ab(wl, '+aliases')) / (nrec + 1):.2f}"
M["SpecTok"] = str(S["tokens"]["payroll/scap"]["o200k_base_spec_tokens"])
M["SpecTokCl"] = str(S["tokens"]["payroll/scap"]["cl100k_base_spec_tokens"])
M["LossWlRecords"] = f"{wl_recs:,}"
M["LossWlExact"] = f"{wl_ok:,}"
M["LossRndRecords"] = f"{rnd_recs:,}"
M["LossRndExact"] = f"{rnd_ok:,}"
M["LossRndStreams"] = f"{rnd_streams:,}"
M["LossRndErrors"] = str(rnd_err)
M["ForgeTrials"] = f"{F['trials']:,}"
M["ForgeAccepted"] = str(F["accepted"])
M["ForgeExpected"] = f"{F['expected']:.3f}"
M["TamperTrials"] = f"{trials:,}"
for r in SP:
    if r["workload"] == "payroll":
        key = {"schema_only": "Schema", "+delta": "Delta", "+aliases": "Alias",
               "+auth": "Auth", "json_compact_roundtrip": "Json"}[r["config"]]
        if r["enc_us_per_rec"] is not None:
            M[f"Enc{key}"] = f"{r['enc_us_per_rec']:.1f}"
        M[f"Dec{key}"] = f"{r['dec_us_per_rec']:.1f}"
with open(os.path.join(OUT, "macros.tex"), "w") as f:
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("\n".join(f"{k}={v}" for k, v in M.items()))
