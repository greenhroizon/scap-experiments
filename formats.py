"""Encoders for every format compared in the paper.

The AACP-style and ACCP-style encoders are our own re-implementations
"in the style of" the public Internet-Drafts draft-mackay-aacp-00 and
draft-benzing-accp-00. They are NOT the official implementations, they are
encode-only, and they omit draft features that do not apply to our records
(see the paper, Section VI-B). They exist to give a rough point of comparison.
"""
from __future__ import annotations

import json
import math

import scap


def _jsonable(v):
    """JSON cannot carry NaN/inf portably; our workloads contain none."""
    return v


def json_pretty(msgs, **_):
    return "\n".join(json.dumps(m, indent=2, ensure_ascii=False) for m in msgs)


def json_compact(msgs, **_):
    return "\n".join(json.dumps(m, separators=(",", ":"), ensure_ascii=False) for m in msgs)


def _nl_val(v):
    if v is None:
        return "none"
    if v is True:
        return "yes"
    if v is False:
        return "no"
    if isinstance(v, list):
        return "[" + ", ".join(_nl_val(x) for x in v) + "]" if v else "an empty list"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_nl_val(x)}" for k, x in v.items()) + "}"
    return str(v)


def natural_language(msgs, **_):
    """A fixed English template; not designed to be machine-decodable."""
    lines = []
    for i, m in enumerate(msgs):
        parts = [f"the {k.replace('_', ' ')} is {_nl_val(v)}" for k, v in m.items()]
        lines.append(f"Message {i + 1}: " + "; ".join(parts) + ".")
    return "\n".join(lines)


def _flat(v):
    """Value rendering shared by the style-of encoders."""
    if v is None:
        return "~"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    if isinstance(v, list):
        return "[" + ",".join(_flat(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{_flat(x)}" for k, x in v.items()) + "}"
    # Neither draft defines escaping for its delimiters; we backslash-escape.
    return str(v).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "\\n")


def aacp_style(msgs, domain="GEN", **_):
    """TASK|DOM|return:<sender>|aacp:1.1|key:value...  (draft-mackay-aacp-00 §4).
    TASK is the record's 'type', upper-cased; the sender becomes 'return'."""
    lines = []
    for m in msgs:
        task = str(m.get("type", "MSG")).upper()
        fields = [task, domain, f"return:{_flat(m.get('from', ''))}", "aacp:1.1"]
        for k, v in m.items():
            if k in ("type", "from"):
                continue
            fields.append(f"{k.lower()}:{_flat(v)}")
        lines.append("|".join(fields))
    return "\n".join(lines)


def accp_style(msgs, **_):
    """@agent>intent:operation{key:value|...}  (draft-benzing-accp-00 §3).
    agent = sender, intent = record 'type', operation fixed to 'put'.
    Optional metadata blocks, $tier references and registry defaults are
    not reproduced."""
    lines = []
    for m in msgs:
        body = "|".join(f"{k}:{_flat(v)}" for k, v in m.items() if k not in ("type", "from"))
        lines.append(f"@{m.get('from', 'agent')}>{m.get('type', 'msg')}:put{{{body}}}")
    return "\n".join(lines)


def scap_fmt(msgs, **opts):
    opts = {k: v for k, v in opts.items() if k in ("delta", "aliases", "auth_key")}
    return scap.encode_stream(msgs, **opts)


AUTH_KEY = bytes(range(32))

FORMATS = {
    "json_pretty": json_pretty,
    "json_compact": json_compact,
    "natural_language": natural_language,
    "aacp_style": aacp_style,
    "accp_style": accp_style,
    "scap": lambda m, **k: scap_fmt(m, delta=True),
    "scap_alias": lambda m, **k: scap_fmt(m, delta=True, aliases=True),
}

ABLATIONS = {
    "schema_only": dict(delta=False, aliases=False, auth_key=None),
    "+delta": dict(delta=True, aliases=False, auth_key=None),
    "+aliases": dict(delta=True, aliases=True, auth_key=None),
    "+auth": dict(delta=True, aliases=True, auth_key=AUTH_KEY),
}
