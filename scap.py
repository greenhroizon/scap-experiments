"""SCAP: Schema-Cached Agent Protocol (reference implementation, version 1).

SCAP is a line-oriented text encoding for a long-lived, ordered channel of
records (Python dicts with string keys) exchanged between two agents.

Mechanisms
----------
1. Schema caching: the first record of each key sequence ("shape") is sent as
   a definition line that carries the field names; later records of the same
   shape carry only the schema number and the values.
2. Delta coding: in a reference line, a field whose value equals the value of
   that field in the previous record of the same schema is left empty, and
   trailing empty fields are removed.
3. Implicit aliases (optional): every eligible top-level string value that is
   sent literally is appended to a table that both ends build in the same
   order; a later occurrence may be sent as ``~N`` (index into the table).
   No definition is ever transmitted.
4. Auth tag (optional): each line ends with ``#`` and 6 hex characters, the
   first 24 bits of HMAC-SHA256(key, "SCAP1" || counter || line). The counter
   is the 0-based index of the line on the channel, so a replayed, reordered
   or dropped line fails verification.

Wire format (one line per record, lines separated by LF)::

    stream   = header *(LF line)
    header   = "%S1" [" " flags]                ; flags: subset of "d", "a", "t"
    line     = body ["#" 6HEXDIG]               ; tag present iff flag t
    body     = defline / refline
    defline  = "@" sid ":" [names] ["|" values] ; first record of a shape
    refline  = sid ["|" values]                 ; later records of that shape
    names    = name *("," name)
    values   = field *("|" field)
    field    = "" / value                        ; "" means: same as before
    value    = scalar / list / dict / alias
    alias    = "~" 1*DIGIT
    list     = "[" [nvalue *("," nvalue)] "]"
    dict     = "{" [name ":" nvalue *("," name ":" nvalue)] "}"
    scalar   = "T" / "F" / "N" / int / float / special / string
    special  = "!inf" / "!-inf" / "!nan"

The header line is part of the stream and is counted in every measurement.
Supported value types: str, int, float, bool, None, list, dict (str keys).
Tuples, bytes, sets and dicts with non-string keys are rejected with
TypeError rather than silently converted.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["Encoder", "Decoder", "SCAPError", "AuthError", "encode_stream",
           "decode_stream", "TAG_HEX"]

TAG_HEX = 6                      # 24-bit tag
_TAG_BYTES = TAG_HEX // 2
_DOMAIN = b"SCAP1"

_INT_RE = re.compile(r"-?[0-9]+\Z")
_FLOAT_RE = re.compile(r"-?[0-9]+(\.[0-9]+)?(e[+-]?[0-9]+)?\Z")
# A bare (unquoted) string may not start with any of these characters,
# because they introduce numbers, quoted strings, containers, aliases or
# special floats.
_LEAD = set('"[{~!-+.0123456789')
_RESERVED_BARE = {"T", "F", "N"}
_TOP_ESC = {"\\": "\\\\", "|": "\\|", "\n": "\\n", "\r": "\\r"}
_NEST_ESC = dict(_TOP_ESC, **{",": "\\,", "]": "\\]", "}": "\\}", ":": "\\:"})
_UNESC = {"n": "\n", "r": "\r"}


class SCAPError(ValueError):
    """Malformed or out-of-sync SCAP input."""


class AuthError(SCAPError):
    """Auth tag missing or invalid (tampering, replay, reordering, loss)."""


# --------------------------------------------------------------------------
# Value encoding (canonical: equal values <=> equal encodings, see paper §IV)
# --------------------------------------------------------------------------

def _needs_quote(s: str) -> bool:
    return s == "" or s in _RESERVED_BARE or s[0] in _LEAD


def _enc_str(s: str, nested: bool) -> str:
    if _needs_quote(s):
        return json.dumps(s, ensure_ascii=False)
    table = _NEST_ESC if nested else _TOP_ESC
    if any(c in table for c in s):
        return "".join(table.get(c, c) for c in s)
    return s


def _enc_float(x: float) -> str:
    if math.isnan(x):
        return "!nan"
    if math.isinf(x):
        return "!inf" if x > 0 else "!-inf"
    r = repr(x)
    # repr never yields a bare integer for floats ("1.0", "1e+20"), so the
    # decoder can tell floats from ints by the presence of "." or "e".
    return r


def encode_value(v: Any, nested: bool = False) -> str:
    """Canonical SCAP encoding of one value (no aliasing)."""
    if v is None:
        return "N"
    if v is True:
        return "T"
    if v is False:
        return "F"
    t = type(v)
    if t is int:
        return str(v)
    if t is float:
        return _enc_float(v)
    if t is str:
        return _enc_str(v, nested)
    if t is list:
        return "[" + ",".join(encode_value(x, True) for x in v) + "]"
    if t is dict:
        parts = []
        for k, x in v.items():
            if type(k) is not str:
                raise TypeError(f"dict keys must be str, got {type(k).__name__}")
            parts.append(_enc_str(k, True) + ":" + encode_value(x, True))
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"unsupported type for SCAP: {t.__name__}")


# --------------------------------------------------------------------------
# Value parsing
# --------------------------------------------------------------------------

_JSON = json.JSONDecoder()


class _Parser:
    __slots__ = ("s", "i")

    def __init__(self, s: str, i: int = 0):
        self.s, self.i = s, i

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def expect(self, ch: str) -> None:
        if self.peek() != ch:
            raise SCAPError(f"expected {ch!r} at {self.i}, got {self.peek()!r}")
        self.i += 1

    def bare(self, stops: str) -> tuple[str, bool]:
        """Read a bare token up to an unescaped stop char. Returns
        (text, had_escape)."""
        out, s, i, esc = [], self.s, self.i, False
        while i < len(s):
            c = s[i]
            if c == "\\":
                if i + 1 >= len(s):
                    raise SCAPError("dangling escape")
                n = s[i + 1]
                out.append(_UNESC.get(n, n))
                i += 2
                esc = True
                continue
            if c in stops:
                break
            out.append(c)
            i += 1
        self.i = i
        return "".join(out), esc

    def quoted(self) -> str:
        try:
            val, end = _JSON.raw_decode(self.s, self.i)
        except json.JSONDecodeError as e:
            raise SCAPError(f"bad quoted string at {self.i}: {e}") from None
        if type(val) is not str:
            raise SCAPError("quoted token is not a string")
        self.i = end
        return val

    def name(self, stops: str) -> str:
        if self.peek() == '"':
            return self.quoted()
        txt, _ = self.bare(stops)
        if txt == "":
            raise SCAPError(f"empty name at {self.i}")
        return txt

    def value(self, nested: bool) -> Any:
        c = self.peek()
        stops = ",]}:" if nested else "|"
        if c == '"':
            return self.quoted()
        if c == "[":
            self.i += 1
            out: list = []
            if self.peek() == "]":
                self.i += 1
                return out
            while True:
                out.append(self.value(True))
                if self.peek() == ",":
                    self.i += 1
                    continue
                self.expect("]")
                return out
        if c == "{":
            self.i += 1
            d: dict = {}
            if self.peek() == "}":
                self.i += 1
                return d
            while True:
                k = self.name(",]}:")
                self.expect(":")
                if k in d:
                    raise SCAPError(f"duplicate key {k!r}")
                d[k] = self.value(True)
                if self.peek() == ",":
                    self.i += 1
                    continue
                self.expect("}")
                return d
        if c == "!":
            tok, _ = self.bare(stops)
            if tok == "!inf":
                return math.inf
            if tok == "!-inf":
                return -math.inf
            if tok == "!nan":
                return math.nan
            raise SCAPError(f"bad special {tok!r}")
        if c == "~":
            raise SCAPError("alias not allowed here")
        tok, esc = self.bare(stops)
        if tok == "":
            raise SCAPError(f"empty value at {self.i}")
        if not esc:
            if tok == "T":
                return True
            if tok == "F":
                return False
            if tok == "N":
                return None
            if _INT_RE.match(tok):
                return int(tok)
            if tok[0] in _LEAD:
                if _FLOAT_RE.match(tok):
                    return float(tok)
                raise SCAPError(f"bad number {tok!r}")
        elif tok[0] in _LEAD or tok in _RESERVED_BARE:
            raise SCAPError(f"non-canonical bare token {tok!r}")
        return tok


# --------------------------------------------------------------------------
# Channel state shared by encoder and decoder
# --------------------------------------------------------------------------

@dataclass
class Options:
    delta: bool = True
    aliases: bool = False
    auth_key: bytes | None = None
    alias_min_len: int = 4        # strings shorter than this are never tabled
    alias_max: int = 4096         # table stops growing at this size

    @property
    def flags(self) -> str:
        return ("d" if self.delta else "") + ("a" if self.aliases else "") + \
               ("t" if self.auth_key is not None else "")


def _tag(key: bytes, counter: int, body: str) -> str:
    mac = hmac.new(key, _DOMAIN + counter.to_bytes(8, "big") + body.encode("utf-8", "surrogatepass"),
                   hashlib.sha256).digest()
    return mac[:_TAG_BYTES].hex()


class _State:
    def __init__(self, opts: Options):
        self.opts = opts
        self.schemas: list[tuple[str, ...]] = []
        self.schema_ids: dict[tuple[str, ...], int] = {}
        self.prev: dict[int, list[str]] = {}       # sid -> canonical encodings
        self.alias_tab: list[str] = []
        self.alias_ids: dict[str, int] = {}
        self.counter = 0                           # lines sent/accepted so far

    def _eligible(self, v: Any) -> bool:
        return (self.opts.aliases and type(v) is str
                and len(v) >= self.opts.alias_min_len)

    def note_literal(self, v: Any) -> None:
        """Called for every top-level value that is sent literally."""
        if self._eligible(v) and v not in self.alias_ids \
                and len(self.alias_tab) < self.opts.alias_max:
            self.alias_ids[v] = len(self.alias_tab)
            self.alias_tab.append(v)


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------

class Encoder:
    """Stateful encoder for one direction of one channel."""

    def __init__(self, delta: bool = True, aliases: bool = False,
                 auth_key: bytes | None = None, alias_min_len: int = 4,
                 alias_max: int = 4096):
        self.st = _State(Options(delta, aliases, auth_key, alias_min_len, alias_max))
        self._header_done = False

    def header(self) -> str:
        """The stream header. Must be the first line sent."""
        self._header_done = True
        f = self.st.opts.flags
        return self._seal("%S1" + (" " + f if f else ""))

    def _seal(self, body: str) -> str:
        st = self.st
        if st.opts.auth_key is not None:
            body = body + "#" + _tag(st.opts.auth_key, st.counter, body)
        st.counter += 1
        return body

    def encode(self, msg: dict) -> str:
        if type(msg) is not dict:
            raise TypeError("a SCAP record must be a dict")
        if not self._header_done:
            raise SCAPError("call header() first")
        st = self.st
        keys = tuple(msg.keys())
        for k in keys:
            if type(k) is not str:
                raise TypeError("record keys must be str")
        vals = list(msg.values())
        canon = [encode_value(v) for v in vals]
        sid = st.schema_ids.get(keys)
        if sid is None:                                  # definition line
            sid = len(st.schemas)
            st.schemas.append(keys)
            st.schema_ids[keys] = sid
            names = ",".join(_enc_str(k, True) for k in keys)
            fields = []
            for v, c in zip(vals, canon):
                fields.append(self._maybe_alias(v, c))
            body = f"@{sid}:{names}" + ("|" + "|".join(fields) if fields else "")
        else:                                            # reference line
            prev = st.prev[sid]
            fields = []
            for v, c, p in zip(vals, canon, prev):
                if st.opts.delta and c == p:
                    fields.append("")
                else:
                    fields.append(self._maybe_alias(v, c))
            while fields and fields[-1] == "":
                fields.pop()
            body = str(sid) + ("|" + "|".join(fields) if fields else "")
        st.prev[sid] = canon
        return self._seal(body)

    def _maybe_alias(self, v: Any, canon: str) -> str:
        st = self.st
        if st.opts.aliases and type(v) is str:
            idx = st.alias_ids.get(v)
            if idx is not None:
                ref = f"~{idx}"
                if len(ref) < len(canon):
                    return ref
        st.note_literal(v)
        return canon


# --------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------

class Decoder:
    """Stateful decoder. Options are read from the header line; only the
    key must be supplied out of band."""

    def __init__(self, auth_key: bytes | None = None, alias_min_len: int = 4,
                 alias_max: int = 4096):
        self._key = auth_key
        self._amin, self._amax = alias_min_len, alias_max
        self.st: _State | None = None

    def _verify(self, line: str, counter: int, key: bytes) -> str:
        if len(line) < TAG_HEX + 1 or line[-TAG_HEX - 1] != "#":
            raise AuthError("missing auth tag")
        body, tag = line[:-TAG_HEX - 1], line[-TAG_HEX:]
        if not hmac.compare_digest(tag.encode("utf-8", "surrogatepass"),
                                   _tag(key, counter, body).encode("ascii")):
            raise AuthError(f"bad auth tag on line {counter}")
        return body

    def feed(self, line: str) -> dict | None:
        """Decode one line. Returns the record, or None for the header.
        On any error the decoder state is left unchanged."""
        if self.st is None:
            return self._header(line)
        st = self.st
        body = line
        if st.opts.auth_key is not None:
            body = self._verify(line, st.counter, st.opts.auth_key)
        rec, commit = self._parse(body)
        commit()
        st.counter += 1
        return rec

    def _header(self, line: str) -> None:
        body = line
        if self._key is not None:
            body = self._verify(line, 0, self._key)
        if body == "%S1":
            flags = ""
        elif body.startswith("%S1 "):
            flags = body[4:]
        else:
            raise SCAPError("bad header")
        if not set(flags) <= set("dat") or len(set(flags)) != len(flags):
            raise SCAPError("bad header flags")
        if ("t" in flags) != (self._key is not None):
            raise AuthError("auth flag and key presence disagree")
        self.st = _State(Options("d" in flags, "a" in flags,
                                 self._key if "t" in flags else None,
                                 self._amin, self._amax))
        self.st.counter = 1
        return None

    def _top_value(self, p: _Parser, new_literals: list) -> tuple[Any, str]:
        """Parse one non-empty top-level field; returns (value, canonical)."""
        st = self.st
        if p.peek() == "~":
            if not st.opts.aliases:
                raise SCAPError("alias used but aliases are off")
            p.i += 1
            m = re.compile(r"[0-9]+").match(p.s, p.i)
            if not m:
                raise SCAPError("bad alias")
            p.i = m.end()
            idx = int(m.group())
            # Literals earlier on the same line are already numbered.
            tab_len = len(st.alias_tab) + len(new_literals)
            if idx >= tab_len:
                raise SCAPError(f"alias ~{idx} undefined")
            v = st.alias_tab[idx] if idx < len(st.alias_tab) \
                else new_literals[idx - len(st.alias_tab)]
            return v, encode_value(v)
        start = p.i
        v = p.value(False)
        canon = encode_value(v)
        if p.s[start:p.i] != canon:
            raise SCAPError("non-canonical value encoding")
        if st._eligible(v) and v not in st.alias_ids and v not in new_literals \
                and len(st.alias_tab) + len(new_literals) < st.opts.alias_max:
            new_literals.append(v)
        return v, canon

    def _parse(self, body: str):
        st = self.st
        p = _Parser(body)
        new_literals: list[str] = []
        if p.peek() == "@":
            p.i += 1
            m = re.compile(r"[0-9]+").match(body, p.i)
            if not m:
                raise SCAPError("bad schema id")
            sid = int(m.group())
            if sid != len(st.schemas):
                raise SCAPError(f"schema id {sid} out of sequence")
            p.i = m.end()
            p.expect(":")
            names: list[str] = []
            if p.peek() not in ("|", ""):
                while True:
                    names.append(p.name(",|"))
                    if p.peek() == ",":
                        p.i += 1
                        continue
                    break
            keys = tuple(names)
            if len(set(keys)) != len(keys) or keys in st.schema_ids:
                raise SCAPError("duplicate field or schema")
            vals, canon = [], []
            for j in range(len(keys)):
                p.expect("|")
                v, c = self._top_value(p, new_literals)
                vals.append(v)
                canon.append(c)
            if p.i != len(body):
                raise SCAPError("trailing data")

            def commit():
                st.schemas.append(keys)
                st.schema_ids[keys] = sid
                st.prev[sid] = canon
                for lit in new_literals:
                    st.note_literal(lit)
            return dict(zip(keys, vals)), commit
        m = re.compile(r"[0-9]+").match(body)
        if not m:
            raise SCAPError("bad line")
        sid = int(m.group())
        if sid >= len(st.schemas):
            raise SCAPError(f"unknown schema {sid}")
        p.i = m.end()
        keys = st.schemas[sid]
        prev = st.prev[sid]
        vals, canon = [], []
        for j in range(len(keys)):
            if p.peek() == "":
                if not st.opts.delta and j < len(keys):
                    raise SCAPError("missing fields with delta off")
                c = prev[j]
                vals.append(_Parser(c).value(False))
                canon.append(c)
                continue
            p.expect("|")
            if p.peek() in ("|", ""):
                if not st.opts.delta:
                    raise SCAPError("empty field with delta off")
                c = prev[j]
                vals.append(_Parser(c).value(False))
                canon.append(c)
                continue
            v, c = self._top_value(p, new_literals)
            vals.append(v)
            canon.append(c)
        if p.i != len(body):
            raise SCAPError("trailing data")

        def commit():
            st.prev[sid] = canon
            for lit in new_literals:
                st.note_literal(lit)
        return dict(zip(keys, vals)), commit


# --------------------------------------------------------------------------
# Convenience helpers
# --------------------------------------------------------------------------

def encode_stream(msgs: Iterable[dict], **opts) -> str:
    enc = Encoder(**opts)
    lines = [enc.header()] + [enc.encode(m) for m in msgs]
    return "\n".join(lines)


def decode_stream(text: str, auth_key: bytes | None = None, **kw) -> list[dict]:
    dec = Decoder(auth_key=auth_key, **kw)
    out = []
    for line in text.split("\n"):
        r = dec.feed(line)
        if r is not None:
            out.append(r)
    return out
