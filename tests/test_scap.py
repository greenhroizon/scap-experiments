import itertools
import math
import os
import sys

import pytest
from hypothesis import given, settings, strategies as st, HealthCheck

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scap  # noqa: E402
from scap import Encoder, Decoder, SCAPError, AuthError, encode_stream, decode_stream  # noqa: E402

KEY = b"k" * 32
OPTS = [dict(delta=d, aliases=a, auth_key=k)
        for d, a, k in itertools.product([False, True], [False, True], [None, KEY])]


def same(a, b):
    """Strict structural equality: types must match, NaN equals NaN,
    -0.0 differs from 0.0, key order matters."""
    if type(a) is not type(b):
        return False
    if type(a) is float:
        if math.isnan(a):
            return math.isnan(b)
        return a == b and math.copysign(1, a) == math.copysign(1, b)
    if type(a) is list:
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if type(a) is dict:
        return list(a.keys()) == list(b.keys()) and all(same(a[k], b[k]) for k in a)
    return a == b


def rt(msgs, **o):
    text = encode_stream(msgs, **o)
    out = decode_stream(text, auth_key=o.get("auth_key"))
    assert len(out) == len(msgs)
    for m, r in zip(msgs, out):
        assert same(m, r), (m, r, text)
    return text


# ---------------------------------------------------------------- examples

def test_worked_example():
    msgs = [
        {"op": "pay", "emp": "E-1001", "amount": 4200, "currency": "EUR", "ok": True},
        {"op": "pay", "emp": "E-1002", "amount": 4200, "currency": "EUR", "ok": True},
        {"op": "pay", "emp": "E-1003", "amount": 3900.5, "currency": "EUR", "ok": False},
        {"status": "done", "count": 3},
    ]
    text = rt(msgs)
    assert text.split("\n") == [
        "%S1 d",
        "@0:op,emp,amount,currency,ok|pay|E-1001|4200|EUR|T",
        "0||E-1002",
        "0||E-1003|3900.5||F",
        "@1:status,count|done|3",
    ]


def test_alias_example():
    msgs = [{"who": "incident-commander", "note": "paged"},
            {"who": "database-oncall", "note": "paged"},
            {"who": "incident-commander", "note": "acked"}]
    text = rt(msgs, aliases=True)
    assert text.split("\n")[-1] == "0|~0|acked"


def test_alias_same_line():
    msgs = [{"a": "repeated-value", "b": "repeated-value"}]
    text = rt(msgs, aliases=True)
    assert text.split("\n")[1] == "@0:a,b|repeated-value|~0"


def test_types_and_edge_values():
    msgs = [{"s": "", "t": "T", "n": "N", "num": "123", "neg": "-5", "f": 1.0, "i": 1,
             "big": 10 ** 40, "nan": math.nan, "inf": math.inf, "ninf": -math.inf,
             "nz": -0.0, "e": 1e-300, "b": False, "none": None,
             "pipe": "a|b\\c\nd\re", "tilde": "~3", "hash": "x#abcdef",
             "lst": [1, "a,b", [], {}, None, [True, "x]y"], "", "T"],
             "dct": {"k:1": "v}", "": 0, "n": {"deep": [1.5, "!nan"]}},
             "uni": "naïve 日本   \x00"}]
    rt(msgs)
    for o in OPTS:
        rt(msgs + msgs, **o)


def test_key_order_and_shapes_distinct():
    rt([{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1, "b": 2}, {}, {}, {"": 1}])


def test_unsupported_types():
    for bad in [(1, 2), b"x", {1, 2}, {1: "x"}]:
        with pytest.raises(TypeError):
            e = Encoder(); e.header(); e.encode({"v": bad})


def test_delta_trailing_cut():
    text = encode_stream([{"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 2, "c": 3},
                          {"a": 9, "b": 2, "c": 3}])
    assert text.split("\n")[2:] == ["0", "0|9"]


def test_no_delta_sends_all():
    text = rt([{"a": 1, "b": 2}, {"a": 1, "b": 2}], delta=False)
    assert text.split("\n")[2] == "0|1|2"


# ---------------------------------------------------------------- injection

INJECT = ["x\n@0:evil|1", "|0|", "x|y", "@1:a", "~0", "0|1", "#abcdef", "\\|", "\\",
          "]", "}", ",", ":", "\"", "\"unterminated", "%S1 t"]


@pytest.mark.parametrize("payload", INJECT)
def test_injection_payloads_stay_in_one_field(payload):
    for o in OPTS:
        msgs = [{"a": payload, "b": [payload], "c": {payload: payload}}] * 2
        text = rt(msgs, **o)
        assert len(text.split("\n")) == 3


# ---------------------------------------------------------------- auth

def _stream(n=20):
    return [{"id": i, "who": "agent-%d" % (i % 3), "v": i * 1.5} for i in range(n)]


def test_auth_roundtrip_and_tag_format():
    text = rt(_stream(), auth_key=KEY, aliases=True)
    for line in text.split("\n"):
        assert line[-7] == "#" and all(c in "0123456789abcdef" for c in line[-6:])


def test_wrong_key_rejected():
    text = encode_stream(_stream(), auth_key=KEY)
    with pytest.raises(AuthError):
        decode_stream(text, auth_key=b"x" * 32)


def test_replay_reorder_drop_detected():
    lines = encode_stream(_stream(), auth_key=KEY).split("\n")
    variants = {
        "replay": lines[:6] + [lines[3]] + lines[6:],
        "reorder": lines[:4] + [lines[5], lines[4]] + lines[6:],
        "drop": lines[:4] + lines[5:],
    }
    for name, v in variants.items():
        with pytest.raises(AuthError):
            decode_stream("\n".join(v), auth_key=KEY)


def test_bitflip_detected_everywhere():
    lines = encode_stream(_stream(5), auth_key=KEY).split("\n")
    for li, line in enumerate(lines):
        for ci in range(len(line)):
            c = line[ci]
            repl = "0" if c != "0" else "1"
            bad = lines[:li] + [line[:ci] + repl + line[ci + 1:]] + lines[li + 1:]
            with pytest.raises(SCAPError):
                decode_stream("\n".join(bad), auth_key=KEY)


def test_state_unchanged_after_rejected_line():
    enc = Encoder(auth_key=KEY, aliases=True)
    lines = [enc.header()] + [enc.encode(m) for m in _stream(6)]
    dec = Decoder(auth_key=KEY)
    for l in lines[:3]:
        dec.feed(l)
    with pytest.raises(AuthError):
        dec.feed(lines[3][:-1] + ("0" if lines[3][-1] != "0" else "1"))
    for l in lines[3:]:
        dec.feed(l)


def test_header_flag_mismatch():
    text = encode_stream(_stream(), auth_key=KEY)
    with pytest.raises(SCAPError):
        decode_stream(text)  # receiver has no key
    with pytest.raises(AuthError):
        decode_stream(encode_stream(_stream()), auth_key=KEY)


# ---------------------------------------------------------------- property

text_st = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=12)
scalar = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=True),
                   text_st, st.sampled_from(["", "T", "F", "N", "~1", "!nan", "1.0", "-",
                                             "a|b", "x\ny", "[x]", "{}", "longer-repeated"]))
value = st.recursive(scalar, lambda c: st.one_of(st.lists(c, max_size=4),
                                                 st.dictionaries(text_st, c, max_size=4)),
                     max_leaves=10)
keys = st.lists(st.sampled_from(["a", "b", "c", "d", "", "x|y", "k:1"]),
                unique=True, max_size=4)
record = keys.flatmap(lambda ks: st.fixed_dictionaries({k: value for k in ks}))
# Records drawn from a small pool so that schemas, deltas and aliases repeat.
stream = st.lists(record, min_size=1, max_size=6).flatmap(
    lambda pool: st.lists(st.sampled_from(pool), max_size=15).map(
        lambda picks: picks + pool))


@settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck))
@given(stream, st.sampled_from(OPTS))
def test_property_roundtrip(msgs, o):
    rt(msgs, **o)


@settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck))
@given(stream, st.sampled_from(OPTS), st.data())
def test_property_mutation_never_crashes_uncontrolled(msgs, o, data):
    """Any single-character mutation either raises SCAPError or decodes;
    with auth on it must raise."""
    lines = encode_stream(msgs, **o).split("\n")
    li = data.draw(st.integers(0, len(lines) - 1))
    line = lines[li]
    if not line:
        return
    ci = data.draw(st.integers(0, len(line) - 1))
    ch = data.draw(st.characters(blacklist_categories=("Cs",)).filter(lambda c: c != line[ci]))
    lines[li] = line[:ci] + ch + line[ci + 1:]
    try:
        decode_stream("\n".join(lines), auth_key=o["auth_key"])
    except SCAPError:
        return
    assert o["auth_key"] is None, "auth accepted a mutation"
