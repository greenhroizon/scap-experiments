"""Generate the SCAP v1 language specification (spec/scap_spec.tex).

All examples and test vectors are produced by running scap.py, so the
document cannot drift from the implementation it describes.
"""
import json
import math
import os

import scap
from formats import FORMATS, AUTH_KEY

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "spec")
os.makedirs(OUT, exist_ok=True)


def lst(text):
    return "\\begin{lstlisting}\n" + text + "\n\\end{lstlisting}\n"


def vec(title, msgs, **opts):
    j = "\n".join(json.dumps(m, ensure_ascii=False) for m in msgs)
    s = scap.encode_stream(msgs, **opts)
    out = scap.decode_stream(s, auth_key=opts.get("auth_key"))
    assert len(out) == len(msgs)
    o = ", ".join(f"{k}={'key' if k == 'auth_key' and v else v}" for k, v in opts.items()) or "defaults"
    return (f"\\paragraph{{{title}}} Options: \\texttt{{{o.replace('_', chr(92) + '_')}}}.\n"
            "Input records (JSON):\n" + lst(j) + "Encoded stream:\n" + lst(s))


V = []
V.append(vec("V1: schema caching and delta coding", [
    {"op": "pay", "emp": "E-1001", "amount": 4200, "currency": "EUR", "ok": True},
    {"op": "pay", "emp": "E-1002", "amount": 4200, "currency": "EUR", "ok": True},
    {"op": "pay", "emp": "E-1003", "amount": 3900.5, "currency": "EUR", "ok": False},
    {"status": "done", "count": 3}]))
V.append(vec("V2: same records without delta coding", [
    {"op": "pay", "emp": "E-1001", "amount": 4200},
    {"op": "pay", "emp": "E-1002", "amount": 4200}], delta=False))
V.append(vec("V3: implicit aliases", [
    {"who": "incident-commander", "note": "paged"},
    {"who": "database-oncall", "note": "paged"},
    {"who": "incident-commander", "note": "acked"}], aliases=True))
V.append(vec("V4: alias to a literal earlier on the same line",
             [{"a": "repeated-value", "b": "repeated-value"}], aliases=True))
V.append(vec("V5: value types and quoting", [
    {"s": "plain text", "empty": "", "t_str": "T", "num_str": "123", "int": 7,
     "float": 1.0, "neg": -0.0, "big": 10 ** 20, "inf": math.inf, "nan": math.nan,
     "none": None, "bool": False, "tilde": "~3"}]))
V.append(vec("V6: escaping and nesting", [
    {"pipe": "a|b", "newline": "line1\nline2", "backslash": "C:\\tmp",
     "list": ["x,y", "z]", 1, [True, None]], "obj": {"k:1": "v}", "n": {"deep": [1.5]}}}]))
V.append(vec("V7: auth tag (key = bytes 0..31)", [
    {"id": 1, "who": "agent-a"}, {"id": 2, "who": "agent-a"}], auth_key=AUTH_KEY))

reader = open(os.path.join(HERE, "specs", "scap.txt")).read()
sample = [{"type": "alert", "from": "monitor-agent", "id": "AL-1", "sev": "sev2", "value": 12.5},
          {"type": "alert", "from": "monitor-agent", "id": "AL-2", "sev": "sev2", "value": 80.0}]
style = ""
for f in ["json_pretty", "json_compact", "natural_language", "aacp_style", "accp_style"]:
    style += f"\\paragraph{{{f.replace('_', chr(92) + '_')}}}\n" + lst(FORMATS[f](sample, domain="OPS"))

doc = r"""\documentclass[10pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern,listings,booktabs,xcolor,amsmath}
\usepackage[hidelinks]{hyperref}
\lstset{basicstyle=\ttfamily\small,columns=fullflexible,breaklines=true,frame=single,
  keepspaces=true,showstringspaces=false,literate={~}{{\textasciitilde}}1}
\title{SCAP Version 1 Language Specification\\\large Schema-Cached Agent Protocol: rules as implemented and tested}
\author{Nishant Tyagi}
\date{Generated from the reference implementation \texttt{scap.py}}
\begin{document}
\maketitle
\begin{abstract}
This document specifies the SCAP version 1 wire format exactly as implemented by the
reference encoder and decoder (\texttt{scap.py}) and as used in every experiment of the
accompanying paper. The key words MUST, MUST NOT, SHOULD and MAY are used in the sense of
RFC~2119. All examples in Section~\ref{sec:vectors} were produced by running the
reference implementation when this document was generated.
\end{abstract}
\tableofcontents

\section{Model}
\begin{itemize}
\item A \textbf{channel} is one direction of an ordered, reliable stream of text lines from
one sender to one receiver. Each direction of a conversation is a separate channel.
\item A \textbf{record} is a mapping from strings to values. Its \textbf{shape} is the ordered
tuple of its keys. Key order is significant and preserved.
\item A \textbf{value} is one of: string (valid Unicode, no lone surrogates), integer
(arbitrary size), IEEE-754 double (including $\pm\infty$ and NaN), boolean, null, list of
values, or mapping from strings to values. Encoders MUST reject anything else (tuples,
bytes, sets, non-string keys) instead of converting it.
\item Lines are separated by a single LF (U+000A). A line never contains a raw LF.
\end{itemize}

\section{Grammar}
\begin{lstlisting}
stream  = header *(LF line)
header  = "%S1" [SP flags] [tag]   ; flags: each of d, a, t at most once
line    = (defline / refline) [tag]
tag     = "#" 6HEXDIG              ; lower-case hex; present iff flag t
defline = "@" sid ":" [names] *("|" value)
refline = sid *("|" [field])        ; empty field = unchanged (delta)
sid     = 1*DIGIT
names   = name *("," name)
field   = value / alias
alias   = "~" 1*DIGIT               ; top-level fields only, flag a only
value   = "T" / "F" / "N" / int / float / special
        / quoted / bare / list / dict
int     = ["-"] 1*DIGIT
float   = ["-"] 1*DIGIT ["." 1*DIGIT] ["e" ["+" / "-"] 1*DIGIT]
          ; must contain "." or "e"
special = "!inf" / "!-inf" / "!nan"
quoted  = JSON string (RFC 8259), non-ASCII written literally
bare    = see Section 3.2
list    = "[" [value *("," value)] "]"
dict    = "{" [name ":" value *("," name ":" value)] "}"
name    = quoted / bare
\end{lstlisting}

\section{Values}
\subsection{Canonical encoding}
Every value has exactly one encoding. Encoders MUST produce it and decoders MUST reject any
other spelling (for example \texttt{"\textbackslash u0041"} for \texttt{"A"}).
\begin{center}\begin{tabular}{@{}ll@{}}\toprule
Value & Encoding\\\midrule
true / false / null & \texttt{T} / \texttt{F} / \texttt{N}\\
integer & decimal, optional leading \texttt{-}\\
float & shortest round-trip form (Python \texttt{repr}); always contains \texttt{.} or \texttt{e}\\
$+\infty$, $-\infty$, NaN & \texttt{!inf}, \texttt{!-inf}, \texttt{!nan}\\
string & bare (3.2) if allowed, otherwise a JSON string\\
list & \texttt{[}$v_1$\texttt{,}\dots\texttt{]}, elements in nested context\\
mapping & \texttt{\{}$k_1$\texttt{:}$v_1$\texttt{,}\dots\texttt{\}}, keys and values in nested context\\
\bottomrule\end{tabular}\end{center}

\subsection{Bare and quoted strings}
A string MUST be written as a JSON string if any of these hold: it is empty; it equals
\texttt{T}, \texttt{F} or \texttt{N}; or its first character is one of
\texttt{"} \texttt{[} \texttt{\{} \texttt{\textasciitilde} \texttt{!} \texttt{-} \texttt{+} \texttt{.}
or a digit. Otherwise it is written bare, with these characters escaped by a backslash:
\begin{itemize}
\item top level (a field of a line): \texttt{\textbackslash} $\to$ \texttt{\textbackslash\textbackslash},
\texttt{|} $\to$ \texttt{\textbackslash|}, LF $\to$ \texttt{\textbackslash n}, CR $\to$ \texttt{\textbackslash r};
\item nested (inside a list or mapping, and every field name): additionally
\texttt{,} \texttt{]} \texttt{\}} \texttt{:} are written \texttt{\textbackslash,} \texttt{\textbackslash]}
\texttt{\textbackslash\}} \texttt{\textbackslash:}.
\end{itemize}
A bare string therefore never contains a raw delimiter of its context, and a decoder
reads it up to the first unescaped delimiter.

\subsection{Type recognition (decoder)}
After an unescaped bare token is read: \texttt{T}/\texttt{F}/\texttt{N} are constants;
\texttt{-?[0-9]+} is an integer; a token starting with a digit or \texttt{-} that matches
the float rule is a float; any other token starting with a reserved first character is an
error; everything else is a string. A token that contained escapes is always a string.

\section{Header}
The first line of every stream is the header \texttt{\%S1}, optionally followed by a space
and flags: \texttt{d} (delta coding on), \texttt{a} (aliases on), \texttt{t} (auth tags on).
The decoder configures itself from the header. If the header has \texttt{t} the receiver
MUST have the key; if the receiver has a key and the header lacks \texttt{t}, the decoder
MUST reject the stream.

\section{Schema caching}
Both ends keep a list of shapes, initially empty.
\begin{enumerate}
\item If a record's shape is not in the list, the sender appends it and writes a
\textbf{definition line}: \texttt{@}$s$\texttt{:}$k_1$\texttt{,}\dots\texttt{,}$k_n$ followed by
\texttt{|}$v_i$ for every field, where $s$ is the shape's index (0-based).
\item Otherwise it writes a \textbf{reference line}: $s$ followed by the fields.
\item A decoder MUST reject a definition whose $s$ is not the current list length, a
definition of a shape already in the list, duplicate field names, and a reference to an
unknown $s$.
\item A definition line never uses delta coding; all $n$ values are present.
\end{enumerate}

\section{Delta coding (flag d)}
For each shape both ends store the canonical encodings of the last record of that shape.
In a reference line, field $i$ MUST be left empty if and only if its canonical encoding
equals the stored one for field $i$; trailing empty fields MUST be removed (so
\texttt{0} alone repeats the previous record of shape 0 exactly). Records of other shapes
in between do not affect the comparison. Without flag \texttt{d}, every field is written
and an empty field is an error.

\section{Implicit aliases (flag a)}
Both ends keep an alias table, initially empty, of at most 4096 strings.
\begin{enumerate}
\item A top-level string value is \emph{eligible} if it has at least 4 characters.
\item Whenever an eligible string is sent \emph{literally} (not as an alias, not elided by
delta) and is not yet in the table, it is appended, in wire order, including earlier
fields of the same line, until the table holds 4096 entries.
\item The sender MAY write a later occurrence as \texttt{\textasciitilde}$N$ (the table index)
when that is strictly shorter than the literal encoding; the reference encoder always does.
\item Aliases never appear inside lists or mappings or as field names. A decoder MUST reject
an alias to an index not yet defined, and any alias when flag \texttt{a} is off.
\end{enumerate}
No alias definition is ever transmitted: the table is a function of the lines.

\section{Auth tag (flag t)}
With flag \texttt{t}, every line including the header ends with \texttt{\#} and a tag
\[ \mathrm{tag} = \mathrm{hex}\Big(\mathrm{HMAC\text{-}SHA256}\big(K,\ \texttt{SCAP1} \,\|\, \mathrm{u64be}(c) \,\|\, \mathrm{UTF8}(\mathrm{body})\big)[0..3]\Big) \]
where $c$ is the 0-based position of the line in the stream (the header is 0) and body is
the line without \texttt{\#} and the tag. The receiver MUST verify each line with its own
expected $c$, in constant time, before parsing it. On any error the decoder MUST leave its
state unchanged; applications SHOULD then close the channel. Each session and each
direction MUST use its own key (the tag binds no session or direction identifier).

\section{Decoder errors}
A decoder MUST reject: a malformed header; unknown or repeated flags; a missing or wrong
tag; a non-canonical value; an undefined alias; a schema number out of sequence;
trailing data after the last field; a dangling backslash; duplicate keys in a mapping.

\section{Security considerations}
The 24-bit tag detects corruption and casual tampering. A random tag verifies with
probability $2^{-24}$; an attacker who may retry without limit succeeds after about
$2^{23}$ attempts on average, so receivers SHOULD close the channel on the first failure.
Truncation of the final lines is not detected. SCAP gives no confidentiality. A valid tag
proves only that a key holder produced the line, not that its content is safe for an LLM to
read.

\section{Reader specification given to LLMs}
In the reading-accuracy experiments, the following text precedes every SCAP transcript
(its token cost is counted):
""" + lst(reader.strip()) + r"""

\section{Baseline formats used in testing}
For reference, the same two records in each baseline format. The AACP-style and ACCP-style
formats are our own re-implementations in the style of draft-mackay-aacp-00 and
draft-benzing-accp-00, not the official protocols.
""" + style + r"""

\section{Test procedure}
\begin{itemize}
\item \textbf{Unit and property tests} (\texttt{tests/test\_scap.py}): worked examples,
all value types and edge values, escaping and injection payloads, all eight option
combinations, wrong key, replay/reorder/drop, every single-character flip, state
unchanged after rejection, and Hypothesis-generated random streams.
\item \textbf{Losslessness}: decode(encode($x$)) must equal $x$ with identical types, key
order, sign of zero and NaN-ness.
\item \textbf{Tamper trials}: 1-character substitution, replay of an earlier line, swap of
adjacent lines, deletion of an inner line, appended forged line with a random tag, and
truncation of the last line.
\item \textbf{Workloads}: seeded synthetic payroll, incident and research workflows
(\texttt{workloads.py}).
\end{itemize}

\section{Test vectors}
\label{sec:vectors}
""" + "\n".join(V) + r"""
\end{document}
"""
open(os.path.join(OUT, "scap_spec.tex"), "w").write(doc)
print("wrote spec/scap_spec.tex")
