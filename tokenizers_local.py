"""Local OpenAI-style tokenizers (official tiktoken encodings).

The official rank files are normally downloaded from
openaipublic.blob.core.windows.net, which our build environment could not
reach. build_tokcache.py rebuilds them from the `tiktoken` npm package and
places them in tiktoken's own cache layout; tiktoken then verifies each file
against the SHA-256 it pins, so the vocabularies are byte-identical to the
official ones and tiktoken's own pattern and special-token definitions apply.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(HERE, "tokcache"))

import tiktoken  # noqa: E402

TOKENIZERS = ["cl100k_base", "o200k_base"]
_ENC = {}


def get(name):
    if name not in _ENC:
        _ENC[name] = tiktoken.get_encoding(name)
    return _ENC[name]


def count(text: str, name: str) -> int:
    return len(get(name).encode(text, disallowed_special=()))
