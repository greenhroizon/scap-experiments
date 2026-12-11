"""Rebuild tiktoken rank files from the npm `tiktoken` package.

Usage: npm pack tiktoken@1 && tar xzf tiktoken-*.tgz
       python3 build_tokcache.py package/encoders
tiktoken checks the result against its pinned SHA-256 on first use.
"""
import hashlib, json, os, sys

URL = "https://openaipublic.blob.core.windows.net/encodings/{}.tiktoken"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokcache")
os.makedirs(out, exist_ok=True)
for name in ["cl100k_base", "o200k_base"]:
    d = json.load(open(os.path.join(sys.argv[1], f"{name}.json")))
    ranks = {}
    for line in d["bpe_ranks"].split("\n"):
        if line:
            _, off, *toks = line.split(" ")
            for i, t in enumerate(toks):
                ranks[t] = int(off) + i
    data = "".join(f"{t} {r}\n" for t, r in sorted(ranks.items(), key=lambda x: x[1])).encode()
    key = hashlib.sha1(URL.format(name).encode()).hexdigest()
    open(os.path.join(out, key), "wb").write(data)
    print(name, len(ranks), hashlib.sha256(data).hexdigest())
