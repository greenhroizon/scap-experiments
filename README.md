# SCAP: Schema-Cached Agent Protocol (reference implementation + paper)

**To run everything on your computer and get a results PDF, see README_RUN.md (`python run_all.py`).**

- `scap.py`: encoder/decoder (schema cache, delta coding, implicit aliases, 24-bit counter-bound HMAC tag)
- `tests/test_scap.py`: unit + property tests (`python3 -m pytest -q tests`)
- `formats.py`: baselines (pretty/compact JSON, NL template, AACP-style and ACCP-style re-implementations; NOT the official protocols)
- `workloads.py`: three synthetic workflows (payroll, incident, research), seeded
- `specs/`: reader-facing format specifications (their token cost is measured)
- `run_experiments.py`: all offline experiments -> `results/*.json`
- `make_tables.py`, `make_figures.py`: LaTeX tables/macros and PDF figures from results
- `api_experiments.py`: provider token counts and LLM reading-accuracy study (Gemini, Claude, OpenAI-compatible; keys from env vars)
- `providers.py`: provider clients; keys only from OPENROUTER_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY (+ OPENAI_BASE_URL)
- `run_all.py`: one command for all experiments (OpenRouter free models) -> results PDF + zip
- `analyze_api.py`, `make_report.py`: LLM results analysis (Wilson CIs, strata, McNemar) and the results PDF
- `scap_dashboard.py`: live terminal demo dashboard (`python3 scap_dashboard.py --llm gemini:gemini-3.5-flash-lite`; offline without --llm)
- `make_spec.py` -> `spec/scap_spec.pdf`: SCAP v1 language specification with generated test vectors
- `build_tokcache.py`, `tokenizers_local.py`: offline tiktoken vocabularies (SHA-256 verified by tiktoken)
- `paper/`: IEEE LaTeX source (`main.tex`, `refs.bib`), compiled `main.pdf`

Reproduce:
```
pip install tiktoken numpy scipy matplotlib pytest hypothesis rich
npm pack tiktoken@1 && tar xzf tiktoken-*.tgz && python3 build_tokcache.py package/encoders
python3 -m pytest -q tests
python3 run_experiments.py --seeds 10 --tamper-trials 2000
python3 make_tables.py && python3 make_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
