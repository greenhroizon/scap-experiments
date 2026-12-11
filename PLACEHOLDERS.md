# Placeholders to fill before submission

Measured in this draft (no action needed unless you change code or workloads): token counts with
cl100k_base/o200k_base, bytes, ablation, break-even (spec included), losslessness, tamper/replay
detection, forgery trials, encode/decode speed. All come from results/*.json via make_tables.py.

## Needs real data (red [RESULT: ...] or superscript P in the PDF)
1. Provider token counts (Gemini countTokens; Anthropic count_tokens if a key is added) per workload and format, with model ID (Sec. V-C, VI-A).
   Run: `python3 api_experiments.py count --provider gemini:<model>`
2. LLM reading accuracy: exact match per format and model with Wilson 95% CIs (Sec. VI-G).
3. Reading accuracy per SCAP stratum: literal vs delta-elided vs alias (Sec. VI-G).
4. Input tokens per correct answer, spec included, per format (Sec. VI-G).
   Items 2-4: `python3 api_experiments.py read --provider gemini:<model> --seeds 0 1 2 --questions 50`
5. Model IDs and versions, effort settings, dates of runs (Sec. V-E).
6. Paired significance test between formats on shared questions (Sec. V-F) - add analysis once item 2 exists.
7. Real agent logs: description, provenance, size, licence, and all metrics on them (Sec. V-A, VIII).
8. LLM susceptibility to SCAP-shaped text inside values (Sec. IV).
9. Break-even with the auth tag on (Sec. VI-C) - can be computed offline; not done in this draft.

## Needs author input
10. Author is Nishant Tyagi; [AFFILIATION AND E-MAIL] still needed (title block).
11. [CODE URL / archive DOI] (Sec. X).
12. [CITATION NEEDED] peer-reviewed study of token cost in multi-agent LLM systems (Sec. II) - or delete the sentence.
13. [CITATION NEEDED] provider documentation on prompt caching (Sec. VII).
14. Remove the red "Draft status" box under the abstract.

## Worth re-checking before submission
- ACCP/AACP drafts may have new revisions (AACP was at -03, June 2026, when checked).
- KQML entry has no page numbers (not verified); FIPA SC00061G year given as 2002.
