# Running the SCAP experiments on your own computer

One command runs everything and writes a results PDF. You need Python 3.10 or
newer and an OpenRouter API key (free models cost nothing).

## 1. Install

```
cd scap
python -m pip install -r requirements.txt
```

On macOS/Linux use `python3` if `python` is Python 2.

## 2. Set your OpenRouter key (never put it in a file you share)

Create a key at https://openrouter.ai/settings/keys, then in the same terminal:

| System | Command |
|---|---|
| Windows (PowerShell) | `$env:OPENROUTER_API_KEY="sk-or-..."` |
| Windows (cmd) | `set OPENROUTER_API_KEY=sk-or-...` |
| macOS / Linux | `export OPENROUTER_API_KEY="sk-or-..."` |

The key is read from this variable only. It is never printed or written to the results.

## 3. Run

```
python run_all.py
```

While it runs you see live progress: a header for each of the 6 steps, a
timer for the offline steps, and during the LLM test one progress bar per model
plus a total, with completed/total requests, time left, accuracy so far and
error count.

What it does (about 5 minutes offline, then the LLM part):

1. Unit tests (32) and the offline experiments: tokens, ablation, break-even,
   tamper detection, losslessness, speed. tiktoken files are already in `tokcache/`.
2. Picks 2 working free models on OpenRouter (different vendors) and runs the
   reading test: 3 workloads x 3 seeds x 4 questions x 7 formats x 2 conditions
   = 504 requests per model, 1,008 in total, at 16 requests per minute
   (about 65 minutes).
3. Writes `results/SCAP_results_<date>.pdf` and `SCAP_results_<date>.zip`.

**Send back both files**: the PDF and the zip (the zip has the raw answers, which
lets every number in the paper be checked).

## OpenRouter free-model limits

Free models allow 20 requests per minute and **50 requests per day** if the
account has bought less than 10 credits in total, or **1,000 per day** after
buying at least 10 credits (the requests to `:free` models still cost nothing).
See https://openrouter.ai/docs/api/reference/limits.

* With 1,000/day, the default run finishes in one day.
* With 50/day it would take about 20 days. Either add 10 credits, or run a
  smaller study, for example one model and 2 questions:
  `python run_all.py --n-models 1 --questions 2` (252 requests, about 5 days).

When the daily limit is reached the script stops cleanly and still builds the
PDF from what it has. Run the **same command** again the next day: it skips
finished work and continues. Do not change `--questions` or `--seeds` between
runs.

## Run it unattended until it finishes (24/7 mode)

```
python run_all.py --models meta/muse-ember-1.1:free --until-done
```

`--until-done` keeps going by itself. When the daily limit is hit it waits 60 minutes
(`--retry-minutes` to change) and tries again, over and over, until every request has an
answer. Requests that fail for other reasons are retried as well. Then it runs the
analysis, builds the PDF and zip, and writes `results/ALL_DONE.txt`. Answers already
collected are kept. Models not named in `--models` (for example an earlier nemotron
run) are left out of the analysis.

The computer must stay on and awake, with the terminal running:

* **Linux:** run it inside tmux so it survives closing the window:
  `tmux new -s scap`, then `export OPENROUTER_API_KEY=...` and the command above inside it.
  Detach with Ctrl+B then D; come back with `tmux attach -t scap`. To stop sleep:
  `systemd-inhibit --what=sleep:idle python3 run_all.py --models meta/muse-ember-1.1:free --until-done`.
* **macOS:** `caffeinate -i python3 run_all.py --models meta/muse-ember-1.1:free --until-done`
* **Windows:** Settings > System > Power > Sleep: Never, keep the window open, and run the
  command in PowerShell.

Only one copy may run at a time. Stop any running copy (Ctrl+C) before starting another.

## Run 2 (current defaults)

`run_all.py` now runs "run2": 8 questions per workload and seed (72 per format and
condition), an output limit of 16,384 tokens for every format, 8 formats (the 7 before plus
`scap_guided`: SCAP with a longer spec that explains how to look a value up), and in the
GitHub workflow two free models (`meta/muse-ember-1.1:free`, `google/gemma-4-31b-it:free`).
That is 1,152 requests per model. Run-2 results go to files ending in `__run2` and do not
mix with the first run. Change models with the repository variable `SCAP_MODELS`.

## Run it in the cloud for free (no laptop needed): GitHub Actions

The folder includes `.github/workflows/scap.yml`. In a **private** GitHub repository it runs
every hour on GitHub's servers, continues where the last run stopped, commits the answers
back, and opens an issue (GitHub e-mails you) when everything is finished.

1. Create a private repository and upload this whole `scap` folder to it (including `.github/`).
2. Upload your existing answers, e.g. `results/reading_openrouter_meta_muse-ember-1.1-free.jsonl`,
   into the repository's `results/` folder (Add file > Upload files).
3. Settings > Secrets and variables > Actions > New repository secret:
   name `OPENROUTER_API_KEY`, value your key.
4. Actions tab > enable workflows > scap-experiments > Run workflow (first start; after that it runs hourly).
   Always start it with "Run workflow", not "Re-run jobs" on an old run: a re-run uses that run's old code.
5. When the "SCAP experiments finished" issue appears, download `results/SCAP_results_*.pdf`
   and `SCAP_results_*.zip` from the repository.

Private repositories get 2,000 free Actions minutes a month; each hourly run that only hits
the daily limit takes about 2 minutes. To change models, add a repository variable
`SCAP_MODELS` (space-separated ids).

## Useful options

```
python run_all.py --models <model-id-1>:free <model-id-2>:free   # choose your own models
python run_all.py --questions 10          # more questions = tighter confidence intervals
python run_all.py --skip-llm              # offline experiments only
python run_all.py --report-only           # rebuild the PDF from results/
```

Pick free model ids at https://openrouter.ai/models?q=free (they end in `:free`).

## Live demo dashboard

```
python scap_dashboard.py --llm openrouter:<model-id>:free
```

(use one of the model ids printed by `run_all.py`, or any `:free` id from the list above)

Shows the wire format, token savings, tamper tests and live LLM answers. Add
`gemini` (with `GEMINI_API_KEY` set) or other providers after `--llm` to compare.

## If something fails

* `Missing packages`: run the pip command it prints.
* `No working free model found`: choose models yourself with `--models`.
* Many `error ... HTTP 429` lines: OpenRouter's free models are busy; lower `--rpm`
  (e.g. `--rpm 8`) and run again. Finished answers are kept.
