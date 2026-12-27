# RouteWise

A multi-agent research assistant whose orchestration is done by a **small fine-tuned router model**
instead of a large LLM: about 40% fewer LLM calls per question with the same average quality score.

<a href="demo/routewise-demo.mp4"><img src="demo/routewise-demo.gif" alt="Demo: asking a research question, the router choosing each agent live, and the cited report" width="100%"></a>

## How it works

```
             ┌──────────────────────── router decides the next step ───────────────────────┐
question ──► │ ROUTER ──► search ──► ROUTER ──► read ──► ROUTER ──► write ──► ROUTER ──►  │──► cited report
             │            (web)               (notes [n])          (draft)    factcheck/done │
             └─────────────────────────────────────────────────────────────────────────────┘
```

- **Agents** (`src/routewise/agents.py`): search the web, read pages into cited notes, write the report, fact-check it.
- **Router** (`src/routewise/router/`): three interchangeable versions:
  - `llm`: a large LLM picks the next step (the teacher, and the baseline).
  - `rule`: hand-written rules (the honest baseline).
  - `small`: a ~66M-parameter classifier fine-tuned on the LLM router's logged decisions.
- **Graph** (`src/routewise/graph.py`): LangGraph wiring, step cap and guardrails.
- **MLOps**: MLflow tracking for training and evals, Docker, GitHub Actions CI, run logs for monitoring.

## Evaluation

All three routers are compared on the same question set (`evals/questions.jsonl`):

- **Success rate:** an LLM judge scores each report from 1 to 5; a 4 or 5 counts as a success.
- **Citation validity:** the share of `[n]` citations that point to a real source.
- **Efficiency:** steps, latency, LLM calls and cost per question.

The small router is also scored on held-out routing decisions (accuracy, macro-F1, latency). The data is
split by question, so no test question appears in training. Every run is logged to MLflow.

## Results

The small router is DistilBERT, fine-tuned on the LLM router's decisions from 100 research questions: 80
for training (606 decisions), 10 for tuning and 10 for testing.

**Routing decisions** (74 held-out decisions from the 10 test questions):

| Router | Agrees with the LLM router | Macro-F1 |
|---|---|---|
| `small` | **95%** | **0.95** |
| `rule` | 78% | 0.83 |

**Full reports** (the 10 questions in `evals/questions.jsonl`, all graded by `gpt-oss-120b`):

| Router | Average score (1–5) | Scored 4 or 5 | LLM calls per question |
|---|---|---|---|
| `small` | 4.4 | 9 of 10 | 9.6 |
| `llm` | 4.4 | 10 of 10 | 16.5 |
| `rule` | 4.2 | 9 of 10 | 6.0 |

The small router matches the LLM router's average score with about 40% fewer calls. The fixed rules are
close behind and use the fewest calls, and 10 questions are too few to separate scores this close. The
reports were written by a mix of models, because free-tier limits trigger fallbacks.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env    # add your model name and API key
python -m routewise.run "How does LoRA reduce fine-tuning memory?"
python app/app.py       # http://localhost:7860
pytest -q               # offline tests: no API key needed
```

Measure the baseline:

```bash
python evals/run_evals.py --router llm
python evals/run_evals.py --router rule
```

Collect router training data, then train the small router (a GPU with 4 GB of memory is enough;
free Colab/Kaggle works, and CPU is fine for a quick test):

```bash
python training/generate_questions.py --n 100                 # kept separate from the eval set
python training/generate_questions.py --run data/train_questions.jsonl   # logs LLM-router decisions
pip install -e ".[train]"
python training/build_dataset.py                              # split by question, no leakage
python training/train_router.py --push-to your-username/routewise-router
python training/eval_router.py                                # small vs rule: accuracy, F1, latency
python evals/run_evals.py --router small                      # the headline comparison
mlflow ui                                                     # compare every run
```

Monitor a deployment:

```bash
python scripts/report.py --plot report.png    # daily runs, cost, latency, route mix, drift alerts
```

Deploy: create a Hugging Face Space with the **Docker** SDK, push this repo to it, add your API key and
`ROUTEWISE_LLM_MODEL` as Space secrets, and set `ROUTEWISE_ROUTER=small` and
`ROUTEWISE_SMALL_ROUTER_ID=your-username/routewise-router`.

> **Windows note:** if imports fail with "The filename or extension is too long", the project folder
> path is too deep for some compiled libraries. Clone the repo into a short path such as `C:\code\routewise`.

## Project layout

```
src/routewise/
  agents.py          search, read, write, fact-check agents
  graph.py           LangGraph wiring, guardrails, decision logging
  run.py             research() entry point and CLI
  router/            base (routes, state_text), llm_router, rule_router, small_router
  llm.py             metered LLM calls (calls, tokens, cost)
  ratelimit.py       sliding-window limits for the public demo
app/app.py           Gradio demo
evals/               question set and end-to-end evaluation
training/            data collection, dataset split, fine-tuning, router comparison
scripts/report.py    monitoring and drift report
```

## Lessons learned

The first runs against real models and the live web exposed problems the offline tests could not:

- **Reasoning models returned empty answers.** Their hidden "thinking" tokens come out of the same budget
  as the reply, so a 5-token router answer was used up before any text appeared. Calls now reserve extra
  tokens for reasoning and ask for low reasoning effort.
- **Silent fallbacks would have poisoned the training data.** When the LLM router's reply could not be
  parsed, the rule router stepped in, and its decision was logged as if the LLM had made it. Only real LLM
  decisions are logged as labels now.
- **Free-tier limits shape the design.** A research question averages 16.5 LLM calls with the LLM router, so
  per-minute and per-day quotas matter. Calls wait out short rate limits and switch to a fallback model
  when a daily quota runs out.
- **Search results are messy.** Some came back as relative redirect links that cannot be opened; they are
  now filtered out before the read step.
