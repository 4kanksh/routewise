# RouteWise

A multi-agent research assistant whose orchestration is done by a **small fine-tuned router model**
instead of a large LLM: cheaper and faster per question at comparable answer quality.

**Live demo:** _(Hugging Face Space link)_ · **Router model:** _(HF Hub link)_ · **Demo video:** _(link)_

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

## Results

_Fill in from `evals/run_evals.py` (50–100 questions) and `training/eval_router.py`._

| Router | Success rate | Avg steps | Router latency | LLM calls / question | Cost / question |
|---|---|---|---|---|---|
| LLM | | | | | |
| Rule | | | | | |
| Small (fine-tuned) | | | | | |

Router accuracy on held-out questions (split by question to avoid leakage): _accuracy / macro-F1_.
LLM-judge agreement with hand grading on 15 answers: _x/15_.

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

Collect router training data, then train the small router (GPU recommended; free Colab/Kaggle works,
CPU is fine for a quick test):

```bash
python training/generate_questions.py --n 300                 # kept separate from the eval set
python training/generate_questions.py --run data/train_questions.jsonl   # logs LLM-router decisions
pip install -e ".[train]"
python training/build_dataset.py                              # split by question, no leakage
python training/train_router.py --class-weights --push-to your-username/routewise-router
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

## What didn't work

_Write this honestly; interviewers love it._

## Resume bullets (template)

- Built **RouteWise**, a LangGraph multi-agent research assistant (search, read, write, fact-check) deployed
  publicly on Hugging Face Spaces with rate limiting.
- Distilled the LLM orchestrator into a fine-tuned **66M-parameter router** (X% accuracy, macro-F1 Y),
  cutting LLM calls per question by Z% and cost by W% at equal answer quality on a 100-question eval set.
- Built the evaluation and MLOps pipeline: LLM-as-judge validated against hand grading, MLflow experiment
  tracking, Docker, GitHub Actions CI, and route-distribution monitoring for drift.

See [PLAN.md](PLAN.md) for the build plan.
