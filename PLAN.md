# RouteWise build plan

About 6 weeks at 10–15 hours a week. Each phase ends with something that works and a number you can quote.

The idea in one line: a multi-agent research assistant (project #3) whose "which agent goes next?" decision
is made by a small model you fine-tuned yourself (project #4), shipped with tracking, CI, Docker and a
public demo (project #6).

---

## Phase 0: Setup (days 1–2)

- [ ] Create a GitHub repo named `routewise` and push this skeleton.
- [ ] `python -m venv .venv`, activate it, then `pip install -e ".[dev]"`.
- [ ] Get a free API key from Groq or Google AI Studio (Gemini). Copy `.env.example` to `.env` and fill it in.
- [ ] Create a free Hugging Face account (you'll host the model and the demo there).

**Done when:** `pytest` passes and `python -m routewise.run "What is LoRA?"` makes at least one LLM call.

## Phase 1: The working multi-agent system (week 1–2)

Code: `src/routewise/agents.py`, `graph.py`, `router/llm_router.py`, `run.py`.

- [ ] Get the four agents working one at a time: **search** (DuckDuckGo), **read** (fetch the page, take notes
      with `[n]` citations), **write** (report from the notes), **factcheck** (claims vs notes).
- [ ] Wire them in LangGraph: after every agent, a **router** picks the next step. Start with the big-LLM router.
- [ ] Run 10 questions by hand. Fix the prompts until reports are sensible and cite sources.
- [ ] Run the Gradio app locally: `python app/app.py`.

**Done when:** you type a question in the browser and get a cited report back.

## Phase 2: Evaluation harness (week 2)

Code: `evals/run_evals.py`, `evals/questions.jsonl`. This phase is what makes the project look senior.

- [ ] Grow `evals/questions.jsonl` to 50–100 questions across topics and difficulty. Write them yourself.
- [ ] Metrics per run: judge score (1–5, LLM-as-judge), success rate (score ≥ 4), citation validity,
      steps taken, latency, LLM calls, cost.
- [ ] Hand-grade 15 answers and compare with the judge. Note how often they agree (put this in the README).
- [ ] Run `mlflow ui` and check that every eval run is recorded.

**Done when:** you have a baseline row, e.g. "LLM router: 72% success, 6.1 steps, $0.004/question".

## Phase 3: Router training data (week 3)

Code: `graph.py` logs every LLM-router decision to `logs/routes.jsonl`; `training/build_dataset.py`.

- [ ] Run the system on 300–500 questions with the LLM router (generate questions with an LLM, then skim them).
      Each run produces ~6–10 labelled decisions, so you'll get 2,000–5,000 examples.
- [ ] `python training/build_dataset.py`. It splits **by question**, not by step, so the test set has no
      leaked questions. Mention this in your README; reviewers notice.
- [ ] Look at the label counts. If `done` or `factcheck` is rare, generate more runs or use class weights.

**Done when:** `data/router/{train,val,test}.jsonl` exist and you know the label balance.

## Phase 4: Fine-tune the small router (week 3–4)

Code: `training/train_router.py`, `training/eval_router.py`, `router/small_router.py`.

- [ ] Train a small text classifier (default `distilbert-base-uncased`, ~66M params) on free Colab or Kaggle GPU.
      Try `answerdotai/ModernBERT-base` as a second run and compare.
- [ ] `python training/eval_router.py` compares it with the **rule-based baseline**: accuracy, macro-F1, latency.
      Be honest: if the rule router is nearly as good, say so and explain where the model wins.
- [ ] Push the model to the Hugging Face Hub (`--push-to your-username/routewise-router`).
- [ ] Re-run the Phase 2 evals with `--router small`. This is your headline result: same success rate,
      fewer LLM calls, lower cost and latency.
- [ ] Stretch: LoRA-fine-tune a 0.5–1.5B open decoder model as the router and compare all three.

**Done when:** you have a results table with llm / rule / small routers side by side.

## Phase 5: MLOps (week 5)

- [ ] MLflow is already wired into training and evals. Add the git commit hash as a tag on each run.
- [ ] Dockerize: `docker build -t routewise .` then `docker run -p 7860:7860 --env-file .env routewise`.
- [ ] CI (`.github/workflows/ci.yml`) runs lint and tests on every push. Add a weekly scheduled job
      that runs 10 eval questions and fails if success drops below a threshold.
- [ ] Monitoring: every run appends a summary to `logs/runs.jsonl` (route path, latency, cost).
      Write `scripts/report.py` to chart the daily route distribution and cost; a shift in the route
      distribution is your drift signal.

**Done when:** a fresh clone builds and passes CI, and you can show a monitoring chart.

## Phase 6: Deploy and polish (week 6)

- [ ] Create a Hugging Face Space (Docker SDK), push the repo, and add your API key as a Space **secret**.
      Set `ROUTEWISE_ROUTER=small`. Rate limits are already in `app/app.py` (5/hour per user, 200/day total).
- [ ] Record a 2-minute demo video: a question, the route the agents took, the cost, then the results table.
- [ ] Finish the README: architecture diagram, results table, what didn't work, link to the live demo.
- [ ] Write your resume bullets (template in the README) with your real numbers.

**Done when:** a stranger can open the link and use it, and your README tells the story in 60 seconds.

---

## Interview questions to be ready for

- Why a classifier instead of a big LLM for routing? (Latency, cost, determinism; it's a narrow decision.)
- How do you know the LLM judge is trustworthy? (Your Phase 2 hand-grading agreement rate.)
- What happens when the router is wrong? (Step cap, guardrails in `graph.py`, factcheck loop.)
- How did you avoid data leakage? (Split by question.)
- What would you do with more time? (RAG over a fixed corpus, LoRA decoder router, online learning from user feedback.)
