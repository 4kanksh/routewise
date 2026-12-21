"""Public Gradio demo. Rate-limited so strangers can't drain the API budget."""

import time
from collections import defaultdict, deque

import gradio as gr

from routewise.config import settings
from routewise.run import research

PER_USER_PER_HOUR = 5
TOTAL_PER_DAY = 200
MAX_QUESTION_CHARS = 300

_user_hits: dict[str, deque] = defaultdict(deque)
_all_hits: deque = deque()


def allowed(user: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    hits = _user_hits[user]
    while hits and now - hits[0] > 3600:
        hits.popleft()
    while _all_hits and now - _all_hits[0] > 86400:
        _all_hits.popleft()
    if len(hits) >= PER_USER_PER_HOUR or len(_all_hits) >= TOTAL_PER_DAY:
        return False
    hits.append(now)
    _all_hits.append(now)
    return True


def client_id(request: gr.Request | None) -> str:
    if request is None:
        return "local"
    # Behind the Hugging Face proxy the real address is in x-forwarded-for.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def ask(question: str, request: gr.Request):
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        return "Type a research question first.", ""
    if not allowed(client_id(request)):
        return "The demo's rate limit is reached. Please try again later.", ""
    try:
        result = research(question)
    except Exception as e:  # noqa: BLE001 - show a message instead of a stack trace
        return f"Something went wrong: {type(e).__name__}. Please try again.", ""
    stats = (
        f"**Router:** {result['router']} · **Route:** {' → '.join(result.get('history', []))}  \n"
        f"{result['latency_s']}s · {result['llm_calls']} LLM calls · ${result['cost_usd']:.4f}"
    )
    return result["report"], stats


with gr.Blocks(title="RouteWise") as demo:
    gr.Markdown(
        "# RouteWise\n"
        "A multi-agent research assistant. Agents search the web, take cited notes, write a "
        f"report and fact-check it. A **{settings.router}** router decides which agent goes next."
    )
    question = gr.Textbox(
        label="Research question",
        placeholder="How does LoRA reduce the memory needed to fine-tune an LLM?",
        max_lines=2,
    )
    button = gr.Button("Research", variant="primary")
    stats = gr.Markdown()
    report = gr.Markdown()
    for trigger in (button.click, question.submit):
        trigger(ask, question, [report, stats], concurrency_limit=2)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
