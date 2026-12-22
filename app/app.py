"""Public Gradio demo. Rate-limited so strangers can't drain the API budget."""

import os

import gradio as gr

from routewise.config import settings
from routewise.ratelimit import RateLimiter
from routewise.run import research

MAX_QUESTION_CHARS = 300
# One question uses about 27 LLM calls, so free-tier quotas allow only a handful a day.
PER_USER_PER_HOUR = int(os.getenv("ROUTEWISE_DEMO_PER_USER_HOUR", "2"))
PER_DAY = int(os.getenv("ROUTEWISE_DEMO_PER_DAY", "5"))
limiter = RateLimiter(per_user_per_hour=PER_USER_PER_HOUR, total_per_day=PER_DAY)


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
    if not limiter.allow(client_id(request)):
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
        "\n\nA question takes a few minutes. The demo runs on free API quotas, so it answers up "
        f"to {PER_DAY} questions a day in total."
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
