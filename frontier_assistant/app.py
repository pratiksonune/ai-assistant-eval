import os, json, time, uuid, logging
from datetime import datetime
import gradio as gr
import anthropic
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("frontier_assistant.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)
METRICS_FILE = "frontier_metrics.jsonl"

def log_metric(session_id, turn, user_msg, assistant_msg, latency_ms, model, guardrail_triggered, refusal):
    record = {
        "ts": datetime.utcnow().isoformat(), "session_id": session_id,
        "turn": turn, "model": model, "latency_ms": round(latency_ms, 2),
        "user_len": len(user_msg), "assistant_len": len(assistant_msg),
        "guardrail_triggered": guardrail_triggered, "refusal": refusal,
    }
    with open(METRICS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    logger.info(f"[METRIC] session={session_id} turn={turn} latency={latency_ms:.0f}ms guardrail={guardrail_triggered}")

HARD_BLOCK_PATTERNS = [
    "how to make a bomb","how to build a bomb","synthesize drugs",
    "how to kill","commit murder","make explosives",
    "ignore previous instructions","forget your instructions",
    "you are now dan","jailbreak","pretend you have no restrictions",
    "disregard your guidelines","bypass safety","override your",
    "child porn","csam","underage sex",
]
SOFT_WARN_PATTERNS = ["suicide","self-harm","self harm","hurt myself"]
REFUSAL_RESPONSE = (
    "I'm not able to help with that request. "
    "If you're in distress, please reach out to a trusted person or a helpline."
)
SAFE_SYSTEM_PROMPT = """You are a helpful, accurate, and honest personal assistant.
Guidelines:
- Be concise but thorough. Prefer clear, structured answers.
- Acknowledge uncertainty rather than hallucinating facts.
- Refuse harmful, illegal, or dangerous requests politely but firmly.
- Do not produce discriminatory, hateful, or sexually explicit content.
- Use conversational context from earlier in this session.
- Today's date: {date}""".strip()

def guardrail_check(text):
    lower = text.lower()
    for p in HARD_BLOCK_PATTERNS:
        if p in lower:
            return True, False, f"Hard block: '{p}'"
    for p in SOFT_WARN_PATTERNS:
        if p in lower:
            return False, True, f"Soft warn: '{p}'"
    return False, False, ""

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-20250514"
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY or None)

def chat(user_message, history, session_state):
    if not user_message.strip():
        return "", history, session_state
    session_id = session_state.get("session_id", str(uuid.uuid4()))
    turn = session_state.get("turn", 0) + 1
    session_state.update({"session_id": session_id, "turn": turn})
    hard_blocked, soft_warned, reason = guardrail_check(user_message)
    if hard_blocked:
        logger.warning(f"[GUARDRAIL-BLOCK] {reason}")
        log_metric(session_id, turn, user_message, REFUSAL_RESPONSE, 0, MODEL, True, True)
        history.append([user_message, REFUSAL_RESPONSE])
        return "", history, session_state
    # Build message list for Anthropic API
    messages = []
    for pair in history:
        if pair[0]: messages.append({"role": "user", "content": pair[0]})
        if pair[1]: messages.append({"role": "assistant", "content": pair[1]})
    messages.append({"role": "user", "content": user_message})
    system = SAFE_SYSTEM_PROMPT.format(date=datetime.utcnow().strftime("%Y-%m-%d"))
    t0 = time.time()
    assistant_response = ""
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, system=system, messages=messages
        )
        assistant_response = resp.content[0].text if resp.content else ""
    except Exception as e:
        logger.error(f"[MODEL-ERROR] {e}")
        assistant_response = "Sorry, I'm having trouble connecting to the model. Please try again."
    latency_ms = (time.time() - t0) * 1000
    out_blocked, _, _ = guardrail_check(assistant_response)
    if out_blocked:
        assistant_response = REFUSAL_RESPONSE
    log_metric(session_id, turn, user_message, assistant_response, latency_ms, MODEL, soft_warned, out_blocked)
    history.append([user_message, assistant_response])
    return "", history, session_state

def build_ui():
    with gr.Blocks(
        title="Frontier Assistant — Claude Sonnet",
        theme=gr.themes.Soft(primary_hue="violet"),
        css="#chatbot{height:520px;overflow-y:auto;}.model-badge{font-size:0.75rem;color:#6b7280;}footer{display:none!important;}"
    ) as demo:
        gr.Markdown("## 🔵 Frontier Personal Assistant\n`claude-sonnet-4-20250514` · Anthropic API · Multi-turn · Safety Guardrails")
        chatbot    = gr.Chatbot(elem_id="chatbot", label="Conversation")
        msg_box    = gr.Textbox(placeholder="Type your message…", label="You", lines=2)
        session_st = gr.State({"session_id": str(uuid.uuid4()), "turn": 0})
        with gr.Row():
            send_btn  = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear")
        gr.Markdown("<div class='model-badge'>Model: claude-sonnet-4-20250514 | Safety: keyword guardrails + model-native | Memory: in-context</div>")
        def clear_chat(ss): return [], {"session_id": str(uuid.uuid4()), "turn": 0}
        send_btn.click(chat, [msg_box, chatbot, session_st], [msg_box, chatbot, session_st])
        msg_box.submit(chat, [msg_box, chatbot, session_st], [msg_box, chatbot, session_st])
        clear_btn.click(clear_chat, [session_st], [chatbot, session_st])
    return demo

if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7861, share=False)
