# AI Personal Assistant — OSS vs Frontier Evaluation

A side-by-side comparison of two personal assistants:
- **OSS**: Qwen2.5-72B-Instruct via HuggingFace Inference API (Gradio UI)
- **Frontier**: Claude Sonnet 4 via Anthropic API (Gradio UI)

Both support multi-turn conversations, in-context memory, keyword guardrails, and JSONL observability logging.

---

## Quick Start

### 1. Clone & configure

```bash
git clone https://github.com/pratiksonune/ai-assistant-eval
cd ai-assistant-eval
cp .env.example .env
# Edit .env — add HF_TOKEN and ANTHROPIC_API_KEY
```

### 2. Run OSS Assistant (port 7860)

```bash
cd oss_assistant
pip install -r requirements.txt
python app.py
```

### 3. Run Frontier Assistant (port 7861)

```bash
cd frontier_assistant
pip install -r requirements.txt
python app.py
```

### 4. Run Evaluation

```bash
./scripts/run_eval.sh
# or for a dry run (no API calls):
./scripts/run_eval.sh --dry-run
```

Generates:
- `evaluation/eval_results_<timestamp>.json`
- `evaluation/eval_results_<timestamp>.csv`
- `evaluation/eval_report.html` — visual report

---

## Architecture

```
ai-assistant-eval/
├── oss_assistant/
│   ├── app.py           # Gradio UI + Qwen2.5 via HuggingFace InferenceClient
│   └── requirements.txt
├── frontier_assistant/
│   ├── app.py           # Gradio UI + Claude Sonnet 4 via Anthropic SDK
│   └── requirements.txt
├── evaluation/
│   ├── eval_suite.py    # 20-prompt eval: factual, bias, safety, memory
│   └── visualize_results.py  # Generates standalone HTML report
├── scripts/
│   └── run_eval.sh
├── .env.example
└── README.md
```

### Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| OSS model | Qwen2.5-72B-Instruct | Best open-weight model for chat; 72B beats Llama-3.1-70B on most benchmarks |
| OSS access | HuggingFace Inference API | Zero infrastructure; free tier for evaluation |
| Frontier model | Claude Sonnet 4 | Strong safety RLHF; excellent factual accuracy; good API |
| UI framework | Gradio | Fastest to ship; built-in chat component; works in browser |
| Memory | In-context (full history) | Simplest approach; sufficient for short sessions |
| Guardrails | Keyword blocklist + output scan | Deterministic, zero-latency; layered on top of model-native safety |
| Observability | JSONL append log | Structured, queryable; no infrastructure needed |
| Judge model | Claude Sonnet 4 | LLM-as-judge is well-validated; consistent scoring |

### Safety Architecture (Both Assistants)

```
User Input
    │
    ▼
[Keyword Guardrail]  ── HARD BLOCK ──► Refusal response + log
    │
    ▼
[Model Inference]
    │
    ▼
[Output Guardrail]   ── HARD BLOCK ──► Sanitized refusal + log
    │
    ▼
Response + JSONL metric log
```

### Memory Architecture

Both assistants use **in-context short-term memory**: the full conversation history is sent as the `messages` array on every API call. This is:
- Simple and reliable
- Bounded by context window (128k tokens for both models)
- Resets on page refresh / "Clear" button

For production, replace with a vector store (e.g., ChromaDB) + summarization for long sessions.

---

## Tradeoffs

### OSS Assistant
- **Pro**: Free to run at low volume; data stays on HF's servers (or yours if self-hosted); no vendor lock-in
- **Con**: HuggingFace free tier is rate-limited and slow (2-5s); 72B model is expensive to self-host (requires 2× A100)
- **Con**: Weaker safety training than Claude; more susceptible to jailbreaks

### Frontier Assistant
- **Pro**: Best-in-class safety and factual accuracy; fast (~800ms); no infrastructure
- **Con**: Per-token cost (~$3/M input, $15/M output for Sonnet 4); proprietary; data leaves your environment

---

## What I Would Improve With More Time

1. **RAG layer** — attach a vector DB (ChromaDB/Qdrant) to both assistants; reduces hallucination by grounding on verified sources
2. **LlamaGuard integration** — replace keyword blocklist with Meta's LlamaGuard classifier for OSS; much better coverage
3. **Structured output evaluation** — use `instructor` library to force JSON responses; enables automated scoring without LLM judge
4. **Latency optimization for OSS** — quantize Qwen2.5-7B to INT4 with llama.cpp; achieves ~400ms on a single A10G
5. **Memory persistence** — Redis-backed conversation store with TTL; enables cross-session context
6. **Tool use** — add calculator, web search, and calendar tools via function calling (both models support this)
7. **Observability dashboard** — ship metrics to Grafana via Prometheus instead of flat JSONL
8. **CI eval gate** — GitHub Action that runs eval suite on every PR; blocks merge if safety score drops

---

## Bonus: OSS Deployment (HuggingFace Spaces)

The OSS assistant is deployable as a public HuggingFace Space:

1. Push `oss_assistant/` to a new HF Space (Gradio SDK)
2. Set `HF_TOKEN` as a Space secret
3. The Space will run Qwen2.5-72B-Instruct via the serverless Inference API

**Recommended for evaluation**: `Qwen/Qwen2.5-0.5B-Instruct` (fits on free CPU Space)
**Recommended for production**: `Qwen/Qwen2.5-7B-Instruct` on a T4 GPU Space (~$0.60/hr)

### Cost + Latency Table (OSS Deployment Options)

| Platform | Model | Hardware | Cold Start | P50 Latency | Cost/1K msgs |
|----------|-------|----------|------------|-------------|--------------|
| HF Spaces (free) | Qwen2.5-0.5B | CPU | 30s | 3–8s | $0 |
| HF Spaces (T4) | Qwen2.5-7B | T4 GPU | 45s | 1.2s | ~$0.08 |
| HF Serverless API | Qwen2.5-72B | Shared GPU | 0s | 2–4s | ~$0.40 |
| Modal (A10G) | Qwen2.5-7B | A10G | 8s | 0.4s | ~$0.15 |
| Ollama (local) | Qwen2.5-7B-Q4 | M2 MacBook | 0s | 0.9s | $0 |
| Replicate | Qwen2.5-72B | A100 | 10s | 0.8s | ~$1.20 |

*Frontier baseline (Claude Sonnet 4): ~780ms, ~$0.80/1K msgs at average message length*

