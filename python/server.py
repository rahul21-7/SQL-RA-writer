import os
import sys
import threading

PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from graph_pipeline import build_ra_graph

try:
    from fastapi import FastAPI, HTTPException, Header
    HAS_FASTAPI = True
except ImportError:
    from flask import Flask, request, jsonify
    HAS_FASTAPI = False

MERGED_MODEL_PATH = os.environ.get("MERGED_MODEL_PATH", "final_model_merged")
BASE_MODEL_NAME = os.environ.get("BASE_MODEL", "unsloth/Llama-3.2-1B")
LOCAL_API_KEY = os.environ.get("LOCAL_API_KEY", "")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

_model = None
_tokenizer = None
_load_lock = threading.Lock()
_gen_lock = threading.Lock()


def _import_torch_and_transformers():
    """Import torch (with Windows int patch) and transformers lazily for lightweight CI/tests."""
    import torch
    for i in range(1, 9):
        attr = f"int{i}"
        if not hasattr(torch, attr):
            setattr(torch, attr, torch.int8)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return torch, AutoModelForCausalLM, AutoTokenizer


def load_model(model_path: str | None = None):
    """Load the fine-tuned Llama-3.2-1B (or configured) model lazily and thread-safely."""
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer
    with _load_lock:
        if _model is None or _tokenizer is None:
            torch, AutoModelForCausalLM, AutoTokenizer = _import_torch_and_transformers()
            target = model_path or MERGED_MODEL_PATH
            print(f"Loading model from '{target}' ...")
            _tokenizer = AutoTokenizer.from_pretrained(target)
            _model = AutoModelForCausalLM.from_pretrained(
                target,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            _model.eval()
            print("Model loaded.")
    return _model, _tokenizer


def _truncate_at_stop(text: str, stop_seqs: list[str]) -> str:
    """Trim generated output at the earliest stop marker after non-empty content."""
    text = text.lstrip(" \t\r\n")
    if not stop_seqs or not text:
        return text.strip()
    cut_idx = len(text)
    for seq in stop_seqs:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and idx < cut_idx:
            cut_idx = idx
    return text[:cut_idx].strip()


def generate_ra(
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.1,
    stop: list[str] | str | None = None,
) -> str:
    """Run local Transformers inference with thread locking and optional stop sequences."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    model, tokenizer = load_model()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    stop_seqs = [stop] if isinstance(stop, str) else list(stop or [])

    class _StopOnStrings(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs) -> bool:
            if not stop_seqs:
                return False
            gen_text = tokenizer.decode(input_ids[0][prompt_len:], skip_special_tokens=True).lstrip(" \t\r\n")
            if not gen_text:
                return False
            return any(seq and seq in gen_text for seq in stop_seqs)

    do_sample = temperature is not None and temperature > 0.15
    gen_kwargs = {
        "max_new_tokens": max(1, min(int(max_tokens or 128), 512)),
        "do_sample": do_sample,
        # Do not penalize repeating table/column identifiers in joins and projections.
        "repetition_penalty": 1.0,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if stop_seqs:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_StopOnStrings()])
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)

    with _gen_lock:
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
    new_tokens = outputs[0][prompt_len:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return _truncate_at_stop(decoded, stop_seqs)


def run_langgraph_query(payload: dict) -> dict:
    """Execute the multi-step LangGraph + LangChain RA validation pipeline."""
    question = payload.get("question", "")
    if not question or not str(question).strip():
        raise ValueError("question is required")

    graph = build_ra_graph(
        lambda prompt: generate_ra(prompt, max_tokens=128, temperature=0.1, stop=["\n", "###"])
    )
    initial_state = {
        "question": question,
        "db_id": payload.get("db_id", "sqlite"),
        "schema": payload.get("schema", ""),
        "db_path": payload.get("db_path", ""),
        "mode": payload.get("mode", "standard"),
    }
    if payload.get("max_attempts"):
        initial_state["max_attempts"] = int(payload["max_attempts"])

    final_state = graph.invoke(initial_state)
    return {
        "ra": final_state.get("ra_expression", ""),
        "sql": final_state.get("sql_query", ""),
        "complexity": final_state.get("complexity", "simple"),
        "valid": bool(final_state.get("is_valid", False)),
        "attempts": int(final_state.get("attempt", 0)),
        "relevant_tables": final_state.get("relevant_tables", []),
        "validation_errors": final_state.get("validation_errors", []),
        "trace": final_state.get("trace", []),
        "model": BASE_MODEL_NAME if not os.path.exists(MERGED_MODEL_PATH) else MERGED_MODEL_PATH,
    }


def _format_messages(messages, fallback_prompt: str = "") -> str:
    if not messages:
        return fallback_prompt
    parts = [f"{m.get('content', '')}" for m in messages if m.get("content")]
    return "\n".join(parts)


if HAS_FASTAPI:
    app = FastAPI(title="SQL Forge LangGraph + Llama-3.2-1B Server", version="1.1.0")

    def _check_auth(authorization: str | None):
        if LOCAL_API_KEY:
            expected = f"Bearer {LOCAL_API_KEY}"
            if authorization != expected:
                raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "model": MERGED_MODEL_PATH,
            "base_model": BASE_MODEL_NAME,
            "pipeline": "langgraph+langchain",
        }

    @app.post("/v1/agent/query")
    def agent_query(data: dict, authorization: str | None = Header(default=None)):
        _check_auth(authorization)
        try:
            return run_langgraph_query(data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/v1/completions")
    def completions(data: dict, authorization: str | None = Header(default=None)):
        _check_auth(authorization)
        prompt = data.get("prompt", "")
        ra_result = generate_ra(
            prompt,
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.1),
            stop=data.get("stop"),
        )
        return {
            "id": "cmpl-local",
            "object": "text_completion",
            "choices": [{"text": ra_result, "index": 0, "finish_reason": "stop"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(data: dict, authorization: str | None = Header(default=None)):
        _check_auth(authorization)
        messages = data.get("messages", [])
        prompt = _format_messages(messages, data.get("prompt", ""))
        ra_result = generate_ra(
            prompt,
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.1),
            stop=data.get("stop"),
        )
        return {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "choices": [{
                "message": {"role": "assistant", "content": ra_result},
                "index": 0,
                "finish_reason": "stop",
            }],
        }

    if __name__ == "__main__":
        import uvicorn
        load_model()
        print(f"RA AI Server (FastAPI + LangGraph) online at http://{HOST}:{PORT}")
        uvicorn.run(app, host=HOST, port=PORT, workers=1)
else:
    app = Flask(__name__)

    @app.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify({
            "status": "ok",
            "model": MERGED_MODEL_PATH,
            "base_model": BASE_MODEL_NAME,
            "pipeline": "langgraph+langchain",
        })

    @app.route("/v1/agent/query", methods=["POST"])
    def agent_query():
        data = request.json or {}
        try:
            return jsonify(run_langgraph_query(data))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/v1/completions", methods=["POST"])
    def completions():
        data = request.json or {}
        ra_result = generate_ra(
            data.get("prompt", ""),
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.1),
        )
        return jsonify({
            "id": "cmpl-local",
            "object": "text_completion",
            "choices": [{"text": ra_result, "index": 0, "finish_reason": "stop"}],
        })

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        data = request.json or {}
        prompt = _format_messages(data.get("messages", []), data.get("prompt", ""))
        ra_result = generate_ra(
            prompt,
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.1),
            stop=data.get("stop"),
        )
        return jsonify({
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "choices": [{
                "message": {"role": "assistant", "content": ra_result},
                "index": 0,
                "finish_reason": "stop",
            }],
        })

    if __name__ == "__main__":
        load_model()
        print(f"RA AI Server (Flask fallback + LangGraph) online at http://{HOST}:{PORT}")
        app.run(host=HOST, port=PORT, threaded=False)
