import os
import threading
import torch

# Windows compatibility patch — must come before any other torch-dependent imports
for i in range(1, 9):
    attr = f"int{i}"
    if not hasattr(torch, attr):
        setattr(torch, attr, torch.int8)

from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from fastapi import FastAPI, HTTPException, Header
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    from flask import Flask, request, jsonify
    HAS_FASTAPI = False

MERGED_MODEL_PATH = os.environ.get("MERGED_MODEL_PATH", "final_model_merged")
LOCAL_API_KEY = os.environ.get("LOCAL_API_KEY", "")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

print(f"Loading model from '{MERGED_MODEL_PATH}' ...")
tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MERGED_MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.float16,
)
model.eval()
print("Model loaded.")

_gen_lock = threading.Lock()


def generate_ra(prompt: str, max_tokens: int = 128, temperature: float = 0.1) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    do_sample = temperature is not None and temperature > 0.15
    gen_kwargs = {
        "max_new_tokens": max(1, min(int(max_tokens or 128), 512)),
        "do_sample": do_sample,
        "repetition_penalty": 1.2,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)

    with _gen_lock:
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _format_messages(messages, fallback_prompt: str = "") -> str:
    if not messages:
        return fallback_prompt
    parts = [f"{m.get('content', '')}" for m in messages if m.get("content")]
    return "\n".join(parts)


if HAS_FASTAPI:
    app = FastAPI(title="SQL Forge Local AI Inference Server", version="1.0.0")

    def _check_auth(authorization: str | None):
        if LOCAL_API_KEY:
            expected = f"Bearer {LOCAL_API_KEY}"
            if authorization != expected:
                raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "model": MERGED_MODEL_PATH}

    @app.post("/v1/completions")
    def completions(data: dict, authorization: str | None = Header(default=None)):
        _check_auth(authorization)
        prompt = data.get("prompt", "")
        ra_result = generate_ra(
            prompt,
            max_tokens=data.get("max_tokens", 128),
            temperature=data.get("temperature", 0.1),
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
        print(f"RA AI Server (FastAPI/Uvicorn) online at http://{HOST}:{PORT}")
        uvicorn.run(app, host=HOST, port=PORT, workers=1)
else:
    app = Flask(__name__)

    @app.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify({"status": "ok", "model": MERGED_MODEL_PATH})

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
        print(f"RA AI Server (Flask fallback) online at http://{HOST}:{PORT}")
        app.run(host=HOST, port=PORT, threaded=False)
