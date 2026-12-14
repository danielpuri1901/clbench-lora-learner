"""One local model with a LoRA adapter that learns online. Three calls over HTTP:

POST /generate  {"messages": [...], "schema": {...}}  -> {"text": "<JSON that matches the schema>"}
POST /update    {"messages": [...]}                   -> {"loss_before": x, "loss_after": y, "tokens": n}
POST /reset     {}                                    -> {}   adapter back to its start state (a no-op adapter)

The clbench system in lora_online/ is the only caller. Run with --fake to test the HTTP part without a GPU.
"""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAKE = "--fake" in sys.argv
LOCK = threading.Lock()              # ponytail: one request at a time, one adapter. Per-run adapters if runs go parallel.
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_NEW = 300                        # reply tokens. The system closes a reply that is cut here, so a long text is not fatal
SHORT = "\n\nAnswer with one compact JSON object. Keep every text field to one short sentence."
TRAIN_TOKENS = 2000                  # ponytail: only the last 2,000 tokens of an instance are trained on (T4 memory)
STEPS, LR = 3, 1e-4                  # gradient steps per finished instance
PROMPT_TOKENS = int(__import__("os").environ.get("PROMPT_TOKENS", "8000"))   # older turns are dropped past this

if not FAKE:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import transformers, transformers.tokenization_utils as _tu
    if not hasattr(_tu, "PreTrainedTokenizerBase"):    # lm-format-enforcer imports it from its place before transformers 5
        _tu.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn)

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    START = [p.detach().clone() for p in params]     # LoRA starts as a no-op (B = 0), so this is "learned nothing"
    END = tok.convert_tokens_to_ids("<|im_end|>")
    ENFORCER_DATA = build_token_enforcer_tokenizer_data(tok)
    optimizer = torch.optim.AdamW(params, lr=LR)


def fit(messages, count_tokens, cap):
    """Drop the oldest turns until the prompt fits. Returns (messages, turns dropped). The first turn stays a user turn."""
    dropped = 0
    while count_tokens(messages) > cap and len(messages) >= 3:
        messages = messages[2:] if messages[1]["role"] != "user" else messages[1:]
        dropped += 1
    return messages, dropped


def reset():
    if FAKE:
        return {}
    global optimizer
    with torch.no_grad():
        for p, start in zip(params, START):
            p.copy_(start)
    optimizer = torch.optim.AdamW(params, lr=LR)
    return {}


def generate(messages, schema):
    if FAKE:
        return {"text": '{"thinking": "x", "action": "CALL", "amount": null}'}
    model.eval()
    messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + SHORT}]
    render = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    messages, dropped = fit(messages, lambda m: len(tok(render(m), add_special_tokens=False)["input_ids"]), PROMPT_TOKENS)
    enc = tok(render(messages), return_tensors="pt", add_special_tokens=False).to("cuda")
    allowed = build_transformers_prefix_allowed_tokens_fn(ENFORCER_DATA, JsonSchemaParser(schema))
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.95, use_cache=True,
                             prefix_allowed_tokens_fn=allowed, pad_token_id=END, eos_token_id=END)
    new = out[0][enc["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(), "prompt_tokens": enc["input_ids"].shape[1],
            "reply_tokens": len(new), "dropped_turns": dropped}


def update(messages):
    """Train the adapter on what the environment said in one finished instance.

    Loss is on user-role tokens only (task prompts and feedback), not on the model's own replies.
    Reason: training on its own replies made the model worse in an earlier project (it gets more sure of its habits).
    """
    if FAKE:
        return {"loss_before": 2.0, "loss_after": 1.0, "tokens": sum(len(m["content"]) for m in messages)}
    ids, labels = [], []
    for m in messages:
        piece = tok(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids += piece
        labels += piece if m["role"] == "user" else [-100] * len(piece)
    ids, labels = ids[-TRAIN_TOKENS:], labels[-TRAIN_TOKENS:]
    x = torch.tensor([ids], device="cuda")
    y = torch.tensor([labels], device="cuda")
    model.train()
    losses = []
    for _ in range(STEPS):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, labels=y).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return {"loss_before": losses[0], "loss_after": losses[-1], "tokens": len(ids)}


ROUTES = {"/generate": lambda b: generate(b["messages"], b["schema"]),
          "/update": lambda b: update(b["messages"]),
          "/reset": lambda b: reset()}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path not in ROUTES:
            return self._send({"error": f"unknown path {self.path}"}, 404)
        try:
            with LOCK:
                result = ROUTES[self.path](body)
        except Exception as exc:     # for example CUDA out of memory: answer 500 and stay alive
            if not FAKE:
                optimizer.zero_grad()
                torch.cuda.empty_cache()
            print("error", self.path, type(exc).__name__, str(exc)[:300], flush=True)
            return self._send({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, 500)
        print(self.path, json.dumps({k: v for k, v in result.items() if k != "text"}), flush=True)
        self._send(result)

    def _send(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = next((int(a) for a in sys.argv[1:] if a.isdigit()), 8001)
    print("ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
