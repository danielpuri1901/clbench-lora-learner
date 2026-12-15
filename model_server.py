"""One model with one LoRA adapter, for the second attempt (docs/design.md, sections 4 and 5).

POST /score   {"messages", "letters", "adapter", "tag"}  -> {"logp": {letter: log probability over the offered letters}}
POST /learn   {"rule": "sd" | "pg" | "naive", "decisions", "result", "reward", "seat", "transcript"} -> {"loss_before", "loss_after", "n"}
POST /reset   {"rule", "lr", "replay_m", "seed", "tag"}   adapter back to its start state, new optimizer, empty replay buffer
POST /expect  {"tag"}                                   409 unless the adapter in memory belongs to that training session
GET  /health

Run: python model_server.py PORT [--targets down_proj|all] [--model ID] [--fake]
The clbench system in lora_online/ is the only caller. --fake answers without a model, for tests on a machine with no GPU.
The log holds one line per call with numbers only. It never holds a prompt.
"""
import json, math, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


FAKE = "--fake" in sys.argv
MODEL = option("--model", "Qwen/Qwen3-4B-Instruct-2507")
TARGETS = {"down_proj": ["down_proj"],                                              # as in ASCENT, for sd and pg
           "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}[option("--targets", "down_proj")]
STEPS = {"sd": 2, "pg": 2, "naive": 3}                 # optimizer steps after one hand
LR = {"sd": 1.5e-4, "pg": 1e-5, "naive": 1e-4}         # used when /reset names no learning rate
REPLAY_HANDS = 50                                      # a stored decision is replayed for at most this many later hands
KL_TO_BASE = 0.1                                       # pg: weight of KL(base policy || student policy)
TRAIN_TOKENS = 2000                                    # naive: only the last 2,000 tokens of a hand are trained on
REVIEW = ("REVIEW. This hand is over. Result: {result}\nBelow is one decision from this hand. "
          "Pick the option that would have been best, knowing this result.")
LOCK = threading.Lock()                                # ponytail: one request at a time, one adapter per process
S = {"tag": None}                                      # state of the current training session


class Refused(Exception):
    pass


if not FAKE:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    model.eval()                                       # no dropout anywhere; gradients still flow to the adapter
    params = [p for p in model.parameters() if p.requires_grad]
    START = [p.detach().clone() for p in params]       # LoRA starts as a no-op (B = 0)
    LETTER = {}
    for k in "ABCD":
        ids = tok.encode(k, add_special_tokens=False)
        assert len(ids) == 1, f"letter {k} is not one token"
        LETTER[k] = ids[0]
    lm = model.get_base_model()                        # the LoRA layers sit inside its modules
    body, head = getattr(lm, lm.base_model_prefix), lm.get_output_embeddings().weight


def letter_logp(messages, letters, adapter, grad=False):
    """Log probabilities of the offered letters as the next token. One forward pass, no generation."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")

    def forward():
        with torch.set_grad_enabled(grad):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = body(**enc).last_hidden_state[0, -1]
            # Only the rows of the offered letters, in float32: bf16 logits would be rounded to steps of about 0.1.
            return torch.log_softmax(hidden.float() @ head[[LETTER[k] for k in letters]].float().T, dim=-1)

    if adapter:
        return forward()
    with model.disable_adapter():                      # the frozen base model: the teacher of sd, the anchor of pg
        return forward()


def kl(p, logq):
    return (p * (torch.log(p.clamp_min(1e-9)) - logq)).sum()


def loss_sd(item):
    return kl(item["q"], letter_logp(item["messages"], item["letters"], adapter=True, grad=True))


def loss_pg(item):
    logp = letter_logp(item["messages"], item["letters"], adapter=True, grad=True)
    weight = min(2.0, math.exp(logp[item["a"]].item() - item["logp_then"]))    # replayed decisions: clipped importance ratio
    return -weight * item["adv"] * logp[item["a"]] + KL_TO_BASE * kl(item["base"], logp)


def train(new, loss_fn):
    """Optimizer steps on the new hand's decisions plus replay_m decisions drawn from the last REPLAY_HANDS hands."""
    old = [r for r in S["replay"] if r["hand"] > S["hand"] - REPLAY_HANDS]
    S["replay"] = old + new
    losses = []
    for _ in range(STEPS[S["rule"]]):
        batch = new + S["rng"].sample(old, min(S["m"], len(old)))
        total = 0.0
        for item in batch:                             # ponytail: one decision per pass. Batch with left padding if updates dominate the time
            loss = loss_fn(item) / len(batch)
            loss.backward()
            total += loss.item()
        S["optimizer"].step()
        S["optimizer"].zero_grad()
        losses.append(total)
    return {"loss_before": losses[0], "loss_after": losses[-1], "n": len(batch)}


def learn(body):
    rule = body["rule"]
    if rule != S.get("rule"):
        raise Refused(f"the session was reset for rule {S.get('rule')!r}, not {rule!r}")
    S["hand"] += 1
    if FAKE:                                           # echo what arrived, so the test can check the caller
        return {"loss_before": 1.0, "loss_after": 0.9, "n": len(body["decisions"]), "echo": {
            "rule": rule, "decisions": len(body["decisions"]), "reward": body["reward"], "seat": body["seat"],
            "result_has_later_hand": "auto-resolved" in body["result"], "transcript_turns": len(body["transcript"]),
            "first_decision_turns": len(body["decisions"][0]["messages"]), "second_decision_turns": len(body["decisions"][-1]["messages"])}}
    if rule == "sd":                                   # the frozen model sees how the hand ended and gives the target
        review = {"role": "user", "content": REVIEW.format(result=body["result"])}
        new = [{"messages": d["messages"], "letters": d["letters"], "hand": S["hand"],
                "q": letter_logp([review] + d["messages"], d["letters"], adapter=False).exp()} for d in body["decisions"]]
        return train(new, loss_sd)
    if rule == "pg":                                   # reward minus the seat's running mean, clipped
        total, count = S["seat"].get(body["seat"], (0.0, 0))
        adv = max(-2.0, min(2.0, (body["reward"] - (total / count if count >= 5 else 0.0)) / 10))
        S["seat"][body["seat"]] = (total + body["reward"], count + 1)
        new = [{"messages": d["messages"], "letters": d["letters"], "hand": S["hand"], "a": d["letters"].index(d["chosen"]),
                "logp_then": d["logp"], "adv": adv,
                "base": letter_logp(d["messages"], d["letters"], adapter=False).exp()} for d in body["decisions"]]
        return train(new, loss_pg)
    ids, labels = [], []                               # naive: the first attempt's rule, next-token loss on the environment's text
    for m in body["transcript"]:
        piece = tok(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids += piece
        labels += piece if m["role"] == "user" else [-100] * len(piece)
    x = torch.tensor([ids[-TRAIN_TOKENS:]], device="cuda")
    y = torch.tensor([labels[-TRAIN_TOKENS:]], device="cuda")
    losses = []
    for _ in range(STEPS["naive"]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=y).loss
        loss.backward()
        S["optimizer"].step()
        S["optimizer"].zero_grad()
        losses.append(loss.item())
    return {"loss_before": losses[0], "loss_after": losses[-1], "n": x.shape[1]}


def reset(body):
    rule = body.get("rule")
    S.clear()
    S.update(tag=body.get("tag"), rule=rule, hand=0, replay=[], seat={}, m=int(body.get("replay_m") or 0),
             lr=float(body.get("lr") or LR.get(rule, 0.0)), rng=random.Random(body.get("seed", 0)))
    if not FAKE:
        with torch.no_grad():
            for p, start in zip(params, START):
                p.copy_(start)
        torch.manual_seed(int(body.get("seed", 0)))
        S["optimizer"] = torch.optim.AdamW(params, lr=S["lr"]) if rule in STEPS else None
    return {"rule": rule, "lr": S["lr"], "replay_m": S["m"]}


def expect(body):
    if body["tag"] != S.get("tag"):
        raise Refused(f"the adapter in memory belongs to {S.get('tag')!r}, not to {body['tag']!r}")
    return {"tag": S["tag"], "hands_trained": S.get("hand", 0)}


def score(body):
    letters = body["letters"]
    if body.get("adapter"):
        expect(body)
    if FAKE:                                           # a fixed preference for B, so tests can check the sampling
        weights = [4.0 if k == "B" else 1.0 for k in letters]
        return {"logp": {k: math.log(w / sum(weights)) for k, w in zip(letters, weights)}}
    logp = letter_logp(body["messages"], letters, adapter=bool(body.get("adapter")))
    return {"logp": dict(zip(letters, logp.tolist()))}


def selftest():
    """Fail at start, not in the middle of a paid run: the adapter must begin as a no-op, learn, and reset."""
    msgs = [{"role": "user", "content": "Pick one.\n\nOptions:\nB. CHECK\nC. RAISE to 20\nAnswer with one letter."}]
    reset({"rule": "sd", "tag": "selftest", "replay_m": 0, "seed": 0})
    off, on = letter_logp(msgs, ["B", "C"], adapter=False), letter_logp(msgs, ["B", "C"], adapter=True)
    assert (off - on).abs().max().item() < 1e-2, "a fresh adapter changes the scores"
    target = torch.tensor([0.02, 0.98], device="cuda")
    for _ in range(4):
        out = train([{"messages": msgs, "letters": ["B", "C"], "q": target, "hand": S["hand"]}], loss_sd)
    moved = letter_logp(msgs, ["B", "C"], adapter=True)
    assert moved[1].item() > on[1].item() and out["loss_after"] <= out["loss_before"] + 1e-4, "an update does not move the policy"
    assert (letter_logp(msgs, ["B", "C"], adapter=False) - off).abs().max().item() < 1e-2, "the base model moved"
    reset({"rule": "none", "tag": None})
    assert (letter_logp(msgs, ["B", "C"], adapter=True) - on).abs().max().item() < 1e-2, "a reset does not restore the start"
    print("selftest ok", json.dumps({"base": [round(v, 3) for v in off.tolist()], "after_4_updates": [round(v, 3) for v in moved.tolist()],
                                     "trainable": sum(p.numel() for p in params)}), flush=True)


ROUTES = {"/score": score, "/learn": learn, "/reset": reset, "/expect": expect}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path not in ROUTES:
            return self._send({"error": f"unknown path {self.path}"}, 404)
        started = time.time()
        try:
            with LOCK:
                result = ROUTES[self.path](body)
        except Refused as why:
            print("refused", self.path, why, flush=True)
            return self._send({"error": str(why)}, 409)
        except Exception as exc:                       # for example CUDA out of memory: answer 500 and stay alive
            if not FAKE:
                if S.get("optimizer"):
                    S["optimizer"].zero_grad()
                torch.cuda.empty_cache()
            print("error", self.path, type(exc).__name__, str(exc)[:300], flush=True)
            return self._send({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, 500)
        if self.path != "/score":                      # /score is called for every decision; log the rest
            print(self.path, json.dumps({**{k: v for k, v in result.items()}, "seconds": round(time.time() - started, 2)}), flush=True)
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
    reset({"rule": "none", "tag": None})
    if not FAKE:
        selftest()
    print("ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
