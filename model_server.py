"""One model with one LoRA adapter, for the second attempt (docs/design.md, sections 4 and 5).

POST /score   {"messages", "letters", "adapter", "tag"}  -> {"logp": {letter: log probability over the offered letters}}
POST /learn   {"rule": "sd" | "pg" | "naive" | "teach", "decisions", "result", "reward", "seat", "transcript"} -> {"loss_before", "loss_after", "n"}
              "teach" is the sd update with the target given by the caller for each decision (exploratory control arm)
POST /reset   {"rule", "lr", "replay_m", "seed", "tag"}   adapter back to its start state, new optimizer, empty replay buffer
POST /expect  {"tag"}                                   409 unless the adapter in memory belongs to that training session
GET  /health

Run: python model_server.py PORT [--targets down_proj|all] [--model ID] [--dtype auto|bf16|float32] [--fake]
The clbench system in lora_online/ is the only caller. --fake answers without a model, for tests on a machine with no GPU.
--dtype float32 (the choice since the probe of 2026-12-15, see docs/DECISIONS.md) loads the model in float32 and uses TF32 products.
--dtype auto measures how far bf16 letter scores are from float32 ones (line "probe") and picks by the rule in docs/DECISIONS.md.
At every start the server tests that the adapter learns and resets (line "selftest", with every number). It stops when that test fails.
The log holds one line per call with numbers only. It never holds a prompt of the benchmark.
"""
import gc, json, math, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


FAKE = "--fake" in sys.argv
MODEL = option("--model", "Qwen/Qwen3-4B-Instruct-2507")
TARGETS = {"down_proj": ["down_proj"],                                              # as in ASCENT, for sd and pg
           "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}[option("--targets", "down_proj")]
STEPS = {"sd": 2, "pg": 2, "naive": 3, "teach": 2}     # optimizer steps after one hand
LR = {"sd": 1.5e-4, "pg": 1e-5, "naive": 1e-4, "teach": 1.5e-4}     # used when /reset names no learning rate
REPLAY_HANDS = 50                                      # a stored decision is replayed for at most this many later hands
KL_TO_BASE = 0.1                                       # pg: weight of KL(base policy || student policy)
TRAIN_TOKENS = 2000                                    # naive: only the last 2,000 tokens of a hand are trained on
REVIEW = ("REVIEW. This hand is over. Result: {result}\nBelow is one decision from this hand. "
          "Pick the option that would have been best, knowing this result.")
DTYPE = option("--dtype", "auto")                      # bf16, float32, or auto: bf16 unless the checks at start say it is too coarse
MAX_GAP = 0.05                                         # auto: largest accepted gap, in nats, between bf16 and float32 letter scores
BF16 = DTYPE != "float32"                              # the precision in use: bf16 with autocast, or float32
REFERENCE = {}                                         # auto: float32 letter scores of the untouched model, kept by the probe
STORY = ("A poker decision. You hold the king of hearts and the nine of spades. The board shows a king, a seven and a two. "
         "The pot is 40 chips and your opponent has checked to you.\n")
MENU = "\nOptions:\nB. CHECK\nC. RAISE to 10\nD. RAISE to 30\nAnswer with one letter."
PROBES = (  # made-up decisions in the form the system sends: one short, one as long as a late decision of a real hand
    [{"role": "user", "content": STORY + MENU}],
    [{"role": "user", "content": STORY * 8 + MENU}, {"role": "assistant", "content": "B"}, {"role": "user", "content": STORY * 4 + MENU},
     {"role": "assistant", "content": "C"}, {"role": "user", "content": STORY * 2 + MENU}])
LOCK = threading.Lock()                                # ponytail: one request at a time, one adapter per process
S = {"tag": None}                                      # state of the current training session


class Refused(Exception):
    pass


if not FAKE:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = body = head = None                          # set by load_model()
    model = None                                       # the LoRA wrapper around base, made by attach_adapter()
    LETTER = {}
    for k in "ABCD":
        ids = tok.encode(k, add_special_tokens=False)
        assert len(ids) == 1, f"letter {k} is not one token"
        LETTER[k] = ids[0]


def attach_adapter():
    """Put the LoRA layers into the model. They sit inside its modules, so `body` runs them."""
    global model, params, START
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    model.eval()                                       # no dropout anywhere; gradients still flow to the adapter
    params = [p for p in model.parameters() if p.requires_grad]
    START = [p.detach().clone() for p in params]       # LoRA starts as a no-op (B = 0)


def load_model(float32):
    """Load the model in one precision, in place of the one in memory: a 14B model does not fit twice on one GPU.
    The model is never cast after loading. A cast to bf16 would also round the rotary position buffers it keeps in float32."""
    global base, body, head, model, BF16
    base = body = head = model = None
    gc.collect()
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32 if float32 else torch.bfloat16, device_map={"": 0}).eval()
    body, head = getattr(base, base.base_model_prefix), base.get_output_embeddings().weight
    BF16 = not float32
    torch.backends.cuda.matmul.allow_tf32 = float32    # float32 storage and sums, TF32 products: close to the speed of bf16


def render(messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")


def letter_logp(messages, letters, adapter, grad=False):
    """Log probabilities of the offered letters as the next token. One forward pass, no generation."""
    enc = render(messages)

    def forward():
        with torch.set_grad_enabled(grad):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
                hidden = body(**enc).last_hidden_state[0, -1]
            # Only the rows of the offered letters, in float32: bf16 logits would be rounded to steps of about 0.1.
            return torch.log_softmax(hidden.float() @ head[[LETTER[k] for k in letters]].float().T, dim=-1)

    if adapter or model is None:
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
            "targets": [d.get("target") for d in body["decisions"]],
            "first_decision_turns": len(body["decisions"][0]["messages"]), "second_decision_turns": len(body["decisions"][-1]["messages"])}}
    if rule == "sd":                                   # the frozen model sees how the hand ended and gives the target
        review = {"role": "user", "content": REVIEW.format(result=body["result"])}
        new = [{"messages": d["messages"], "letters": d["letters"], "hand": S["hand"],
                "q": letter_logp([review] + d["messages"], d["letters"], adapter=False).exp()} for d in body["decisions"]]
        return train(new, loss_sd)
    if rule == "teach":                                # the same update; the caller's script gives the target
        new = [{"messages": d["messages"], "letters": d["letters"], "hand": S["hand"],
                "q": torch.tensor(d["target"], dtype=torch.float32, device="cuda")} for d in body["decisions"]]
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
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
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


def probe():
    """Letter scores of the bare model in bf16, then of a fresh float32 load, exact and with TF32 products.
    Returns the bf16 gap in nats. The float32 model stays loaded."""
    letters = ["B", "C", "D"]

    def timed(messages):
        letter_logp(messages, letters, True)           # warm-up
        torch.cuda.synchronize()
        started = time.time()
        out = letter_logp(messages, letters, True)
        torch.cuda.synchronize()
        return out, round(1000 * (time.time() - started), 1)

    load_model(float32=False)
    half = [timed(m) for m in PROBES]
    load_model(float32=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    full = [timed(m) for m in PROBES]
    torch.backends.cuda.matmul.allow_tf32 = True
    fast = [timed(m) for m in PROBES]
    REFERENCE.update(letters=letters, float32=[f[0] for f in full])
    gap = max((h[0] - f[0]).abs().max().item() for h, f in zip(half, full))
    print("probe", json.dumps({
        "bf16_gap": round(gap, 4), "limit": MAX_GAP,
        "tf32_gap": round(max((t[0] - f[0]).abs().max().item() for t, f in zip(fast, full)), 4),
        "gpu_gb_float32": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "prompts": [{"tokens": render(m)["input_ids"].shape[1], "float32": [round(v, 3) for v in f[0].tolist()],
                     "bf16": [round(v, 3) for v in h[0].tolist()], "ms_bf16": h[1], "ms_float32": f[1], "ms_tf32": t[1]}
                    for m, h, f, t in zip(PROBES, half, full, fast)]}), flush=True)
    return gap


def selftest():
    """The adapter must begin as a no-op, learn, leave the base model alone, and reset. Prints every number, then says pass or fail."""
    msgs, letters = PROBES[0], ["B", "C"]
    numbers = lambda t: [round(v, 4) for v in t.tolist()]
    reset({"rule": "sd", "tag": "selftest", "replay_m": 0, "seed": 0})
    off, on = letter_logp(msgs, letters, adapter=False), letter_logp(msgs, letters, adapter=True)
    want = int(on[0] > on[1])                          # train toward the letter the model likes less, so there is room to move
    item = {"messages": msgs, "letters": letters, "q": torch.tensor([0.98 if i == want else 0.02 for i in range(2)], device="cuda")}
    before = [p.detach().clone() for p in params]
    losses, first = [], {}
    for step in range(40):
        loss = loss_sd(item)
        loss.backward()
        if step == 0:
            grads = [p.grad for p in params if p.grad is not None]
            first = {"tensors_with_gradient": len(grads), "adapter_tensors": len(params),
                     "gradient_norm": math.sqrt(sum(g.float().pow(2).sum().item() for g in grads)),
                     "gradient_mean_size": sum(g.abs().sum().item() for g in grads) / max(1, sum(g.numel() for g in grads))}
        S["optimizer"].step()
        S["optimizer"].zero_grad()
        if step == 0:
            first["weight_change_norm"] = math.sqrt(sum((p.detach() - b).float().pow(2).sum().item() for p, b in zip(params, before)))
            first["weight_change_max"] = max((p.detach() - b).abs().max().item() for p, b in zip(params, before))
        losses.append(loss.item())
    moved, base_after = letter_logp(msgs, letters, adapter=True), letter_logp(msgs, letters, adapter=False)
    rate = S["lr"]
    reset({"rule": "none", "tag": None})
    again = letter_logp(msgs, letters, adapter=True)
    long_prompt = letter_logp(PROBES[1], ["B", "C", "D"], adapter=False)
    drift = max((letter_logp(m, REFERENCE["letters"], adapter=False) - r).abs().max().item()
                for m, r in zip(PROBES, REFERENCE["float32"])) if REFERENCE and not BF16 else None
    checks = {"a fresh adapter is a no-op": (off - on).abs().max().item() < 1e-2,
              "the adapter weights are float32": all(p.dtype == torch.float32 for p in params),
              "the first step has a gradient and moves the weights": first["gradient_norm"] > 0 and first["weight_change_norm"] > 0,
              "40 steps raise the trained letter by more than 0.05": (moved[want] - on[want]).item() > 0.05,
              "the loss falls by more than 0.02 from the first 5 steps to the last 5": sum(losses[-5:]) / 5 < sum(losses[:5]) / 5 - 0.02,
              "the base model does not move": (base_after - off).abs().max().item() < 1e-2,
              "a reset restores the start": (again - on).abs().max().item() < 1e-2,
              "the float32 model scores as the probe's untouched float32 copy, within 0.05": drift is None or drift < 0.05}
    print("selftest", json.dumps({
        "precision": "bf16" if BF16 else "float32", "passed": all(checks.values()), "failed": [k for k, v in checks.items() if not v],
        "letters": letters, "trained_letter": letters[want], "base": numbers(off), "fresh_adapter": numbers(on),
        "after_40_steps": numbers(moved), "base_after": numbers(base_after), "after_reset": numbers(again),
        "long_prompt_base": numbers(long_prompt), "distance_to_probe_reference": drift,
        "losses": [round(x, 4) for x in losses], "first_step": first, "weight_dtypes": sorted({str(p.dtype) for p in params}),
        "model_dtype": str(head.dtype), "tf32_products": torch.backends.cuda.matmul.allow_tf32,
        "gpu_gb_peak": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "trainable": sum(p.numel() for p in params), "learning_rate": rate}), flush=True)
    return all(checks.values())


ROUTES = {"/score": score, "/learn": learn, "/reset": reset, "/expect": expect}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send({"status": "ok", "dtype": "fake" if FAKE else "bf16" if BF16 else "float32"})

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
    if not FAKE:
        if DTYPE == "auto":                            # the rule of docs/DECISIONS.md: bf16 unless its scores are too far from float32
            if probe() <= MAX_GAP:                     # the probe leaves the float32 model loaded
                load_model(float32=False)
        else:
            load_model(float32=DTYPE == "float32")
        attach_adapter()
        passed = selftest()
        if not passed and DTYPE == "auto" and BF16:    # ... or unless the adapter does not learn in bf16
            print("precision: bf16 failed the self-test, trying float32", flush=True)
            load_model(float32=True)
            attach_adapter()
            passed = selftest()
        if not passed:
            sys.exit("the self-test failed: the selftest line above holds every number")
        print("precision", "bf16" if BF16 else "float32", flush=True)
    reset({"rule": "none", "tag": None})
    print("ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
