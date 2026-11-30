"""
Minimal text-generation notepad (2022 webui style).
Only needs: torch, transformers  (+ peft for LoRAs).  No gradio, no flask.

    python notepad.py [--port 7860] [--model NAME] [--listen]

Models: any HF repo id, folders inside ./models, or models already in the HF cache.
LoRAs:  PEFT adapter folders inside ./loras.
"""
import argparse, json, os, random, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)
from transformers.generation.logits_process import (
    EpsilonLogitsWarper, EtaLogitsWarper, LogitsProcessor, LogitsProcessorList, TemperatureLogitsWarper,
    TopKLogitsWarper, TopPLogitsWarper, TypicalLogitsWarper)

ROOT = Path(__file__).resolve().parent
MODELS_DIR, LORAS_DIR, PRESETS_DIR = ROOT / "models", ROOT / "loras", ROOT / "presets"
for d in (MODELS_DIR, LORAS_DIR, PRESETS_DIR):
    d.mkdir(exist_ok=True)

# Presets only list what differs from the UI defaults; everything else resets to default.
DEFAULT_PRESETS = {
    "Default":     dict(temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.15),
    "Creative":    dict(temperature=1.0, top_p=0.95, top_k=0, repetition_penalty=1.1),
    "Precise":     dict(temperature=0.3, top_p=0.5, top_k=20, repetition_penalty=1.2),
    "Greedy":      dict(do_sample=False, top_k=0, top_p=1.0, temperature=1.0),
    "Typical":     dict(temperature=0.8, top_k=0, top_p=1.0, typical_p=0.2, repetition_penalty=1.1),
    "Eta":         dict(temperature=0.9, top_k=0, top_p=1.0, eta_cutoff=10, repetition_penalty=1.1),
    "TFS + Top-A": dict(temperature=0.7, top_k=0, top_p=1.0, tfs=0.95, top_a=0.2, repetition_penalty=1.15),
    "Mirostat":    dict(temperature=1.0, mirostat_mode=2, mirostat_tau=5.0, mirostat_eta=0.1, repetition_penalty=1.1),
    "Contrastive": dict(do_sample=False, penalty_alpha=0.6, top_k=4, temperature=1.0, top_p=1.0),
}
for name, p in DEFAULT_PRESETS.items():
    f = PRESETS_DIR / f"{name}.json"
    if not f.exists():
        f.write_text(json.dumps(p, indent=2))


class State:
    model = tokenizer = None
    model_name = None
    loras: list = []
    lock = threading.Lock()          # one generation / load at a time
    stop = threading.Event()


S = State()
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- model mgmt
def hf_cache_models():
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    out = []
    if hub.is_dir():
        for d in sorted(hub.iterdir()):
            if d.name.startswith("models--") and any((d / "snapshots").glob("*/config.json")):
                out.append(d.name[len("models--"):].replace("--", "/"))
    return out


def list_models():
    local = [d.name for d in sorted(MODELS_DIR.iterdir()) if (d / "config.json").exists()]
    return local + [m for m in hf_cache_models() if m not in local]


def list_loras():
    return [d.name for d in sorted(LORAS_DIR.iterdir()) if (d / "adapter_config.json").exists()]


def resolve_model(name):
    p = MODELS_DIR / name
    return str(p) if p.is_dir() else name


def unload():
    S.model = S.tokenizer = S.model_name = None
    S.loras = []
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(name, dtype="auto"):
    unload()
    path = resolve_model(name)
    t = time.time()
    dt = {"auto": "auto", "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if DEVICE == "cpu" and dt in ("auto", torch.float16):
        dt = torch.float32  # fp16 matmuls on CPU are slow / unsupported
    kw = dict(dtype=dt)
    try:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **kw)
    except Exception:
        tok = AutoTokenizer.from_pretrained(path)          # not cached -> download
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    model.to(DEVICE).eval()
    S.model, S.tokenizer, S.model_name = model, tok, name
    n = sum(p.numel() for p in model.parameters())
    return f"Loaded {name} ({n/1e6:.0f}M params, {next(model.parameters()).dtype}, {DEVICE}) in {time.time()-t:.1f}s"


def apply_loras(names):
    if S.model is None:
        raise RuntimeError("Load a model first")
    from peft import PeftModel
    model = S.model
    if isinstance(model, PeftModel):            # strip previous adapters, keep base weights
        model = model.unload()
    S.loras = []
    if names:
        model = PeftModel.from_pretrained(model, str(LORAS_DIR / names[0]), adapter_name=names[0])
        for n in names[1:]:
            model.load_adapter(str(LORAS_DIR / n), adapter_name=n)
        if len(names) > 1:
            model.base_model.set_adapter(names)   # activate all at once
        model.to(DEVICE).eval()
        S.loras = list(names)
    S.model = model
    return f"LoRAs active: {', '.join(names)}" if names else "LoRAs removed"


# ---------------------------------------------------------------- generation
class StopOnFlag(StoppingCriteria):
    """Stops on the global flag; also records how many tokens exist so far."""
    length = 0

    def __call__(self, input_ids, scores, **kw):
        self.length = input_ids.shape[1]
        return S.stop.is_set()


NEG_INF = -float("inf")


class RepetitionPenaltyRange(LogitsProcessor):
    """repetition_penalty applied only to the last `rng` tokens (0 = whole context)."""
    def __init__(self, penalty, rng):
        self.penalty, self.rng = penalty, rng

    def __call__(self, input_ids, scores):
        ids = input_ids[:, -self.rng:] if self.rng > 0 else input_ids
        s = torch.gather(scores, 1, ids)
        s = torch.where(s < 0, s * self.penalty, s / self.penalty)
        return scores.scatter(1, ids, s)


class TailFree(LogitsProcessor):
    """Tail free sampling: cut where the 2nd derivative of the sorted probs flattens out."""
    def __init__(self, z, keep=1):
        self.z, self.keep = z, keep

    def __call__(self, input_ids, scores):
        sorted_logits, idx = torch.sort(scores, descending=True)
        d2 = sorted_logits.softmax(-1).diff().diff().abs()
        cdf = (d2 / d2.sum(-1, keepdim=True)).cumsum(-1)
        rm = cdf > self.z
        b = scores.shape[0]
        rm = torch.cat((torch.zeros(b, 1, dtype=torch.bool, device=scores.device), rm,
                        torch.ones(b, 1, dtype=torch.bool, device=scores.device)), -1)
        rm[:, :self.keep] = False
        return scores.masked_fill(rm.scatter(1, idx, rm), NEG_INF)


class TopA(LogitsProcessor):
    """Drop tokens with prob < top_a * max_prob^2."""
    def __init__(self, a):
        self.a = a

    def __call__(self, input_ids, scores):
        probs = scores.softmax(-1)
        pmax = probs.max(-1, keepdim=True).values
        return scores.masked_fill(probs < pmax.pow(2) * self.a, NEG_INF)


class Mirostat2(LogitsProcessor):
    """Mirostat v2: samples itself, keeps only the chosen token, adapts mu toward target surprise tau."""
    def __init__(self, tau, eta):
        self.tau, self.eta, self.mu = tau, eta, 2 * tau

    def __call__(self, input_ids, scores):
        out = torch.full_like(scores, NEG_INF)
        for b in range(scores.shape[0]):
            sl, idx = torch.sort(scores[b], descending=True)
            surprise = -torch.log2(sl.softmax(-1))
            k = int((surprise <= self.mu).sum())          # tokens below current surprise ceiling
            sl, idx = sl[:max(k, 1)], idx[:max(k, 1)]
            p = sl.softmax(-1)
            i = torch.multinomial(p, 1)
            self.mu -= self.eta * (float(-torch.log2(p[i])) - self.tau)
            out[b, idx[i]] = 0.0
        return out


def f(p, k, d):
    try:
        return float(p.get(k, d))
    except (TypeError, ValueError):
        return d


def build_gen_kwargs(p, tok):
    """Returns (generate kwargs, our ordered logits processors).
    HF's own warpers are neutralised so the sampler order is ours (2023 webui order):
    rep. penalty -> [CFG] -> temperature -> top_k -> top_p -> typical -> epsilon -> eta -> tfs -> top_a
    or with mirostat: rep. penalty -> temperature -> mirostat."""
    procs = LogitsProcessorList()
    g = dict(do_sample=bool(p.get("do_sample", True)), num_beams=int(f(p, "num_beams", 1)),
             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
             # neutralise model/generation_config defaults; we apply these ourselves
             temperature=1.0, top_k=0, top_p=1.0, typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
             repetition_penalty=1.0)

    rp = f(p, "repetition_penalty", 1.0)
    if rp != 1.0:
        procs.append(RepetitionPenaltyRange(rp, int(f(p, "repetition_penalty_range", 0))))
    if f(p, "encoder_repetition_penalty", 1.0) != 1.0:
        g["encoder_repetition_penalty"] = f(p, "encoder_repetition_penalty", 1.0)
    if int(f(p, "no_repeat_ngram_size", 0)) > 0:
        g["no_repeat_ngram_size"] = int(f(p, "no_repeat_ngram_size", 0))
    if int(f(p, "min_length", 0)) > 0:
        g["min_new_tokens"] = int(f(p, "min_length", 0))

    gs = f(p, "guidance_scale", 1.0)
    if gs != 1.0:   # classifier-free guidance (HF runs it before our processors)
        g["guidance_scale"] = gs
        neg = p.get("negative_prompt", "")
        if neg:
            nid = tok(neg, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
            g["negative_prompt_ids"], g["negative_prompt_attention_mask"] = nid, torch.ones_like(nid)

    bans = []
    if p.get("ban_eos") and tok.eos_token_id is not None:
        bans.append(tok.eos_token_id)
    for t in str(p.get("custom_token_bans", "")).replace(" ", "").split(","):
        if t.isdigit():
            bans.append(int(t))
    if bans:
        g["suppress_tokens"] = bans

    pa = f(p, "penalty_alpha", 0.0)
    if pa > 0:   # contrastive search lives in a hub repo in transformers >= 4.56
        g.update(penalty_alpha=pa, top_k=max(int(f(p, "top_k", 4)), 2), do_sample=False,
                 custom_generate="transformers-community/contrastive-search", trust_remote_code=True)
        return g, procs

    if g["num_beams"] > 1:
        g["length_penalty"] = f(p, "length_penalty", 1.0)
        g["early_stopping"] = bool(p.get("early_stopping", False))

    temp = f(p, "temperature", 1.0)
    if int(f(p, "mirostat_mode", 0)) > 0:
        if temp > 0 and temp != 1.0:
            procs.append(TemperatureLogitsWarper(temp))
        procs.append(Mirostat2(f(p, "mirostat_tau", 5.0), f(p, "mirostat_eta", 0.1)))
        g["do_sample"] = True
    elif g["do_sample"]:
        if temp != 1.0:
            procs.append(TemperatureLogitsWarper(max(temp, 1e-4)))
        if int(f(p, "top_k", 0)) > 0:
            procs.append(TopKLogitsWarper(int(f(p, "top_k", 0))))
        if f(p, "top_p", 1.0) < 1.0:
            procs.append(TopPLogitsWarper(f(p, "top_p", 1.0)))
        if f(p, "typical_p", 1.0) < 1.0:
            procs.append(TypicalLogitsWarper(f(p, "typical_p", 1.0)))
        if f(p, "epsilon_cutoff", 0.0) > 0:     # UI value is in units of 1e-4, like the 2023 webui
            procs.append(EpsilonLogitsWarper(f(p, "epsilon_cutoff", 0.0) * 1e-4))
        if f(p, "eta_cutoff", 0.0) > 0:
            procs.append(EtaLogitsWarper(f(p, "eta_cutoff", 0.0) * 1e-4, device=DEVICE))
        if f(p, "tfs", 1.0) < 1.0:
            procs.append(TailFree(f(p, "tfs", 1.0)))
        if f(p, "top_a", 0.0) > 0:
            procs.append(TopA(f(p, "top_a", 0.0)))
    return g, procs


def generate_stream(prompt, p):
    """Yields text chunks. Caller must hold S.lock."""
    tok, model = S.tokenizer, S.model
    seed = int(p.get("seed", -1))
    seed = random.randint(0, 2**31 - 1) if seed == -1 else seed
    torch.manual_seed(seed)

    ids = tok(prompt, return_tensors="pt", add_special_tokens=bool(p.get("add_bos", False))).input_ids
    trunc = int(p.get("truncation_length", 2048))
    max_new = int(p.get("max_new_tokens", 200))
    ctx = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", None) or trunc
    limit = min(trunc, ctx)
    keep = max(1, limit - max_new)
    if ids.shape[1] > keep:
        ids = ids[:, -keep:]
    if p.get("auto_max_new_tokens"):          # fill the rest of the context
        max_new = max(1, limit - ids.shape[1])
    ids = ids.to(DEVICE)

    stops = [s.encode().decode("unicode_escape") for s in p.get("stopping_strings", []) if s]
    skip_special = bool(p.get("skip_special_tokens", True))
    S.stop.clear()
    g, procs = build_gen_kwargs(p, tok)
    g["max_new_tokens"] = max_new
    g["logits_processor"] = procs

    if g["num_beams"] > 1:   # beam search can't stream
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 stopping_criteria=StoppingCriteriaList([StopOnFlag()]), **g)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=skip_special)
        for s in stops:
            if s in text:
                text = text[:text.index(s)]
        yield text, out.shape[1] - ids.shape[1], seed
        return

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=skip_special)
    err = []
    crit = StopOnFlag()
    plen = ids.shape[1]

    def run():
        try:
            with torch.no_grad():
                model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), streamer=streamer,
                               stopping_criteria=StoppingCriteriaList([crit]), **g)
        except Exception as e:
            err.append(e)
            streamer.end()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    produced = ""
    for chunk in streamer:
        n = max(0, crit.length - plen)
        produced += chunk
        hit = next((s for s in stops if s in produced), None)
        if hit:
            cut = produced.index(hit)
            yield chunk[:max(0, len(chunk) - (len(produced) - cut))], n, seed
            S.stop.set()
            break
        yield chunk, n, seed
    th.join()
    if err:
        raise err[0]
    yield "", max(0, crit.length - plen), seed   # final token count


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = (ROOT / "notepad.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/status":
            self._json(dict(model=S.model_name, loras=S.loras, device=DEVICE, models=list_models(),
                            lora_list=list_loras(), presets=sorted(f.stem for f in PRESETS_DIR.glob("*.json"))))
        elif self.path.startswith("/api/preset/"):
            f = PRESETS_DIR / (Path(self.path[len("/api/preset/"):]).name.replace("%20", " ") + ".json")
            self._json(json.loads(f.read_text()) if f.exists() else {}, 200 if f.exists() else 404)
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/api/stop":
                S.stop.set()
                return self._json(dict(ok=True))
            if self.path == "/api/tokens":
                n = len(S.tokenizer(body.get("text", "")).input_ids) if S.tokenizer else 0
                return self._json(dict(tokens=n))
            if self.path == "/api/preset/save":
                name = Path(body["name"]).name
                (PRESETS_DIR / f"{name}.json").write_text(json.dumps(body["params"], indent=2))
                return self._json(dict(ok=True))
            if self.path in ("/api/load", "/api/unload", "/api/loras"):
                S.stop.set()
                with S.lock:
                    if self.path == "/api/load":
                        msg = load_model(body["model"], body.get("dtype", "auto"))
                        if body.get("loras"):
                            msg += " | " + apply_loras(body["loras"])
                    elif self.path == "/api/loras":
                        msg = apply_loras(body.get("loras", []))
                    else:
                        unload()
                        msg = "Model unloaded"
                print(msg)
                return self._json(dict(ok=True, msg=msg))
            if self.path == "/api/generate":
                if S.model is None:
                    return self._json(dict(error="No model loaded"), 400)
                if not S.lock.acquire(timeout=0.1):
                    return self._json(dict(error="Busy"), 409)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    t0 = time.time()
                    n = seed = 0
                    for chunk, n, seed in generate_stream(body.get("prompt", ""), body.get("params", {})):
                        if chunk:
                            self.wfile.write((json.dumps(dict(t=chunk)) + "\n").encode())
                            self.wfile.flush()
                    dt = time.time() - t0
                    self.wfile.write((json.dumps(dict(done=True, tokens=n, seconds=round(dt, 2), seed=seed,
                                                      tps=round(n / dt, 2) if dt else 0)) + "\n").encode())
                except (BrokenPipeError, ConnectionResetError):
                    S.stop.set()
                except Exception as e:
                    traceback.print_exc()
                    try:
                        self.wfile.write((json.dumps(dict(error=str(e))) + "\n").encode())
                    except Exception:
                        pass
                finally:
                    S.lock.release()
                return
            self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self._json(dict(error=str(e)), 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--listen", action="store_true", help="bind 0.0.0.0 instead of 127.0.0.1")
    ap.add_argument("--model", help="model to load on start")
    ap.add_argument("--lora", nargs="*", default=[], help="LoRA(s) from ./loras to apply on start")
    a = ap.parse_args()
    if a.model:
        print(load_model(a.model))
        if a.lora:
            print(apply_loras(a.lora))
    host = "0.0.0.0" if a.listen else "127.0.0.1"
    print(f"Notepad running on http://{'localhost' if not a.listen else host}:{a.port}  (device: {DEVICE})")
    ThreadingHTTPServer((host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
