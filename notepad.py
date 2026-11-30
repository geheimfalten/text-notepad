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

ROOT = Path(__file__).resolve().parent
MODELS_DIR, LORAS_DIR, PRESETS_DIR = ROOT / "models", ROOT / "loras", ROOT / "presets"
for d in (MODELS_DIR, LORAS_DIR, PRESETS_DIR):
    d.mkdir(exist_ok=True)

DEFAULT_PRESETS = {
    "Default":  dict(do_sample=True, temperature=0.7, top_p=0.9, top_k=40, typical_p=1.0, repetition_penalty=1.15,
                     no_repeat_ngram_size=0, min_length=0, num_beams=1, length_penalty=1.0),
    "Creative": dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=0, typical_p=1.0, repetition_penalty=1.1,
                     no_repeat_ngram_size=0, min_length=0, num_beams=1, length_penalty=1.0),
    "Precise":  dict(do_sample=True, temperature=0.3, top_p=0.5, top_k=20, typical_p=1.0, repetition_penalty=1.2,
                     no_repeat_ngram_size=0, min_length=0, num_beams=1, length_penalty=1.0),
    "Greedy":   dict(do_sample=False, temperature=1.0, top_p=1.0, top_k=0, typical_p=1.0, repetition_penalty=1.0,
                     no_repeat_ngram_size=0, min_length=0, num_beams=1, length_penalty=1.0),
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


def build_gen_kwargs(p, tok):
    g = dict(max_new_tokens=int(p.get("max_new_tokens", 200)),
             do_sample=bool(p.get("do_sample", True)),
             repetition_penalty=float(p.get("repetition_penalty", 1.0)),
             num_beams=int(p.get("num_beams", 1)),
             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if g["do_sample"]:
        g.update(temperature=max(float(p.get("temperature", 1.0)), 1e-4),
                 top_p=float(p.get("top_p", 1.0)),
                 top_k=int(p.get("top_k", 0)),
                 typical_p=float(p.get("typical_p", 1.0)))
    if int(p.get("no_repeat_ngram_size", 0)) > 0:
        g["no_repeat_ngram_size"] = int(p["no_repeat_ngram_size"])
    if int(p.get("min_length", 0)) > 0:
        g["min_new_tokens"] = int(p["min_length"])
    if g["num_beams"] > 1:
        g["length_penalty"] = float(p.get("length_penalty", 1.0))
        g["early_stopping"] = bool(p.get("early_stopping", False))
    if p.get("ban_eos") and tok.eos_token_id is not None:
        g["suppress_tokens"] = [tok.eos_token_id]
    return g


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
    keep = max(1, min(trunc, ctx) - max_new)
    if ids.shape[1] > keep:
        ids = ids[:, -keep:]
    ids = ids.to(DEVICE)

    stops = [s.encode().decode("unicode_escape") for s in p.get("stopping_strings", []) if s]
    S.stop.clear()
    g = build_gen_kwargs(p, tok)

    if g["num_beams"] > 1:   # beam search can't stream
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 stopping_criteria=StoppingCriteriaList([StopOnFlag()]), **g)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        for s in stops:
            if s in text:
                text = text[:text.index(s)]
        yield text, out.shape[1] - ids.shape[1], seed
        return

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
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
