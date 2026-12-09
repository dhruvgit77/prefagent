"""Live demo server: ask any question and watch the real PrefAgent pipeline run.

    python scripts/13_live_server.py            # then open http://127.0.0.1:8000/
    python scripts/13_live_server.py --port 8123

For each question it runs the same code as the labelling pipeline, and streams every step:
  1. four candidate answers, one per persona (the diversity factor)
  2. round 1: three judges score the answers independently
  3. round 2: each judge sees the others' verdicts and scores again (the deliberation factor)
  4. aggregate: chosen / rejected, panel agreement a, soft label e = min(0.5, 0.5(1 - a)),
     and the margin x* = ln((1 - e) / e) where the loss stops pushing

One question costs 4 generation calls plus 6 judge calls, against the free-tier quota in
configs/agents.yaml. Responses are cached, so repeating a question is free. Every finished run is
saved to outputs/live/ so the page can replay it with no network (a safety net for a demo).

The server listens on 127.0.0.1 only and keeps API keys on the server side.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import random
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefagent.agents.judge import Judge, aggregate  # noqa: E402
from prefagent.config import load_config  # noqa: E402
from prefagent.llm.client import ChatRequest, LLMClient  # noqa: E402

SITE = ROOT / "site"
RUNS = ROOT / "outputs" / "live"
PERSONA_NAMES = ["Direct", "Step by step", "Expert", "Sceptic"]
MAX_PROMPT = 600
EPS_MAX = 0.5

log = logging.getLogger("live")
busy = threading.Lock()


def soft_label(a: float) -> dict:
    eps = min(0.5, EPS_MAX * (1 - a))
    return {"eps": eps, "target": 1 - eps,
            "xstar": None if eps <= 1e-9 else math.log((1 - eps) / eps)}


def run_pipeline(cfg: dict, client: LLMClient, prompt: str, emit) -> dict:
    """Run generation + panel judging for one prompt, calling emit(event) as steps finish."""
    t0 = time.time()
    run_id = uuid.uuid4().hex[:8]
    gcfg = cfg["generation"]
    judge = Judge(client, cfg)
    panel = cfg["judging"]["panel"]["judges"]
    emit({"t": "start", "prompt": prompt, "generator": gcfg["model"], "judges": panel})

    # 1. candidates, one per persona, in parallel
    suffix = f" {gcfg['length_instruction']}" if gcfg.get("length_instruction") else ""

    def gen(k: int):
        s = time.time()
        req = ChatRequest(model=gcfg["model"], temperature=gcfg["temperature"],
                          top_p=gcfg["top_p"], max_tokens=gcfg["max_tokens"], sample_idx=0,
                          messages=[{"role": "system",
                                     "content": gcfg["multi_persona"][k] + suffix},
                                    {"role": "user", "content": prompt}],
                          tag=f"live-gen:{run_id}")
        r = client.chat(req)
        return k, r.text.strip(), r.finish_reason, int((time.time() - s) * 1000)

    cands: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(gen, k) for k in range(len(gcfg["multi_persona"]))]):
            try:
                k, text, finish, ms = fut.result()
            except Exception as e:  # one failed persona should not end the demo
                emit({"t": "warn", "msg": f"A candidate failed: {type(e).__name__}"})
                continue
            if not text or finish == "length":
                emit({"t": "warn", "msg": f"Persona {PERSONA_NAMES[k]} was cut off and dropped"})
                continue
            cands.append({"persona": k, "name": PERSONA_NAMES[k], "text": text, "ms": ms})
            emit({"t": "cand", "persona": k, "name": PERSONA_NAMES[k], "text": text, "ms": ms})
    cands.sort(key=lambda c: c["persona"])
    if len(cands) < 2:
        raise RuntimeError("Fewer than two usable candidate answers came back.")
    texts = [c["text"] for c in cands]
    emit({"t": "cands_done", "n": len(cands), "order": [c["name"] for c in cands]})

    # 2 and 3. two judging rounds, each round's three judges in parallel
    def verdict_event(v, rnd: int, ms: int) -> dict:
        return {"t": "verdict", "round": rnd, "judge": v.judge, "ms": ms,
                "overall": [round(v.overall(i), 2) for i in range(len(texts))],
                "scores": v.scores, "best": v.best, "worst": v.worst,
                "rationale": v.rationale}

    def call(j: str, k: int, rnd: int, peers=None, self_idx=None):
        s = time.time()
        v = judge.call(j, prompt, texts, f"live|{run_id}|r{rnd}|{k}", round_no=rnd,
                       peers=peers, self_idx=self_idx)
        return j, v, int((time.time() - s) * 1000)

    rounds: dict[int, list] = {1: [], 2: []}
    emit({"t": "round", "round": 1})
    with ThreadPoolExecutor(max_workers=len(panel)) as ex:
        for fut in as_completed([ex.submit(call, j, k, 1) for k, j in enumerate(panel)]):
            j, v, ms = fut.result()
            if v is None:
                emit({"t": "verdict", "round": 1, "judge": j, "failed": True, "ms": ms})
                continue
            rounds[1].append(v)
            emit(verdict_event(v, 1, ms))
    if not rounds[1]:
        raise RuntimeError("No judge returned a valid verdict in round 1.")

    emit({"t": "round", "round": 2})
    r1 = sorted(rounds[1], key=lambda v: panel.index(v.judge))
    with ThreadPoolExecutor(max_workers=len(panel)) as ex:
        futs = []
        for k, j in enumerate(panel):
            self_idx = next((p for p, v in enumerate(r1) if v.judge == j), None)
            futs.append(ex.submit(call, j, k, 2, r1, self_idx))
        for fut in as_completed(futs):
            j, v, ms = fut.result()
            if v is None:
                emit({"t": "verdict", "round": 2, "judge": j, "failed": True, "ms": ms})
                continue
            rounds[2].append(v)
            emit(verdict_event(v, 2, ms))

    # 4. aggregate the final round exactly as the training pipeline does
    final = rounds[2] or rounds[1]
    agg = aggregate(final, len(texts), random.Random(f"live|{run_id}"))
    if agg is None:
        out = {"t": "final", "tie": True, "calls": len(rounds[1]) + len(rounds[2]),
               "seconds": round(time.time() - t0, 1)}
    else:
        out = {"t": "final", "tie": False, "chosen": agg["chosen"], "rejected": agg["rejected"],
               "means": [round(m, 2) for m in agg["mean_scores"]],
               "agreement": agg["agreement"], "n_final": agg["n_final"],
               "calls": len(rounds[1]) + len(rounds[2]),
               "seconds": round(time.time() - t0, 1), **soft_label(agg["agreement"])}
    emit(out)
    return {"id": run_id, "prompt": prompt, "ts": time.time()}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"      # response ends when we close: simple streaming
    cfg: dict
    client: LLMClient | None = None

    def log_message(self, fmt, *args):   # quiet access log
        log.debug(fmt, *args)

    # -- helpers ---------------------------------------------------------
    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, rel: str) -> None:
        p = (SITE / rel.lstrip("/")).resolve()
        if SITE.resolve() not in p.parents and p != SITE.resolve() or not p.is_file():
            return self._json(404, {"error": "not found"})
        kinds = {".html": "text/html; charset=utf-8", ".pdf": "application/pdf",
                 ".png": "image/png", ".js": "text/javascript", ".css": "text/css"}
        body = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kinds.get(p.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/status":
            has_key = bool(os.environ.get("GROQ_API_KEY"))
            runs = sorted(RUNS.glob("*.json")) if RUNS.exists() else []
            return self._json(200, {"live": has_key, "saved_runs": len(runs),
                                    "generator": self.cfg["generation"]["model"],
                                    "judges": self.cfg["judging"]["panel"]["judges"]})
        if path == "/api/replay":
            runs = sorted(RUNS.glob("*.json")) if RUNS.exists() else []
            if not runs:
                return self._json(404, {"error": "no saved runs yet"})
            return self._json(200, json.loads(runs[-1].read_text()))
        if path in ("/", ""):
            path = "/demo.html"
        self._file(path)

    def do_POST(self):
        if self.path != "/api/ask":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            prompt = str(json.loads(self.rfile.read(min(n, 10_000)) or b"{}").get("prompt", "")).strip()
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {"error": "bad request"})
        if not prompt:
            return self._json(400, {"error": "Ask a question first."})
        if len(prompt) > MAX_PROMPT:
            return self._json(400, {"error": f"Keep the question under {MAX_PROMPT} characters."})
        if self.client is None:
            return self._json(503, {"error": "No GROQ_API_KEY in .env, so live mode is off. "
                                             "Use Replay last run."})
        if not busy.acquire(blocking=False):
            return self._json(429, {"error": "A question is already running. Wait for it to finish."})

        q: queue.Queue = queue.Queue()
        events: list[dict] = []

        def emit(ev: dict) -> None:
            ev["at"] = round(time.time() - t_start, 2)
            events.append(ev)
            q.put(ev)

        def work() -> None:
            try:
                run_pipeline(self.cfg, self.client, prompt, emit)
                RUNS.mkdir(parents=True, exist_ok=True)
                (RUNS / f"{int(time.time())}.json").write_text(
                    json.dumps({"prompt": prompt, "events": events}))
            except Exception as e:
                log.exception("live run failed")
                emit({"t": "error", "msg": f"{type(e).__name__}: {str(e)[:200]}"})
            finally:
                q.put(None)
                busy.release()

        t_start = time.time()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        threading.Thread(target=work, daemon=True).start()
        try:
            while (ev := q.get()) is not None:
                self.wfile.write((json.dumps(ev) + "\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log.info("client left mid-run; the run finishes in the background")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    Handler.cfg = cfg
    try:
        Handler.client = LLMClient(cfg)            # also loads .env into the environment
    except Exception as e:
        log.warning("LLM client unavailable (%s); replay mode only", e)
    if not os.environ.get("GROQ_API_KEY"):
        Handler.client = None
        log.warning("GROQ_API_KEY not set: live questions are off, replay still works")
    srv = None
    for port in range(args.port, args.port + 20):      # port busy? take the next free one
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            log.info("port %d is busy, trying %d", port, port + 1)
    if srv is None:
        raise SystemExit(f"No free port between {args.port} and {args.port + 19}.")
    log.info("PrefAgent live demo: http://127.0.0.1:%d/   (Ctrl+C to stop)", srv.server_address[1])
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
