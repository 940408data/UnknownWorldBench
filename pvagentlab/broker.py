"""DashScope Beijing gateway with a persistent, transactional spending ceiling."""
import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
# Yuan per million tokens, using the Beijing on-demand price before discounts.
# For DeepSeek use the peak rate throughout as a conservative estimate.
MODEL_RATES = {
    "qwen-flash": (0.15, 1.5),
    "qwen4-max": (10.0, 30.0),
    "deepseek-v4.1-flash-1214": (2.0, 8.0),
}


class Limit(Exception):
    pass


class Broker:
    def __init__(self, config, path):
        self.path = path
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        self.max_output = config["max_output"]
        self.cap = min(99, config["cost_limit_cny"]) * 1e6
        self.tokens = config["token_limit"]
        self.model = config["model"]
        if self.model not in MODEL_RATES or not 1 <= self.max_output <= 256:
            raise ValueError("Review pricing for this model")
        self.input_rate, self.output_rate = MODEL_RATES[self.model]
        if not os.environ.get("DASHSCOPE_API_KEY"):
            raise RuntimeError("DASHSCOPE_API_KEY required")
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls(
                run TEXT, ts TEXT, digest TEXT, cost REAL, tokens INTEGER,
                model TEXT, input INTEGER, output INTEGER, status TEXT, latency REAL)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_run ON calls(run)")

    def reserve(self, run, prompt):
        bound = len(prompt.encode()) + 256
        if bound > 16000:
            raise Limit("oversized request")
        amount = bound * self.input_rate + self.max_output * self.output_rate
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        with closing(sqlite3.connect(self.path, timeout=60)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            spent = db.execute("SELECT coalesce(sum(cost),0) FROM calls").fetchone()[0]
            used = db.execute("SELECT coalesce(sum(tokens),0) FROM calls WHERE run=?",
                              (run,)).fetchone()[0]
            if spent + amount > self.cap or used + bound + self.max_output > self.tokens:
                raise Limit("budget")
            cursor = db.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?)",
                                (run, datetime.now(timezone.utc).isoformat(), digest, amount,
                                 bound + self.max_output, self.model, 0, 0, "reserved", 0))
            return cursor.lastrowid, digest, amount

    def call(self, run, prompt, seed):
        body = {"model": self.model, "temperature": 0.15, "seed": seed,
                "enable_thinking": False, "max_tokens": self.max_output,
                "messages": [{"role": "user", "content": prompt}]}
        request = urllib.request.Request(URL, json.dumps(body).encode(), headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]})
        row, digest, amount = self.reserve(run, prompt)
        start = time.monotonic()
        tokens_in = tokens_out = 0
        model, reply, status = self.model, "", "ok"
        reasoning_tokens = None
        finish_reason = None
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
            usage = data["usage"]
            tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
            amount = self.input_rate * tokens_in + self.output_rate * tokens_out
            model = data["model"]
            choice = data["choices"][0]
            reply = choice["message"]["content"] or ""
            finish_reason = choice.get("finish_reason")
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        except urllib.error.HTTPError as exc:
            status = f"http_{exc.code}"
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            status = type(exc).__name__
        latency = time.monotonic() - start
        with closing(sqlite3.connect(self.path, timeout=60)) as db, db:
            db.execute("""UPDATE calls SET cost=?,input=?,output=?,status=?,model=?,
                        latency=?, tokens=CASE WHEN ?='ok' THEN ? ELSE tokens END
                        WHERE rowid=?""", (amount, tokens_in, tokens_out, status, model,
                                          latency, status, tokens_in + tokens_out, row))
        return reply, dict(model=model, prompt_hash=digest, tokens_in=tokens_in,
                           tokens_out=tokens_out, latency=latency, cost_cny=amount / 1e6,
                           status=status, call_id=row, finish_reason=finish_reason,
                           reasoning_available=reasoning_tokens is not None,
                           reasoning_tokens=reasoning_tokens)
