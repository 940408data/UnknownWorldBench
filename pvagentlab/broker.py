"""Qwen Beijing gateway with a persistent, transactional spending ceiling."""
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
# Beijing qwen-flash <=128K, in millionths of a yuan per token.
INPUT, OUTPUT = 0.15, 1.5


class Limit(Exception):
    pass


class Broker:
    def __init__(self, config, path):
        self.path = path
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        self.max_output = config["max_output"]
        self.cap = min(99, config["cost_limit_cny"]) * 1e6
        self.tokens = config["token_limit"]
        if config["model"] != "qwen-flash" or not 1 <= self.max_output <= 256:
            raise ValueError("Review pricing for this model")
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
        amount = bound * INPUT + self.max_output * OUTPUT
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
                                 bound + self.max_output, "qwen-flash", 0, 0, "reserved", 0))
            return cursor.lastrowid, digest, amount

    def call(self, run, prompt, seed):
        body = {"model": "qwen-flash", "temperature": 0.15, "seed": seed,
                "enable_thinking": False, "max_tokens": self.max_output,
                "messages": [{"role": "user", "content": prompt}]}
        request = urllib.request.Request(URL, json.dumps(body).encode(), headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]})
        row, digest, amount = self.reserve(run, prompt)
        start = time.monotonic()
        tokens_in = tokens_out = 0
        model, reply, status = "qwen-flash", "", "ok"
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
            usage = data["usage"]
            tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
            amount = INPUT * tokens_in + OUTPUT * tokens_out
            model = data["model"]
            reply = data["choices"][0]["message"]["content"] or ""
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
                           status=status, call_id=row, reasoning_available=False)
