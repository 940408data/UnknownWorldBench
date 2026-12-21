"""Trusted, in-memory oracle. Session state is private to one run."""
from threading import RLock


class Oracle:
    def __init__(self, x, y, initial, additional, feedback=True, *, feedback_values=None):
        if not 0 < len(initial) < len(initial) + additional <= len(x) == len(y):
            raise ValueError("bad sizes")
        if feedback_values is not None and len(feedback_values) != len(y):
            raise ValueError("bad feedback size")
        self.x = x
        self._y = y
        self._feedback_values = y if feedback_values is None else feedback_values
        self._initial = tuple(initial)
        self._cap = len(initial) + additional
        self.feedback = feedback
        self._lock = RLock()
        self._seen = {}
        self._closed = False
        self.events = []

    def describe(self):
        return {"x": self.x.tolist(), "goal": "maximize", "budget": self._cap}

    def status(self):
        with self._lock:
            return {"left": self._cap - len(self._seen), "seen": dict(self._seen),
                    "closed": self._closed}

    def _reject(self, reason):
        self.events.append({"event": "rejected", "reason": reason})
        raise ValueError(reason)

    def initialize(self, ids):
        with self._lock:
            if self._seen or tuple(ids) != self._initial:
                self._reject("initialization")
            return self._record(self._initial, True)

    def query(self, ids):
        with self._lock:
            if not self._seen or self._closed:
                self._reject("inactive")
            return self._record(tuple(ids), False)

    def _record(self, ids, initial):
        if not ids or any(type(i) is not int or i < 0 or i >= len(self.x) for i in ids):
            self._reject("invalid")
        if len(set(ids)) != len(ids) or any(i in self._seen for i in ids):
            self._reject("duplicate")
        if len(ids) > self._cap - len(self._seen):
            self._reject("exhausted")
        values = self._y if initial else self._feedback_values
        result = [(i, float(values[i]) if initial or self.feedback else None) for i in ids]
        self._seen.update(result)
        self.events.append({"event": "initialize" if initial else "query",
                            "observations": result, "left": self._cap - len(self._seen)})
        return result

    def submit(self, candidate):
        with self._lock:
            if self._closed or not self._seen:
                self._reject("inactive")
            if type(candidate) is not int or not 0 <= candidate < len(self.x):
                self._reject("invalid")
            self._closed = True
            self.events.append({"event": "submit", "candidate": candidate})
            return tuple(self._seen)
