"""Background computation queue for long-running analyses (UMAP, markers, NMF, labels)."""
from __future__ import annotations

import asyncio
import logging
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import orjson

POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="orrery-compute")
LOCK = threading.RLock()
JOBS: dict[str, "Work"] = {}


class Work:
    def __init__(self, label: str, rev: str):
        self.label = label
        self.rev = rev
        self.id = secrets.token_urlsafe(24)
        self.completed = threading.Event()
        self.created = time.monotonic()
        self.done: float | None = None
        self.state = "queued"
        self.text = "Waiting for an analysis slot"
        self.error: str | None = None
        self.result: Any = None
        self.serial = 0
        self.listeners: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.changed = threading.Condition(LOCK)

    def report(self, text: str, state: str = "running") -> None:
        with LOCK:
            self.text = str(text)
            self.state = state
            self.serial += 1
            if state in ("done", "failed"):
                self.done = time.monotonic()
                self.completed.set()
            self.changed.notify_all()
            for loop, ev in self.listeners:
                loop.call_soon_threadsafe(ev.set)

    def snapshot(self, after: int | None = None) -> dict[str, Any]:
        with LOCK:
            if after is not None:
                self.changed.wait_for(
                    lambda: self.serial > int(after) or self.done is not None,
                    timeout=12.0,
                )
            ans: dict[str, Any] = {
                "job": self.id,
                "action": self.label,
                "state": self.state,
                "message": self.text,
                "serial": self.serial,
                "elapsed": round((self.done or time.monotonic()) - self.created, 3),
                "rev": self.rev,
            }
            if self.state == "done":
                ans["result"] = self.result
            if self.error:
                ans["error"] = self.error
            return ans

    def run(self, func: Callable[[Callable[[str], None]], Any]) -> None:
        try:
            self.report("Reading selected data")
            self.result = func(self.report)
            self.report("Ready", "done")
        except Exception as exc:
            if isinstance(exc, ValueError):
                self.error = str(exc)
            else:
                logging.exception("Failed analysis job %s", self.label)
                self.error = f"Analysis failed: {exc}"
            self.report(self.error, "failed")

    async def events(self):
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        ticket = (loop, ev)
        with LOCK:
            self.listeners.add(ticket)
        try:
            while True:
                ev.clear()
                snap = self.snapshot()
                yield b"data: " + orjson.dumps(snap, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n\n"
                if snap["state"] in ("done", "failed"):
                    return
                try:
                    await asyncio.wait_for(ev.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield b": active\n\n"
        finally:
            with LOCK:
                self.listeners.discard(ticket)


def expire() -> None:
    with LOCK:
        now = time.monotonic()
        for key, j in list(JOBS.items()):
            if j.done and not j.listeners and now - j.done > 3600:
                del JOBS[key]


def submit(label: str, rev: str, fn: Callable[[Callable[[str], None]], Any]) -> dict[str, Any]:
    work = Work(label, rev)
    with LOCK:
        now = time.monotonic()
        for key, j in list(JOBS.items()):
            if j.done and not j.listeners and (now - j.done > 3600 or len(JOBS) >= 128):
                del JOBS[key]
        if len(JOBS) >= 128:
            raise ValueError("Too many active calculations; wait for a running analysis to finish.")
        JOBS[work.id] = work
    POOL.submit(work.run, fn)
    return {"job": work.id, "state": "queued", "action": label, "rev": rev}


def lookup(job: str | None) -> Work:
    with LOCK:
        work = JOBS.get(job or "")
    if work is None:
        raise ValueError("This analysis is no longer available. Run it again.")
    return work
