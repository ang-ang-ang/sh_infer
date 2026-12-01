"""Queued runtime evidence; servo threads never perform disk I/O."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import threading
import time


class RunLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()
        self.counts = Counter()
        self.stops = []
        self.pending = queue.Queue(maxsize=8192)
        self.error = None
        self.worker = threading.Thread(target=self._write, name="sh-evidence", daemon=True)
        self.worker.start()

    def emit(self, kind, **fields):
        if self.error is not None:
            raise RuntimeError(f"Evidence writer failed: {self.error}") from self.error
        row = {"kind": kind, "monotonic_s": time.monotonic(), **fields}
        with self.lock:
            if kind == "jump_event":
                self.counts[f"{fields['stream']}/{fields['rule']}"] += 1
            if kind == "stop":
                self.stops.append(row)
        try:
            self.pending.put_nowait(row)
        except queue.Full as exc:
            raise RuntimeError("Evidence queue full; stop rather than run without logs") from exc

    def _write(self):
        try:
            with ExitStack() as stack:
                streams = {name:stack.enter_context((self.path/name).open('a',encoding='utf-8',buffering=1))
                           for name in ('jump_events.jsonl','telemetry.jsonl','events.jsonl')}
                while True:
                    row=self.pending.get()
                    if row is None:break
                    name='jump_events.jsonl' if row['kind']=='jump_event' else 'telemetry.jsonl' if row['kind'] in ('feedback','command') else 'events.jsonl'
                    streams[name].write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
        except Exception as exc:
            self.error=exc

    def finish(self, **fields):
        try:
            self.pending.put(None,timeout=1)
        except queue.Full:
            self.error=RuntimeError('Evidence writer stalled with full queue')
        self.worker.join(timeout=3)
        if self.worker.is_alive():self.error=RuntimeError('Evidence writer did not finish')
        with self.lock:
            result = {**fields, "event_counts_by_stream_and_rule": dict(self.counts), "stops": self.stops,
                      "fault_stop_requests": sum(bool(s["fault"]) for s in self.stops),
                      "accepted_stop_commands": sum(bool(s.get("command_accepted")) for s in self.stops),
                      "stopped_mode_confirmations": sum(bool(s.get("stopped_mode_observed")) for s in self.stops),
                      "logging_error":None if self.error is None else repr(self.error)}
            (self.path / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
