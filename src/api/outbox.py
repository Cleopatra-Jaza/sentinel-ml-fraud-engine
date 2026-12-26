from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger


@dataclass
class OutboxTask:
    fn: Callable[..., Any]
    args: tuple[Any, ...] = field(default_factory=tuple)
    kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = "task"


class AsyncAuditOutbox:
    """Thread-safe bounded outbox for non-blocking audit/DB side effects.

    Hot-path callers enqueue tasks and return immediately. A background worker
    flushes tasks. lush() is exposed for deterministic tests.
    """

    def __init__(self, maxsize: int = 1000, workers: int = 1) -> None:
        self.maxsize = max(1, int(maxsize))
        self._queue: queue.Queue[OutboxTask | None] = queue.Queue(maxsize=self.maxsize)
        self._stop = threading.Event()
        self._workers: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._dropped = 0
        for i in range(max(1, int(workers))):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"audit-outbox-{i}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    def enqueue(
        self, fn: Callable[..., Any], *args: Any, name: str = "task", **kwargs: Any
    ) -> bool:
        task = OutboxTask(fn=fn, args=args, kwargs=kwargs, name=name)
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            with self._lock:
                self._dropped += 1
            logger.warning(f"Audit outbox full (maxsize={self.maxsize}); dropped task '{name}'")
            return False

    def _run_task(self, task: OutboxTask) -> None:
        try:
            task.fn(*task.args, **task.kwargs)
        except Exception as exc:
            logger.warning(f"Audit outbox task '{task.name}' failed: {exc}")

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                task = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if task is None:
                self._queue.task_done()
                break
            try:
                self._run_task(task)
            finally:
                self._queue.task_done()

    def flush(self) -> int:
        """Drain and execute pending tasks synchronously (deterministic testing)."""
        processed = 0
        while True:
            try:
                task = self._queue.get_nowait()
            except queue.Empty:
                break
            if task is None:
                self._queue.task_done()
                continue
            try:
                self._run_task(task)
                processed += 1
            finally:
                self._queue.task_done()
        return processed

    def close(self, drain: bool = True, timeout: float = 2.0) -> None:
        self._stop.set()
        # Drain remaining work in-process for safety.
        if drain:
            self.flush()
        # Wake workers so they can exit.
        for _ in self._workers:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                break
        for worker in self._workers:
            worker.join(timeout=timeout)
