"""Single-process execution with bounded admission, persisted checkpoints and SSE replay."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from uuid import uuid4

from .config import Settings
from .models import FollowUpContext, Phase, ResearchRequest, RunState
from .orchestrator import Orchestrator
from .store import RunStore
from .tools.bm25 import CorpusIndex

logger = logging.getLogger(__name__)
STOPPED = {Phase.AWAITING_APPROVAL, Phase.DONE, Phase.FAILED}


class Busy(Exception):
    pass


class Jobs:
    def __init__(self, settings: Settings, workers: int = 2, capacity: int = 8):
        self.settings = settings
        self.store = RunStore(settings.db_path)
        self.index = CorpusIndex([]) if settings.portable else CorpusIndex.from_dir(settings.corpus_path)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="research")
        self.slots = threading.BoundedSemaphore(capacity)
        self.lock = threading.Lock()
        self.active: set[str] = set()

    def engine(self):
        return Orchestrator(self.settings, store=self.store, index=self.index)

    def running(self, run_id: str) -> bool:
        with self.lock:
            return run_id in self.active

    @contextmanager
    def exclusive(self, run_id: str):
        with self.lock:
            if run_id in self.active:
                raise ValueError("任务正在执行，请勿重复恢复或审批")
            self.active.add(run_id)
        try:
            yield
        finally:
            with self.lock:
                self.active.remove(run_id)

    def submit(
        self, request: ResearchRequest, *, follow_up: FollowUpContext | None = None,
    ) -> tuple[RunState, Future]:
        if not self.slots.acquire(blocking=False):
            raise Busy
        try:
            engine = self.engine()
            run_id = uuid4().hex
            with self.lock:
                self.active.add(run_id)
            try:
                queued = engine.prepare(request, run_id, follow_up=follow_up)
                future = self.pool.submit(self._execute, engine, run_id)
            except Exception:
                with self.lock:
                    self.active.remove(run_id)
                raise
            return queued, future
        except Exception:
            self.slots.release()
            raise

    def _execute(self, engine, run_id):
        try:
            return engine.resume(run_id)
        except Exception:
            logger.exception("Unexpected task error %s", run_id)
            raise
        finally:
            with self.lock:
                self.active.remove(run_id)
            self.slots.release()

    async def progress(self, run_id: str, cursor: int):
        idle = 0
        while True:
            # Sample activity before reading, so a finishing worker's final event is included.
            active = self.running(run_id)
            rows = await asyncio.to_thread(self.store.events, run_id, 100, after=cursor)
            for row in rows:
                cursor = row["id"]
                payload = json.dumps(row, ensure_ascii=False)
                yield f"id: {cursor}\nevent: progress\ndata: {payload}\n\n"
            if len(rows) == 100:
                continue
            if not active:
                state = await asyncio.to_thread(self.store.load, run_id)
                if self.running(run_id):
                    continue
                data = {"phase": state.phase.value, "resumable": state.phase not in STOPPED}
                yield "event: snapshot\ndata: " + json.dumps(data) + "\n\n"
                return
            idle = 0 if rows else idle + 1
            if idle % 40 == 39:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.25)
