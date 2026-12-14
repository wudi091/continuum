"""Bounded single-slot runtime for unified small-model query planning."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from functools import partial
from hashlib import sha256
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

from continuum.retrieval.intent_reader import SearchIntentReader, _object
from continuum.retrieval.query_planner import TableCatalog, UnifiedPlanDraft, plan_unified_query


class PlanningUnavailable(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _CacheMiss(Exception):
    pass


class StructuredPlanner:
    """Run unified query planning with single-slot admission, LRU draft caching, and timeouts."""

    def __init__(self, complete_json: Callable[..., str | dict[str, Any] | None], timeout: float) -> None:
        self._provider = complete_json
        self._timeout = timeout
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="query-planner")
        self._lock = Lock()
        self._inference: Future | None = None
        self._cache: OrderedDict[bytes, str] = OrderedDict()
        self._healthy: bool | None = None
        self._warmup: Future | None = None

    def _warming(self) -> bool:
        return self._warmup is not None and not self._warmup.done()

    def _submit(self, job: Callable[[], Any]) -> Future:
        try:
            return self._executor.submit(job)
        except RuntimeError as exc:
            raise PlanningUnavailable("unavailable") from exc

    @staticmethod
    def _key(messages: list[dict[str, str]], schema: dict[str, Any], max_tokens: int) -> bytes:
        return sha256(
            json.dumps((messages, schema, max_tokens), ensure_ascii=False, separators=(",", ":")).encode()
        ).digest()

    def _cached(self, messages: list[dict[str, str]], schema: dict[str, Any], *,
                max_tokens: int, reject_warming: bool = False) -> str:
        key = self._key(messages, schema, max_tokens)
        with self._lock:
            if reject_warming and self._warming():
                raise PlanningUnavailable("warming")
            if key not in self._cache:
                raise _CacheMiss
            self._cache.move_to_end(key)
            return self._cache[key]

    def _complete(self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int) -> str:
        try:
            return self._cached(messages, schema, max_tokens=max_tokens)
        except _CacheMiss:
            pass
        try:
            raw = self._provider(messages, schema, max_tokens=max_tokens)
            body = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False, allow_nan=False)
        except (OSError, RuntimeError, TypeError, ValueError, MemoryError) as exc:
            with self._lock:
                self._healthy = False
            raise PlanningUnavailable("unavailable") from exc
        if raw is None:
            with self._lock:
                self._healthy = False
            raise PlanningUnavailable("unavailable")
        try:
            reusable = isinstance(json.loads(body), dict)
        except ValueError:
            reusable = False
        with self._lock:
            self._healthy = reusable
            if reusable:
                self._cache[self._key(messages, schema, max_tokens)] = body
                if len(self._cache) > 64:
                    self._cache.popitem(last=False)
        return body

    def prewarm_reader(
        self,
        reader: SearchIntentReader,
        *,
        prefix_messages: Callable[[], list[dict[str, str]]] | None = None,
    ) -> None:
        def warm() -> None:
            res = reader.complete_json(
                [{"role": "user", "content": '只返回 JSON {"ready":true}。'}],
                _object({"ready": {"type": "boolean"}}), max_tokens=24,
            )
            if res is not None and prefix_messages is not None and reader.runtime == "llama-server":
                try:
                    reader.complete_json(prefix_messages(), _object({}), max_tokens=1)
                except Exception:
                    pass
            with self._lock:
                self._healthy = res is not None

        with self._lock:
            self._warmup = self._submit(warm)

    def reload(self, load: Callable[[], bool]) -> None:
        def replace() -> None:
            with self._lock:
                self._cache.clear()
                self._healthy = None
            ready = load()
            with self._lock:
                self._healthy = ready

        with self._lock:
            if self._warming():
                raise PlanningUnavailable("warming")
            self._warmup = self._submit(replace)

    def status(self) -> str:
        with self._lock:
            if self._warming():
                return "warming"
            if self._inference is not None and not self._inference.done():
                return "busy"
            healthy = self._healthy
        if healthy is False:
            return "unavailable"
        return "ready" if healthy else "idle"

    def _run(self, job: Callable[[], Any], timeout: float | None) -> Any:
        if timeout is not None and timeout <= 0:
            raise PlanningUnavailable("timeout")
        with self._lock:
            if self._warming():
                raise PlanningUnavailable("warming")
            if self._inference is not None and not self._inference.done():
                raise PlanningUnavailable("busy")
            future = self._inference = self._submit(job)
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            raise PlanningUnavailable("timeout") from exc

    def plan(
        self, question: str, catalog: TableCatalog, zone: ZoneInfo, *, now: datetime | None = None,
    ) -> tuple[UnifiedPlanDraft, dict[int, tuple[datetime | None, datetime | None, str]]] | None:
        """Compile question into a UnifiedPlanDraft using cached drafts when available."""
        try:
            return plan_unified_query(
                question, catalog, zone, partial(self._cached, reject_warming=True), now=now,
            )
        except _CacheMiss:
            return self._run(
                lambda: plan_unified_query(question, catalog, zone, self._complete, now=now),
                self._timeout,
            )

    def complete_ephemeral(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int,
    ) -> str | dict[str, Any] | None:
        """Run a non-cached inference (used for Stage-3 answer synthesis containing private records)."""
        def _invoke() -> str | dict[str, Any] | None:
            try:
                return self._provider(messages, schema, max_tokens=max_tokens)
            except (OSError, RuntimeError, TypeError, ValueError, MemoryError):
                return None

        try:
            return self._run(_invoke, self._timeout)
        except PlanningUnavailable:
            return None

    def close(self) -> None:
        self._executor.shutdown(wait=True)
