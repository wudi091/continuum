"""Thread-safe Server-Sent Events (SSE) realtime pub-sub hub with per-subscriber domain & privacy enforcement."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from continuum.domain.models import AppClientRecord, EventRecord


def _enqueue_bounded(queue: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


@dataclass
class RealtimeSubscription:
    sub_id: str
    app: AppClientRecord
    domains: set[str] | None
    kind: str | None
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any]]


class RealtimeHub:
    """In-process fan-out broker from sync Vault commits to async SSE streams."""

    def __init__(self, *, max_queue_size: int = 128) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, RealtimeSubscription] = {}
        self._max_queue_size = max_queue_size

    def subscribe(
        self,
        *,
        app: AppClientRecord,
        domains: list[str] | None = None,
        kind: str | None = None,
    ) -> RealtimeSubscription:
        loop = asyncio.get_running_loop()
        sub = RealtimeSubscription(
            sub_id=f"sub_{uuid.uuid4().hex[:12]}",
            app=app,
            domains=set(domains) if domains else None,
            kind=kind.strip() if kind and kind.strip() else None,
            loop=loop,
            queue=asyncio.Queue(maxsize=self._max_queue_size),
        )
        with self._lock:
            self._subs[sub.sub_id] = sub
        return sub

    def unsubscribe(self, sub_id: str) -> None:
        with self._lock:
            self._subs.pop(sub_id, None)

    def active_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def publish_record(
        self,
        *,
        action: str,
        event: EventRecord,
        archive_version: int,
        serialize_for_app: Callable[[EventRecord, AppClientRecord], tuple[dict[str, Any], int]],
    ) -> int:
        """Broadcast a committed record change to all authorized matching SSE subscribers."""
        with self._lock:
            snapshot = list(self._subs.values())

        delivered = 0
        for sub in snapshot:
            if sub.app.allowed_domains is not None and event.domain not in sub.app.allowed_domains:
                continue
            if sub.domains is not None and event.domain not in sub.domains:
                continue
            if sub.kind is not None and event.event_type != sub.kind:
                continue
            if event.privacy_level < sub.app.max_privacy_level:
                continue

            serialized, _ = serialize_for_app(event, sub.app)
            payload = {
                "action": action,
                "archive_version": archive_version,
                "entity_id": event.entity_id or event.event_id,
                "domain": event.domain,
                "kind": event.event_type,
                "revision": event.revision,
                "record": serialized,
            }
            try:
                if not sub.loop.is_closed():
                    sub.loop.call_soon_threadsafe(_enqueue_bounded, sub.queue, payload)
                    delivered += 1
            except RuntimeError:
                pass
        return delivered


def format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
