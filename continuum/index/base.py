from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from continuum.domain.models import CoverageWindow, EventRecord, PrivacyLevel
from continuum.vault.store import VaultStore


class SimulatedCrashError(RuntimeError):
    """Raised during fault-injection tests to simulate a mid-import crash."""


class ReadIndex(ABC):
    """Rebuildable bi-temporal read index projected from VaultStore."""

    @abstractmethod
    def get_active_version(self) -> int:
        ...

    @abstractmethod
    def sync_from_vault(
        self,
        vault: VaultStore,
        *,
        fail_after_events: int | None = None,
    ) -> int:
        """Project all uncommitted Vault batches into the index atomically."""
        ...

    @abstractmethod
    def rebuild_from_vault(self, vault: VaultStore) -> int:
        """Wipe the read index completely and rebuild deterministically from Vault truth."""
        ...

    @abstractmethod
    def query_events(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        keywords: list[str] | None = None,
    ) -> list[EventRecord]:
        ...

    @abstractmethod
    def get_coverage(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        archive_version: int | None = None,
    ) -> list[CoverageWindow]:
        ...
