from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext

from continuum.domain.models import AppClientRecord, EventRecord, PrivacyLevel
from continuum.domain.table_schema import (
    InstallationConflict,
    InvalidRecord,
    RecordConflict,
    RegisteredTable,
    TableDefinition,
)
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.vault.store import VaultStore


class RecordWriter:
    """Coordinate App installation and all record writes against one Vault."""

    def __init__(self, vault: VaultStore, index: SQLiteReadIndex) -> None:
        self.vault = vault
        self.index = index

    @staticmethod
    def request_id(scope: str, key: str) -> str:
        identity = json.dumps([scope, key], ensure_ascii=False, separators=(",", ":"))
        return "write:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        # Queue local requests without making every thread poll the cross-process file lock.
        queue = nullcontext() if self.vault.write_lock.lock_counter else self.vault.writer_queue
        with queue, self.vault.write_lock:
            # Recover the entire committed prefix before reading revisions or request IDs.
            if self.vault.write_lock.lock_counter == 1:
                self.index.sync_from_vault(self.vault)
            yield

    def commit(
        self,
        record: EventRecord,
        *,
        request_id: str | None = None,
        privacy_floor: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        previous: EventRecord | None = None,
    ) -> int:
        """Validate, append, and project a record under the Vault writer lock."""
        with self.transaction():
            if previous is not None:
                self._preserve_references(previous, record)
            if not record.is_tombstone:
                if not record.domain.strip() or not record.event_type.strip():
                    raise InvalidRecord("domain and kind must not be blank")
                schemas = self.index.list_table_schemas([record.domain], kind=record.event_type)
                if schemas:
                    table = schemas[0]
                    self._validate(record, table, privacy_floor)
                    record = record.model_copy(update={"schema_version": table.schema_version})
                elif not self.index.permits_untyped_writes(record.domain, record.event_type):
                    raise InvalidRecord(f"Table '{record.domain}/{record.event_type}' is not registered")
            if request_id is not None:
                record = record.model_copy(update={"write_request_id": request_id})
            batch = self.vault.commit_batch([record])
            self.index.sync_from_vault(self.vault)
            return batch.version_id

    def _preserve_references(self, previous: EventRecord, record: EventRecord) -> None:
        removed = record.is_tombstone or (record.domain, record.event_type) != (previous.domain, previous.event_type)
        if not removed and record.privacy_level >= previous.privacy_level:
            return

        for table in self.index.list_table_schemas([previous.domain]):
            fields = [name for name, kind in table.definition.references.items() if kind == previous.event_type]
            if fields and self.index.has_active_table_reference(
                table.domain, table.kind, fields, previous.entity_id or previous.event_id,
                more_visible_than=None if removed else record.privacy_level,
            ):
                raise RecordConflict("Other active records refer to this record")

    def install_app(
        self,
        app: AppClientRecord,
        domain: str,
        tables: dict[str, TableDefinition],
        token_hash: str,
        *,
        provision: Callable[[bool], None] | None = None,
    ) -> tuple[AppClientRecord, bool, list[RegisteredTable]]:
        """Resolve a manifest against existing tables and apply its changes atomically."""
        if app.is_admin or app.revoked_at is not None or app.allowed_domains != [domain]:
            raise InstallationConflict("Installations require a grant scoped to their data domain")
        with self.transaction():
            installed = {table.kind: table for table in self.index.list_table_schemas([domain])}
            changes: list[RegisteredTable] = []
            for kind, definition in tables.items():
                current = installed.get(kind)
                if current is not None:
                    if current.definition.accepts_upgrade_from(definition):
                        continue  # Same definition, or an older compatible frontend.
                    if not definition.accepts_upgrade_from(current.definition):
                        raise InstallationConflict(f"Table '{domain}/{kind}' requires an explicit schema migration")

                table = RegisteredTable(
                    domain=domain,
                    kind=kind,
                    schema_version=1 if current is None else current.schema_version + 1,
                    definition=definition,
                )
                changes.append(table)
                installed[kind] = table

            for table in changes:
                missing = set(table.definition.references.values()) - installed.keys()
                if missing:
                    raise InstallationConflict(f"Table '{domain}/{table.kind}' references unknown tables: {sorted(missing)}")
                if table.schema_version == 1:
                    for record in self.index.iter_current_table_records(domain, table.kind):
                        try:
                            self._validate(record, table)
                        except InvalidRecord as exc:
                            raise InstallationConflict(
                                f"Existing record '{record.entity_id}' does not match '{domain}/{table.kind}': {exc}"
                            ) from exc

            installed_app, created = self.index.commit_app_installation(app, token_hash, changes, provision=provision)
            return installed_app, created, sorted(installed.values(), key=lambda table: table.kind)

    def _validate(
        self,
        record: EventRecord,
        table: RegisteredTable,
        privacy_floor: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> None:
        table.definition.validate_data(record.payload)
        for field, kind in table.definition.references.items():
            entity_id = record.payload.get(field)
            if entity_id is None:
                continue
            target = self.index.get_record_by_entity(
                entity_id, max_privacy_level=max(record.privacy_level, privacy_floor)
            )
            if target is None or target.entity_id != entity_id or (
                target.domain, target.event_type
            ) != (record.domain, kind):
                raise InvalidRecord(f"data.{field}: expected an active record in '{record.domain}/{kind}'")
