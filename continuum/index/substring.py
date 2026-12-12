"""Optional trigram accelerator for literal substring queries on the SQLite projection."""

import sqlite3


def install_trigrams(db: sqlite3.Connection) -> bool:
    """Install inside the schema transaction so existing rows and future writes agree."""
    try:
        db.execute("CREATE VIRTUAL TABLE temp.trigram_probe USING fts5(term, tokenize='trigram')")
    except sqlite3.OperationalError as exc:
        if "no such module" not in str(exc) and "tokenizer" not in str(exc):
            raise
        # Backups may move between SQLite builds. Missing triggers force a rebuild on return.
        db.execute("DROP TRIGGER IF EXISTS events_fts_insert")
        db.execute("DROP TRIGGER IF EXISTS events_fts_delete")
        return False
    db.execute("DROP TABLE temp.trigram_probe")
    ready = db.execute("""
        SELECT count(*) FROM sqlite_master
        WHERE name IN ('events_fts', 'events_fts_insert', 'events_fts_delete')
    """).fetchone()[0] == 3
    if not ready:
        db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS events_fts
                      USING fts5(search_text, content='events_idx', tokenize='trigram')""")
        # Event text is immutable. Revisions insert new rows, recovery removes partial rows.
        db.execute("""CREATE TRIGGER IF NOT EXISTS events_fts_insert AFTER INSERT ON events_idx BEGIN
                          INSERT INTO events_fts(rowid, search_text) VALUES (new.rowid, new.search_text);
                      END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS events_fts_delete AFTER DELETE ON events_idx BEGIN
                          INSERT INTO events_fts(events_fts, rowid, search_text)
                          VALUES ('delete', old.rowid, old.search_text);
                      END""")
        db.execute("INSERT INTO events_fts(events_fts) VALUES ('rebuild')")
    return True


def candidate_rows(db: sqlite3.Connection, term: str) -> list[int] | None:
    # Bound the ID list for common terms. Short and dense matches use the plain SQL scan.
    if len(term) < 3 or "\x00" in term:
        return None
    # A single selective token avoids intersecting long posting lists for common prefixes.
    # The caller checks the full literal with instr, including whitespace and punctuation.
    longest = max(term.split(), key=len, default="")
    for probe in dict.fromkeys((longest, term)):
        if len(probe) < 3:
            continue
        literal = '"' + probe.replace('"', '""') + '"'
        rows = db.execute("SELECT rowid FROM events_fts WHERE events_fts MATCH ? LIMIT 257", (literal,)).fetchall()
        if len(rows) <= 256:
            return [row[0] for row in rows]
    return None
