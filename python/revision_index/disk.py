"""Single-file, read-only revision archives for batches of exact historical queries."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import struct
import sys
from array import array
from collections.abc import Iterable, Iterator
from contextlib import closing
from functools import lru_cache
from heapq import nlargest
from itertools import islice, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import TYPE_CHECKING, Self

from ._native import Scanner, finite_vector
from .retrieval import (
    MAX_TICK,
    Document,
    Hit,
    _coordinates,
    _identity,
    _integer,
    _Record,
    _time,
)

if TYPE_CHECKING:
    from ._stages import _ReadyTimes

_APPLICATION = 0x52495658  # RIVX
_FORMAT = 1
_OFFSET = 1 << 63
_BLOCK_BYTES = 1 << 20
_SORT_AT = 65536
_OPTIONS = """
PRAGMA trusted_schema=OFF;
PRAGMA mmap_size=0;
PRAGMA temp_store=FILE;
PRAGMA cache_size=-8192;
PRAGMA threads=0;
"""
_SCHEMA = """
CREATE TABLE manifest (
    dimension INTEGER NOT NULL, rows INTEGER NOT NULL, unknown INTEGER NOT NULL,
    versions INTEGER NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE records (
    pos INTEGER PRIMARY KEY, key TEXT NOT NULL, rev INTEGER NOT NULL, at INTEGER,
    deleted INTEGER NOT NULL
);
CREATE TABLE payload (pos INTEGER PRIMARY KEY, vec BLOB NOT NULL);
CREATE TABLE windows (
    pos INTEGER PRIMARY KEY, rank INTEGER NOT NULL, first INTEGER NOT NULL,
    last INTEGER NOT NULL, deleted INTEGER NOT NULL, key TEXT NOT NULL
);
"""
_WINDOW_INPUT = """
SELECT pos, key, rev, at, deleted FROM records ORDER BY key COLLATE BINARY, rev DESC
"""
_MAX_RANGES = 128
_SCAN = """
SELECT w.pos, w.rank, w.first, w.last, p.vec
FROM windows AS w JOIN payload AS p ON p.pos = w.pos
WHERE w.deleted = 0 AND w.first <= ?{end} AND w.last >= ?1{test}
ORDER BY w.pos
"""


@lru_cache(maxsize=16)
def _scan_sql(n: int) -> str:
    """Test window overlap before SQLite fetches the vector payload.

    Bind sorted disjoint ranges as (start1, end1, ...). Find the first
    range ending at or after w.first. If its start exceeds w.last, every
    later start will too. Only parameter numbers enter the SQL string.
    """

    def overlaps(lo: int, hi: int) -> str:
        if hi - lo == 1:
            return f"w.last >= ?{2 * lo + 1}"
        mid = (lo + hi) // 2
        return (
            f"CASE WHEN w.first <= ?{2 * mid} THEN {overlaps(lo, mid)} "
            f"ELSE {overlaps(mid, hi)} END"
        )

    test = "" if n == 1 else " AND " + overlaps(0, n)
    return _SCAN.format(end=2 * n, test=test)


def _ranges(ticks: list[int]) -> list[int]:
    # Adjacent integer cutoffs are one interval. If there are too many
    # intervals, bridge the smallest gaps. Extra rows are harmless since
    # the scanner still checks every individual cutoff.
    times = sorted(set(ticks))
    gaps = [(a, b) for a, b in pairwise(times) if b - a > 1]
    if len(gaps) >= _MAX_RANGES:
        gaps = sorted(nlargest(_MAX_RANGES - 1, gaps, key=lambda p: p[1] - p[0]))
    return [times[0], *(t for gap in gaps for t in gap), times[-1]]


class ArchiveError(ValueError):
    """An archive cannot be read or failed validation."""


def _open(path: str | Path, *, uri: bool = False) -> sqlite3.Connection:
    # Keep BEGIN/COMMIT explicit across Python versions and changes to
    # sqlite3's default transaction mode.
    if sys.version_info >= (3, 12):
        return sqlite3.connect(path, uri=uri, autocommit=True)
    return sqlite3.connect(path, uri=uri, isolation_level=None)


def _windows(db: sqlite3.Connection) -> Iterator[tuple[int, int, int, int, int, str]]:
    # In descending revision order the earliest higher release seen so far
    # cuts off this row. The state fits in one record even for a very hot ID.
    key: str | None = None
    rank = -1
    end: int | None = None
    previous: int | None = None
    for pos, doc, rev, at, deleted in db.execute(_WINDOW_INPUT):
        if doc != key:
            key = doc
            rank += 1
            end = None
        elif rev == previous:
            raise ValueError(f"duplicate document revision at row {pos}")
        previous = rev
        if at is None or (end is not None and end <= at):
            continue
        yield pos, rank, at, MAX_TICK if end is None else end - 1, deleted, doc
        end = at


def _packed(doc: Document, dimension: int, i: int) -> bytes | None:
    if not isinstance(doc, Document):
        raise TypeError(f"expected Document at row {i}")
    _identity(doc.id, doc.revision)
    if doc.available_at is not None:
        _time(doc.available_at)
    if doc.vector is None:
        return None
    raw = _coordinates(doc.vector)
    if len(raw) != 4 * dimension:
        raise ValueError(f"expected dimension {dimension} at row {i}")
    if not finite_vector(raw):
        raise ValueError(f"non-finite vector at row {i}")
    if sys.byteorder == "big":
        floats = array("f", raw)
        floats.byteswap()
        return floats.tobytes()
    return raw


def _header(key: str, rev: int, at: int | None, deleted: bool) -> bytes:
    name = key.encode("utf-8")
    return struct.pack("<QQ?q?", len(name), rev, at is not None, at or 0, deleted) + name


def _build(db: sqlite3.Connection, docs: Iterable[Document], dimension: int) -> None:
    # The file is private and unlinked on failure. Commit and close it before
    # exposing its name. SQLite can spill index sorts instead of pinning IDs.
    # SQLite resolves a negative cache size against the current page size.
    db.executescript(
        "PRAGMA encoding='UTF-8'; PRAGMA page_size=32768;"
        + _OPTIONS
        + f"""
        PRAGMA application_id={_APPLICATION};
        PRAGMA user_version={_FORMAT};
        BEGIN;
        """
        + _SCHEMA
    )
    digest = hashlib.sha256(struct.pack("<Q", dimension))
    n = unknown = 0
    for i, doc in enumerate(docs):
        raw = _packed(doc, dimension, i)
        digest.update(_header(doc.id, doc.revision, doc.available_at, raw is None))
        # Subtracting 2**63 bijects unsigned revisions to signed SQLite
        # integers without losing order or converting a large value to REAL.
        db.execute(
            "INSERT INTO records VALUES (?,?,?,?,?)",
            (i, doc.id, doc.revision - _OFFSET, doc.available_at, raw is None),
        )
        if raw is not None:
            digest.update(raw)
            db.execute("INSERT INTO payload VALUES (?,?)", (i, raw))
        n += 1
        unknown += doc.available_at is None
    # A covering index makes the reverse sweep sequential, even if source
    # and document orders are unrelated. _windows checks adjacent identities
    # before excluding any release, including unknowns and tombstones.
    db.execute("CREATE INDEX versions ON records(key, rev DESC, at, deleted)")
    if n < _SORT_AT:
        db.executemany("INSERT INTO windows VALUES (?,?,?,?,?,?)", _windows(db))
    else:
        # Avoid dirtying random pages for archives larger than the page cache.
        # This staging sort contains metadata only, never the vector payloads.
        db.execute("CREATE TEMP TABLE staged AS SELECT * FROM windows LIMIT 0")
        db.executemany("INSERT INTO staged VALUES (?,?,?,?,?,?)", _windows(db))
        db.execute("INSERT INTO windows SELECT * FROM staged ORDER BY pos")
        db.execute("DROP TABLE staged")
    db.execute("CREATE UNIQUE INDEX changes ON windows(key, first DESC)")
    (versions,) = db.execute("SELECT count(*) FROM windows WHERE deleted=0").fetchone()
    db.execute(
        "INSERT INTO manifest VALUES (?,?,?,?,?)",
        (dimension, n, unknown, versions, digest.hexdigest()),
    )
    db.execute("COMMIT")


class DiskIndex:
    """Read-only, on-disk document histories. Open one reader per thread.

    Group queries with search_many or iter_search. Each batch scans the
    archive once. Single random probes favor the in-memory VectorIndex.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).absolute()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        try:
            db = _open(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                db.executescript(_OPTIONS + "PRAGMA query_only=ON;")
                (app,) = db.execute("PRAGMA application_id").fetchone()
                (version,) = db.execute("PRAGMA user_version").fetchone()
                # UTF-8 byte order gives the same ID ranks as Rust strings.
                if db.execute("PRAGMA encoding").fetchone() != ("UTF-8",):
                    raise ArchiveError("expected UTF-8 archive encoding")
                if app != _APPLICATION or version != _FORMAT:
                    raise ArchiveError("unsupported archive format or version")
                meta = db.execute(
                    "SELECT dimension, rows, unknown, versions, digest FROM manifest LIMIT 2"
                ).fetchall()
                if len(meta) != 1:
                    raise ArchiveError("missing or ambiguous archive manifest")
                dim, n, unknown, live, digest = meta[0]
                if (
                    not all(type(x) is int for x in (dim, n, unknown, live))
                    or dim < 1
                    or min(unknown, live) < 0
                    or unknown + live > n
                    or not isinstance(digest, str)
                    or len(digest) != 64
                    or any(x not in "0123456789abcdef" for x in digest)
                ):
                    raise ArchiveError("invalid archive manifest")
                self._stats = dict(dimension=dim, rows=n, unknown=unknown, versions=live)
                self._digest: str = digest
                self._db: sqlite3.Connection | None = db
            except BaseException:
                db.close()
                raise
        except sqlite3.DatabaseError as exc:
            raise ArchiveError(f"cannot open revision archive: {exc}") from exc

    @classmethod
    def build(
        cls, path: str | Path, documents: Iterable[Document], *, dimension: int
    ) -> Self:
        """Stream unsorted documents into a new archive and return an open reader."""
        _integer(dimension, "dimension", 1, MAX_TICK)
        dest = Path(path).absolute()
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
        with TemporaryDirectory(dir=dest.parent, prefix=".revision-build-") as temp:
            staging = Path(temp) / "index"
            with closing(_open(staging)) as db:
                _build(db, documents, dimension)
            # link(2) is an atomic no-replace publish, even for concurrent
            # builders. Use the same directory to stay on the same filesystem.
            staging.chmod(0o600)
            os.link(staging, dest)
        return cls(dest)

    @property
    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            raise ValueError("archive is closed")
        return self._db

    @property
    def stats(self) -> dict[str, int]:
        """Input rows, unknown releases, live windows and embedding dimension."""
        return self._stats.copy()

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the ordered, normalized source rows, including unknowns."""
        return self._digest

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> Self:
        if self._db is None:
            raise ValueError("archive is closed")
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def verify(self) -> None:
        """Check SQLite integrity, recompute the source digest and reconstruct all windows.

        This is a full scan, separate from opening an archive. The digest detects
        accidental changes. Store it independently to identify an expected build.
        """
        db = self._connection
        try:
            if db.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",):
                raise ArchiveError("SQLite integrity check failed")
            self._verify_rows(db)
            stored = db.execute(
                "SELECT pos,rank,first,last,deleted,key FROM windows NOT INDEXED ORDER BY key COLLATE BINARY,first DESC"
            )
            live = 0
            for expected in _windows(db):
                actual = stored.fetchone()
                if expected != actual or not all(type(x) is int for x in actual[:5]):
                    raise ArchiveError(f"incorrect visibility window for row {expected[0]}")
                live += not expected[4]
            if stored.fetchone() is not None or live != self._stats["versions"]:
                raise ArchiveError("incorrect visibility window count")
        except ArchiveError:
            raise
        except (sqlite3.Error, ValueError, TypeError, OverflowError, struct.error) as exc:
            raise ArchiveError(f"invalid revision archive: {exc}") from exc

    def _verify_rows(self, db: sqlite3.Connection) -> None:
        dimension = self._stats["dimension"]
        digest = hashlib.sha256(struct.pack("<Q", dimension))
        n = unknown = vectors = 0
        data = db.execute(
            """SELECT r.pos,r.key,r.rev,r.at,r.deleted,p.pos,p.vec
               FROM records AS r LEFT JOIN payload AS p ON p.pos=r.pos
               ORDER BY r.pos"""
        )
        for pos, key, rev, at, deleted, payload_pos, vec in data:
            _identity(key, rev + _OFFSET)
            if at is not None:
                _time(at)
            if (
                type(pos) is not int
                or pos != n
                or type(deleted) is not int
                or deleted not in (0, 1)
                or bool(deleted) != (vec is None)
            ):
                raise ArchiveError(f"invalid record at row {n}")
            digest.update(_header(key, rev + _OFFSET, at, bool(deleted)))
            if vec is not None:
                # SQLite can coerce a text position in this join but skip
                # that same row when joining payload to windows during search.
                if type(payload_pos) is not int or payload_pos != pos:
                    raise ArchiveError(f"invalid embedding position at row {n}")
                if not isinstance(vec, bytes) or len(vec) != 4 * dimension:
                    raise ArchiveError(f"invalid embedding size at row {n}")
                native = vec
                if sys.byteorder == "big":
                    floats = array("f", vec)
                    floats.byteswap()
                    native = floats.tobytes()
                if not finite_vector(native):
                    raise ArchiveError(f"non-finite embedding at row {n}")
                digest.update(vec)
                vectors += 1
            n += 1
            unknown += at is None
        if n != self._stats["rows"] or unknown != self._stats["unknown"]:
            raise ArchiveError("incorrect manifest counts")
        if db.execute("SELECT count(*) FROM payload").fetchone() != (vectors,):
            raise ArchiveError("unmatched embedding data")
        if digest.hexdigest() != self._digest:
            raise ArchiveError("archive fingerprint mismatch")

    def _published_vectors(self) -> int:
        # Include even revisions superseded at the instant of publication.
        row = self._connection.execute(
            "SELECT count(*) FROM records WHERE at IS NOT NULL AND deleted=0"
        ).fetchone()
        return int(row[0])

    def _record(self, key: str, revision: int) -> _Record | None:
        row = self._connection.execute(
            "SELECT at,deleted,pos FROM records WHERE key COLLATE BINARY=? AND rev=?",
            (key, revision - _OFFSET),
        ).fetchone()
        return None if row is None else _Record(key, revision, row[0], bool(row[1]), row[2])

    def _winner(self, key: str, t: int) -> _Record | None:
        row = self._connection.execute(
            """SELECT r.rev, r.at, r.deleted, r.pos
               FROM windows AS w JOIN records AS r ON r.pos=w.pos
               WHERE w.key COLLATE BINARY=? AND w.first<=? ORDER BY w.first DESC LIMIT 1""",
            (key, t),
        ).fetchone()
        return (
            None
            if row is None
            else _Record(key, row[0] + _OFFSET, row[1], bool(row[2]), row[3])
        )

    def count(self, cutoff: int) -> int:
        """Count live IDs without reading the embeddings."""
        _time(cutoff)
        (count,) = self._connection.execute(
            "SELECT count(*) FROM windows WHERE deleted=0 AND first<=? AND last>=?",
            (cutoff, cutoff),
        ).fetchone()
        return int(count)

    def _hit(self, row: int, score: float) -> Hit:
        r = self._connection.execute(
            "SELECT key,rev,at FROM records WHERE pos=?", (row,)
        ).fetchone()
        if r is None or r[2] is None:
            raise ArchiveError(f"missing live revision for row {row}")
        return Hit(r[0], r[1] + _OFFSET, r[2], row, score)

    def _scan(
        self,
        packed: list[bytes],
        ticks: list[int],
        k: int,
        readiness: _ReadyTimes | None = None,
    ) -> list[tuple[int, list[Hit], list[Hit] | None]]:
        dimension = self._stats["dimension"]
        scanner = Scanner(packed, ticks, dimension, k)
        block_size = max(1, min(4096, _BLOCK_BYTES // (4 * dimension)))
        bounds = _ranges(ticks)
        cursor = self._connection.execute(_scan_sql(len(bounds) // 2), bounds)
        while block := cursor.fetchmany(block_size):
            times = None if readiness is None else readiness.block([w[0] for w in block])
            scanner.push(block, times)
        searchable = scanner.results(searchable=True) if readiness is not None else None
        results = []
        for j, (n, hits) in enumerate(scanner.results()):
            published = [self._hit(i, score) for i, score in hits]
            ready = None
            if searchable is not None:
                known = {h.row: h for h in published}
                ready = [known.get(i) or self._hit(i, score) for i, score in searchable[j][1]]
            results.append((n, published, ready))
        return results

    def iter_search(
        self,
        vectors: Iterable[Iterable[float]],
        cutoffs: Iterable[int],
        *,
        k: int = 5,
        batch_size: int = 128,
    ) -> Iterator[list[Hit]]:
        """Stream query batches. Length or validation errors can follow earlier batches."""
        _integer(k, "k", 0, MAX_TICK)
        _integer(batch_size, "batch_size", 1, MAX_TICK)
        if self._db is None:
            raise ValueError("archive is closed")
        # A data loader can reuse its output buffer. Copy each row before
        # asking the iterator for the next one.
        pairs = ((_coordinates(v), _time(t)) for v, t in zip(vectors, cutoffs, strict=True))
        while batch := list(islice(pairs, batch_size)):
            packed = [x for x, _ in batch]
            ticks = [t for _, t in batch]
            for _, hits, _ in self._scan(packed, ticks, k):
                yield hits

    def search_many(
        self,
        vectors: Iterable[Iterable[float]],
        cutoffs: Iterable[int],
        *,
        k: int = 5,
        batch_size: int = 128,
    ) -> list[list[Hit]]:
        """Collect the results of iter_search in original query order."""
        return list(self.iter_search(vectors, cutoffs, k=k, batch_size=batch_size))

    def search(self, vector: Iterable[float], *, cutoff: int, k: int = 5) -> list[Hit]:
        """One historical top-k query. Prefer search_many for throughput."""
        return self.search_many([vector], [cutoff], k=k)[0]
