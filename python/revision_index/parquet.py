"""Optional local Parquet readers for document archives and retrieval queries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .replay import Query, _validate
from .retrieval import Document, _identity, _integer, _time

if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.parquet as pq


def _projection(schema: pa.Schema, query: bool) -> list[str]:
    from pyarrow import types

    duplicates = [name for name, n in Counter(schema.names).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate column names: {duplicates}")
    required = (
        ["id", "cutoff", "vector"] if query else ["id", "revision", "available_at", "vector"]
    )
    missing = [name for name in required if name not in schema.names]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if query:
        required.extend(
            name for name in ("text", "snapshot", "relevant") if name in schema.names
        )

    def string(t: pa.DataType) -> bool:
        return bool(types.is_string(t) or types.is_large_string(t) or types.is_string_view(t))

    for name in required:
        t = schema.field(name).type
        if name in ("vector", "relevant"):
            nested = types.is_list(t) or types.is_large_list(t) or types.is_fixed_size_list(t)
            if name == "vector":
                valid = nested and types.is_floating(t.value_type)
                expected = "list of floats"
            else:
                valid = nested and string(t.value_type)
                expected = "list of strings"
            if types.is_fixed_size_list(t) and name == "vector" and t.list_size == 0:
                raise ValueError("vector width must be positive")
        elif name in ("revision", "available_at", "cutoff"):
            valid, expected = types.is_integer(t), "integer"
        else:
            valid, expected = string(t), "string"
        if not valid:
            raise ValueError(f"expected {expected} for {name}, got {t}")
    return required


def _nullable_metadata(meta: pq.FileMetaData, schema: pa.Schema) -> pq.FileMetaData:
    # PyArrow 18 treats null fixed-size lists as lists of length zero. Parquet
    # stores both encodings as LIST. Relax only the reader's Arrow annotation
    # and validate the declared width ourselves. Never rewrite data pages.
    import pyarrow as pa
    import pyarrow.parquet as pq

    field = schema.field("vector")
    relaxed = field.with_type(pa.list_(field.type.value_field))
    sink = pa.BufferOutputStream()
    try:
        pq.write_metadata(schema.set(schema.get_field_index("vector"), relaxed), sink)
        reader = pq.read_metadata(pa.BufferReader(sink.getvalue()))
        reader.append_row_groups(meta)
    except (pa.ArrowException, RuntimeError, ValueError):
        # A writer-specific physical schema may not be reproducible. PyArrow
        # checks compatibility before appending. Use the original in that case.
        return meta
    return reader


def _vector(values: pa.Array) -> Iterable[float]:
    import numpy as np

    if not len(values):
        raise ValueError("empty vector")
    if values.null_count:
        raise ValueError("null coordinate in vector")
    # The NumPy view owns a reference to the underlying Arrow buffer, even
    # after the iterator advances to a new batch or the file is closed.
    data = values.to_numpy(zero_copy_only=True)
    if data.dtype != np.float32:
        with np.errstate(over="ignore", invalid="ignore"):
            data = data.astype(np.float32)
        data.setflags(write=False)
    if not np.isfinite(data).all():
        raise ValueError("non-finite vector after conversion to float32")
    return cast(Iterable[float], data)


def _records(path: str | Path, batch_size: int, *, query: bool) -> Iterator[Document | Query]:
    _integer(batch_size, "batch_size", 1, 2**31 - 1)
    try:
        import numpy  # noqa: F401
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError(
            "Parquet requires PyArrow and NumPy. Install the parquet extra."
        ) from exc

    position = 0
    try:
        with Path(path).open("rb") as source:
            metadata = pq.read_metadata(source)
            schema = metadata.schema.to_arrow_schema()
            names = _projection(schema, query)
            field = schema.field("vector")
            width = None
            if pa.types.is_fixed_size_list(field.type):
                width = field.type.list_size
                if not query and field.nullable:
                    metadata = _nullable_metadata(metadata, schema)

            with pq.ParquetFile(
                source,
                metadata=metadata,
                memory_map=False,
                pre_buffer=False,
                page_checksum_verification=True,
            ) as reader:
                for batch in reader.iter_batches(
                    batch_size=batch_size, columns=names, use_threads=False
                ):
                    vectors = batch.column("vector")
                    fields = {name: batch.column(name) for name in names if name != "vector"}
                    for i in range(batch.num_rows):
                        attrs: dict[str, Any] = {
                            name: col[i].as_py() for name, col in fields.items()
                        }
                        scalar = vectors[i]
                        vector = None
                        if scalar.is_valid:
                            values = scalar.values
                            length = len(values)
                            if width is None:
                                width = length
                            if length != width:
                                raise ValueError(
                                    f"expected vector width {width}, got {length}"
                                )
                            vector = _vector(values)
                        if query:
                            if vector is None:
                                raise ValueError("null query vector")
                            request = Query(vector=vector, **attrs)
                            _validate(request)
                            yield request
                        else:
                            doc = Document(vector=vector, **attrs)
                            _identity(doc.id, doc.revision)
                            if doc.available_at is not None:
                                _time(doc.available_at)
                            yield doc
                        position += 1
    except pa.ArrowException as exc:
        hint = ""
        if "Expected all lists to be of size" in str(exc):
            hint = " For nullable fixed-size lists, try a variable-length list or upgrade PyArrow."
        raise ValueError(
            f"{path}: Parquet decoding failed after {position} rows: {exc}{hint}"
        ) from exc
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: row {position}: {exc}") from exc


def documents(path: str | Path, *, batch_size: int = 1024) -> Iterator[Document]:
    """Yield versioned rows in source order. Null document vectors are deletions."""
    return cast(Iterator[Document], _records(path, batch_size, query=False))


def queries(path: str | Path, *, batch_size: int = 1024) -> Iterator[Query]:
    """Yield queries, including optional text, snapshot and relevant columns."""
    return cast(Iterator[Query], _records(path, batch_size, query=True))
