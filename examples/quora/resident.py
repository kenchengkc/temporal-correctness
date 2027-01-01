"""Keep the immutable search buffers resident in the short-lived Faiss worker."""

from __future__ import annotations

import ctypes
import mmap
import os
from typing import Any


def _lock(address: int, size: int) -> None:
    if not size:
        return
    start = address - address % mmap.PAGESIZE
    if _mlock(ctypes.c_void_p(start), ctypes.c_size_t(size + address - start)):
        error = ctypes.get_errno()
        raise OSError(
            error,
            f"cannot lock Faiss buffers ({os.strerror(error)}). Check the locked-memory limit or omit --lock-index",
        )


def lock_buffers(index: Any) -> None:
    """Lock once after loading. Success and partial failure both end at worker exit."""
    import faiss

    if isinstance(index, faiss.IndexFlatIP):
        if index.ntotal:
            _lock(int(index.get_xb()), index.ntotal * index.code_size)
        return

    if not isinstance(index, faiss.IndexIVFFlat):
        raise ValueError("expected an uncompressed inner-product index")
    lists = faiss.downcast_InvertedLists(index.invlists)
    if not isinstance(lists, faiss.ArrayInvertedLists):
        raise ValueError("expected in-memory IVF lists")
    lock_buffers(faiss.downcast_index(index.quantizer))
    direct = index.direct_map.array
    if direct.size():
        _lock(int(direct.data()), direct.size() * 8)
    for i in range(index.nlist):
        count = lists.list_size(i)
        if count:
            codes = lists.get_codes(i)
            try:
                _lock(int(codes), count * index.code_size)
            finally:
                lists.release_codes(i, codes)
            ids = lists.get_ids(i)
            try:
                _lock(int(ids), count * 8)
            finally:
                lists.release_ids(i, ids)


if os.name != "posix":
    raise OSError("--lock-index requires POSIX mlock")
_mlock = ctypes.CDLL(None, use_errno=True).mlock
