"""Use each supplied interpreter as both archive writer and reader on Linux or macOS."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_RUNTIME = """
import json, platform, sqlite3
from importlib.metadata import version
print(json.dumps(dict(python=platform.python_version(), machine=platform.machine(),
    system=platform.system(), sqlite=sqlite3.sqlite_version, numpy=version('numpy'),
    revision_index=version('revision-index'))))
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interpreters", type=Path, nargs="+", help="Python executables")
    parser.add_argument("--shape", choices=("smoke", "archive"), default="smoke")
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    args = parser.parse_args()
    runtimes: list[Path] = args.interpreters
    versions = [
        json.loads(subprocess.check_output([python, "-c", _RUNTIME])) for python in runtimes
    ]

    with TemporaryDirectory(dir=args.directory, prefix=".disk-bench-") as temp:
        directory = Path(temp).absolute()
        path = directory / "portable.ri"
        env = dict(
            os.environ,
            SQLITE_TMPDIR=str(directory),
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )

        def worker(python: Path, operation: str) -> dict[str, Any]:
            data = subprocess.check_output(
                [
                    python,
                    "-m",
                    "benchmarks.disk",
                    args.shape,
                    "--path",
                    path,
                    "--worker",
                    operation,
                    "--repeats",
                    "1",
                    "--batches",
                    "64",
                ],
                env=env,
            )
            return dict(json.loads(data))

        oracle = worker(runtimes[0], "oracle")
        print(
            json.dumps(dict(shape=args.shape, runtimes=versions, oracle=oracle)), flush=True
        )
        fingerprint = None
        for i, writer in enumerate(runtimes):
            build = worker(writer, "build")
            if fingerprint is None:
                fingerprint = build["fingerprint"]
            if build["fingerprint"] != fingerprint:
                raise RuntimeError(f"writer {i} produced different source rows")
            for j, reader in enumerate(runtimes):
                check = worker(reader, "verify")
                answer = worker(reader, "search")
                if check["fingerprint"] != fingerprint or any(
                    answer[key] != oracle[key] for key in ("counts", "digest")
                ):
                    raise RuntimeError(
                        f"writer {i} and reader {j} disagree with the reference"
                    )
                result = dict(
                    writer=i,
                    reader=j,
                    fingerprint=fingerprint,
                    counts=answer["counts"],
                    digest=answer["digest"],
                )
                print(json.dumps(result), flush=True)
            path.unlink()
            print(f"checked writer {i + 1}/{len(runtimes)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
