"""Exact node-local spatial-index service for sharing KDTrees across ranks.

The training table arrays are already read-only mmap objects shared by the
kernel.  Pykdtree indexes, however, are native rank-local objects.  This module
builds each configured float64 index once in a dedicated process on every node
and serves batched queries from all local DataLoader workers.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import multiprocessing as mp
import os
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
from pykdtree.kdtree import KDTree


BACKEND_IN_PROCESS = "in_process_kdtree"
BACKEND_NODE_LOCAL = "node_local_service"
SUPPORTED_BACKENDS = (BACKEND_IN_PROCESS, BACKEND_NODE_LOCAL)
SOCKET_ENV = "TEN_SPATIAL_INDEX_SOCKET"
AUTHKEY_ENV = "TEN_SPATIAL_INDEX_AUTHKEY"
READY_ENV = "TEN_SPATIAL_INDEX_READY"


def normalize_spatial_index_config(data_config: dict[str, Any]) -> dict[str, Any]:
    # A global-only dataset samples rows directly from its split indexes.
    if data_config.get("always_global_context", False):
        return {"backend": BACKEND_IN_PROCESS}
    raw = data_config.get("spatial_index")
    if raw is None:
        return {"backend": BACKEND_IN_PROCESS}
    if not isinstance(raw, dict):
        raise TypeError("data.spatial_index must be a mapping")
    backend = raw.get("backend", BACKEND_IN_PROCESS)
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"data.spatial_index.backend must be one of {SUPPORTED_BACKENDS}"
        )
    timeout = float(raw.get("startup_timeout_seconds", 1800.0))
    if not np.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("spatial-index startup timeout must be positive")
    service_processes = int(raw.get("service_processes", 32))
    threads_per_process = int(raw.get("threads_per_process", 8))
    if service_processes <= 0 or threads_per_process <= 0:
        raise ValueError("spatial-index service process/thread counts must be positive")
    return {
        "backend": backend,
        "startup_timeout_seconds": timeout,
        "include_eval_indexes": bool(raw.get("include_eval_indexes", True)),
        "service_processes": service_processes,
        "threads_per_process": threads_per_process,
    }


def context_index_key(split_kind: str, splits: list[str] | tuple[str, ...]) -> str:
    if split_kind not in {"block", "random"}:
        raise ValueError(f"unsupported spatial-index split kind {split_kind!r}")
    normalized = tuple(str(split) for split in splits)
    if not normalized or any(split not in {"train", "val", "test"} for split in normalized):
        raise ValueError(f"invalid spatial-index context splits {normalized}")
    return f"{split_kind}:{','.join(normalized)}"


def parse_context_index_key(value: str) -> tuple[str, tuple[str, ...]]:
    split_kind, separator, raw_splits = str(value).partition(":")
    if not separator:
        raise ValueError(f"invalid spatial-index context specification {value!r}")
    splits = tuple(item.strip() for item in raw_splits.split(",") if item.strip())
    context_index_key(split_kind, splits)
    return split_kind, splits


def configured_context_index_specs(config: dict[str, Any]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return the context candidate sets that training/evaluation can request."""
    data = config["data"]
    specs: set[tuple[str, tuple[str, ...]]] = {
        (
            str(data.get("split_kind", "block")),
            tuple(data.get("train_context_splits", ["train"])),
        )
    }
    settings = normalize_spatial_index_config(data)
    if settings["include_eval_indexes"]:
        evaluation = config.get("eval", {})
        query_split = str(evaluation.get("query_split", "val"))
        specs.add(("block", ("train", query_split)))
        if evaluation.get("include_no_local_context", False):
            specs.add(("block", ("train",)))
        custom = evaluation.get("benchmarks", {})
        if isinstance(custom, dict):
            for raw in custom.values():
                if not isinstance(raw, dict):
                    continue
                custom_query_split = str(raw.get("query_split", query_split))
                specs.add(
                    (
                        "block",
                        tuple(raw.get("context_splits", ["train", custom_query_split])),
                    )
                )
    if config.get('inference', {}).get('context_policy') == 'target_holdout':
        specs.add(('block', ('train', 'val', 'test')))
    for split_kind, splits in specs:
        context_index_key(split_kind, splits)
    return tuple(sorted(specs))


def _runtime_paths(config_path: Path, config: dict[str, Any]) -> tuple[Path, Path, str]:
    identity = "|".join(
        (
            os.environ.get("SLURM_JOB_ID", ""),
            os.environ.get("TORCHELASTIC_RUN_ID", ""),
            os.environ.get("MASTER_PORT", ""),
            str(os.getppid()),
            str(config_path.resolve()),
            str(config.get("log_dir", "")),
        )
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    root = Path("/tmp") / f"ten-spatial-{os.getuid()}" / digest
    socket_path = root / "index.sock"
    ready_path = root / "ready.json"
    authkey = hashlib.sha256(f"ten-spatial-auth|{identity}".encode("utf-8")).hexdigest()
    return socket_path, ready_path, authkey


class NodeLocalSpatialIndexClient:
    """Persistent per-process client; DataLoader forks reconnect lazily."""

    def __init__(self, socket_path: str | Path, authkey_hex: str):
        self.socket_path = str(socket_path)
        self.authkey_hex = str(authkey_hex)
        self._connection: Connection | None = None
        self._connection_pid: int | None = None

    @classmethod
    def from_environment(cls) -> "NodeLocalSpatialIndexClient":
        socket_path = os.environ.get(SOCKET_ENV)
        authkey = os.environ.get(AUTHKEY_ENV)
        if not socket_path or not authkey:
            raise RuntimeError(
                "node-local spatial-index service is configured but its runtime "
                "environment is absent; launch through train.py"
            )
        return cls(socket_path, authkey)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_connection"] = None
        state["_connection_pid"] = None
        return state

    def _connect(self) -> Connection:
        pid = os.getpid()
        if self._connection is not None and self._connection_pid == pid:
            return self._connection
        self.close()
        self._connection = Client(
            self.socket_path,
            family="AF_UNIX",
            authkey=bytes.fromhex(self.authkey_hex),
        )
        self._connection_pid = pid
        return self._connection

    def _call(self, payload: Any) -> Any:
        connection = self._connect()
        try:
            connection.send(payload)
            status, result = connection.recv()
        except (BrokenPipeError, EOFError, OSError):
            self.close()
            raise
        if status != "ok":
            raise RuntimeError(f"node-local spatial-index query failed: {result}")
        return result

    def ping(self) -> dict[str, Any]:
        result = self._call(("ping",))
        if not isinstance(result, dict):
            raise RuntimeError("invalid node-local spatial-index ping response")
        return result

    def query_many(
        self,
        requests: list[tuple[str, str, np.ndarray, int]],
        *,
        include_distances: bool = False,
    ) -> list[tuple[np.ndarray | None, np.ndarray]]:
        normalized = []
        for modality, index_key, points, k in requests:
            array = np.ascontiguousarray(points, dtype=np.float64)
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError("spatial-index query points must have shape (n, 3)")
            normalized.append((str(modality), str(index_key), array, int(k)))
        result = self._call(("query_many", normalized, bool(include_distances)))
        if not isinstance(result, list) or len(result) != len(normalized):
            raise RuntimeError("invalid node-local spatial-index batch response")
        return result

    def close(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except OSError:
                pass
        self._connection = None
        self._connection_pid = None


class SpatialIndexServiceHandle:
    def __init__(
        self,
        socket_path: Path,
        ready_path: Path,
        authkey_hex: str,
        process: subprocess.Popen[bytes] | None,
        log_handle: Any | None,
    ):
        self.socket_path = socket_path
        self.ready_path = ready_path
        self.authkey_hex = authkey_hex
        self.process = process
        self.log_handle = log_handle
        self._closed = False
        atexit.register(self.close)

    def client(self) -> NodeLocalSpatialIndexClient:
        return NodeLocalSpatialIndexClient(self.socket_path, self.authkey_hex)

    def wait_ready(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                log = self.ready_path.with_name("service.log")
                tail = log.read_text(encoding="utf-8", errors="replace")[-8000:] if log.is_file() else ""
                raise RuntimeError(
                    f"node-local spatial-index service exited with status "
                    f"{self.process.returncode}\n{tail}"
                )
            if self.ready_path.is_file() and self.socket_path.exists():
                try:
                    return self.client().ping()
                except (OSError, RuntimeError) as error:
                    last_error = error
            time.sleep(0.25)
        raise TimeoutError(
            f"node-local spatial-index service did not become ready at "
            f"{self.socket_path}: {last_error}"
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        if self.log_handle is not None:
            self.log_handle.close()


def launch_configured_node_local_service(
    config: dict[str, Any],
    config_path: Path,
    *,
    local_rank: int,
    extra_context_specs: tuple[tuple[str, tuple[str, ...]], ...] = (),
    context_specs_override: tuple[tuple[str, tuple[str, ...]], ...] | None = None,
) -> SpatialIndexServiceHandle | None:
    if context_specs_override is not None and extra_context_specs:
        raise ValueError(
            "context_specs_override and extra_context_specs are mutually exclusive"
        )
    if (context_specs_override is not None
            and config.get('inference', {}).get('context_policy') == 'target_holdout'
            and ('block', ('train', 'val', 'test')) not in context_specs_override):
        context_specs_override = (*context_specs_override, ('block', ('train', 'val', 'test')))
    settings = normalize_spatial_index_config(config["data"])
    if settings["backend"] != BACKEND_NODE_LOCAL:
        return None
    socket_path, ready_path, authkey = _runtime_paths(config_path, config)
    os.environ[SOCKET_ENV] = str(socket_path)
    os.environ[AUTHKEY_ENV] = authkey
    os.environ[READY_ENV] = str(ready_path)
    process = None
    log_handle = None
    if local_rank == 0:
        socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        socket_path.unlink(missing_ok=True)
        ready_path.unlink(missing_ok=True)
        log_path = ready_path.with_name("service.log")
        log_handle = log_path.open("wb")
        environment = os.environ.copy()
        # Each request is already batched. Parallelism comes from concurrent
        # client threads, so prevent every native query from spawning a full
        # OpenMP team and oversubscribing the node.
        environment["OMP_NUM_THREADS"] = "1"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "serve",
            "--config",
            str(config_path.resolve()),
            "--socket",
            str(socket_path),
            "--ready",
            str(ready_path),
            "--authkey",
            authkey,
            "--processes",
            str(settings["service_processes"]),
            "--threads-per-process",
            str(settings["threads_per_process"]),
        ]
        for split_kind, splits in extra_context_specs:
            command.extend(["--context-spec", context_index_key(split_kind, splits)])
        if context_specs_override is not None:
            for split_kind, splits in context_specs_override:
                command.extend(
                    ["--only-context-spec", context_index_key(split_kind, splits)]
                )
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parent,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    return SpatialIndexServiceHandle(
        socket_path, ready_path, authkey, process, log_handle
    )


def _query_tree(tree: KDTree, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    distances, local = tree.query(points, k=k)
    distances = np.asarray(distances, dtype=np.float64)
    local = np.asarray(local)
    if distances.ndim == 1:
        distances = distances[:, None]
        local = local[:, None]
    return distances, local


class _IndexServer:
    def __init__(self, indexes: dict[tuple[str, str], tuple[KDTree, np.ndarray]]):
        self.indexes = indexes
        self.started = time.time()

    def dispatch(self, message: Any) -> Any:
        if not isinstance(message, tuple) or not message:
            raise ValueError("invalid spatial-index request")
        if message[0] == "ping":
            return {
                "pid": os.getpid(),
                "indexes": len(self.indexes),
                "uptime_seconds": time.time() - self.started,
            }
        if message[0] != "query_many" or len(message) != 3:
            raise ValueError("unknown spatial-index request")
        requests, include_distances = message[1], bool(message[2])
        results: list[tuple[np.ndarray | None, np.ndarray]] = []
        for modality, index_key, points, requested_k in requests:
            key = (str(modality), str(index_key))
            if key not in self.indexes:
                raise KeyError(f"spatial index is not prepared for {key}")
            tree, candidate_rows = self.indexes[key]
            points = np.asarray(points, dtype=np.float64)
            k = min(int(requested_k), candidate_rows.size)
            if k <= 0:
                shape = (points.shape[0], 0)
                results.append(
                    (
                        np.empty(shape, dtype=np.float64) if include_distances else None,
                        np.empty(shape, dtype=np.int64),
                    )
                )
                continue
            distances, local = _query_tree(tree, points, k)
            rows = np.asarray(candidate_rows[local], dtype=np.int64)
            results.append((distances if include_distances else None, rows))
        return results


def _serve_connection(connection: Connection, server: _IndexServer) -> None:
    try:
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            try:
                connection.send(("ok", server.dispatch(message)))
            except Exception:
                connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def _accept_connections(
    listener: Listener,
    server: _IndexServer,
    threads_per_process: int,
) -> None:
    slots = threading.Semaphore(threads_per_process)

    def serve_and_release(connection: Connection) -> None:
        try:
            _serve_connection(connection, server)
        finally:
            slots.release()

    while True:
        slots.acquire()
        try:
            connection = listener.accept()
        except BaseException:
            slots.release()
            raise
        thread = threading.Thread(
            target=serve_and_release,
            args=(connection,),
            daemon=True,
        )
        thread.start()


def _build_indexes(
    config_path: Path,
    extra_context_specs: tuple[tuple[str, tuple[str, ...]], ...] = (),
    context_specs_override: tuple[tuple[str, tuple[str, ...]], ...] | None = None,
) -> tuple[dict[tuple[str, str], tuple[KDTree, np.ndarray]], dict[str, Any]]:
    # Local imports avoid a circular import when train.py imports the client and
    # lifecycle helpers from this module.
    from modality_catalog import load_configured_row_metadata
    from table_cache import configured_table_cache_path, load_table_cache
    from train import load_config

    config = load_config(config_path)
    resources = load_configured_row_metadata(
        config["model"], config["data"]["modalities"], config_path=config_path
    )
    cache_path = configured_table_cache_path(config, config_path=config_path)
    if cache_path is None:
        raise ValueError("node-local spatial indexes require data.table_cache.path")
    tables = load_table_cache(cache_path, config, resources)
    if context_specs_override is None:
        specs = tuple(
            sorted(set(configured_context_index_specs(config)) | set(extra_context_specs))
        )
    else:
        specs = tuple(sorted(set(context_specs_override)))
    for split_kind, splits in specs:
        context_index_key(split_kind, splits)
    indexes: dict[tuple[str, str], tuple[KDTree, np.ndarray]] = {}
    coordinate_bytes = 0
    candidate_bytes = 0
    started = time.perf_counter()
    for table in tables:
        for split_kind, splits in specs:
            index_key = context_index_key(split_kind, splits)
            candidate_rows = table.rows_for_splits(list(splits), split_kind)
            if candidate_rows.size == 0:
                continue
            print(
                f"[spatial-index] start modality={table.name} key={index_key} "
                f"rows={candidate_rows.size}",
                flush=True,
            )
            tree = KDTree(table.ecef[candidate_rows])
            indexes[(table.name, index_key)] = (tree, candidate_rows)
            coordinate_bytes += int(tree.data_pts.nbytes)
            candidate_bytes += int(candidate_rows.nbytes)
            print(
                f"[spatial-index] done modality={table.name} key={index_key}",
                flush=True,
            )
    summary = {
        "indexes": len(indexes),
        "modalities": len(tables),
        "coordinate_bytes": coordinate_bytes,
        "candidate_bytes": candidate_bytes,
        "build_seconds": time.perf_counter() - started,
        "context_specs": [context_index_key(kind, splits) for kind, splits in specs],
    }
    return indexes, summary


def serve(
    config_path: Path,
    socket_path: Path,
    ready_path: Path,
    authkey_hex: str,
    *,
    processes: int,
    threads_per_process: int,
    extra_context_specs: tuple[tuple[str, tuple[str, ...]], ...] = (),
    context_specs_override: tuple[tuple[str, tuple[str, ...]], ...] | None = None,
) -> None:
    if processes <= 0 or threads_per_process <= 0:
        raise ValueError("service process/thread counts must be positive")
    socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    socket_path.unlink(missing_ok=True)
    ready_path.unlink(missing_ok=True)
    indexes, summary = _build_indexes(
        config_path,
        extra_context_specs,
        context_specs_override,
    )
    server = _IndexServer(indexes)
    listener = Listener(
        str(socket_path),
        family="AF_UNIX",
        authkey=bytes.fromhex(authkey_hex),
        backlog=max(128, processes * threads_per_process),
    )
    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError("node-local spatial-index service requires POSIX fork")
    context = mp.get_context("fork")
    workers = [
        context.Process(
            target=_accept_connections,
            args=(listener, server, threads_per_process),
            daemon=True,
        )
        for _index in range(processes)
    ]
    for worker in workers:
        worker.start()
    summary["service_processes"] = len(workers)
    summary["threads_per_process"] = threads_per_process
    temporary = ready_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({**summary, "pid": os.getpid()}, indent=2) + "\n")
    temporary.replace(ready_path)
    print(f"[spatial-index] ready socket={socket_path} summary={summary}", flush=True)
    stopping = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not stopping:
            failed = [worker for worker in workers if worker.exitcode not in {None, 0}]
            if failed:
                raise RuntimeError(
                    f"spatial-index service worker failed with status {failed[0].exitcode}"
                )
            time.sleep(0.5)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=5.0)
        listener.close()
        socket_path.unlink(missing_ok=True)
        ready_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--config", type=Path, required=True)
    serve_parser.add_argument("--socket", type=Path, required=True)
    serve_parser.add_argument("--ready", type=Path, required=True)
    serve_parser.add_argument("--authkey", required=True)
    serve_parser.add_argument("--processes", type=int, required=True)
    serve_parser.add_argument("--threads-per-process", type=int, required=True)
    serve_parser.add_argument("--context-spec", action="append", default=[])
    serve_parser.add_argument("--only-context-spec", action="append")
    args = parser.parse_args()
    if args.command == "serve":
        serve(
            args.config,
            args.socket,
            args.ready,
            args.authkey,
            processes=args.processes,
            threads_per_process=args.threads_per_process,
            extra_context_specs=tuple(
                parse_context_index_key(value) for value in args.context_spec
            ),
            context_specs_override=(
                None
                if args.only_context_spec is None
                else tuple(
                    parse_context_index_key(value)
                    for value in args.only_context_spec
                )
            ),
        )


if __name__ == "__main__":
    main()
