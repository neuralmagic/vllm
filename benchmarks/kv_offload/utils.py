# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for running KV tiering benchmark scenarios."""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from benchmark_tiering import BurstScenario, Scenario


VLLM_GRACEFUL_SHUTDOWN_TIMEOUT_S = 45.0
VLLM_FORCE_SHUTDOWN_TIMEOUT_S = 45.0
VLLM_PORT_RELEASE_TIMEOUT_S = 15.0


class _SignalHandlers:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.previous_handlers: dict[int, object] = {}

    def install(self) -> None:
        assert not self.previous_handlers, "signal handlers are already installed"
        self.previous_handlers = {
            signal.SIGINT: signal.getsignal(signal.SIGINT),
            signal.SIGTERM: signal.getsignal(signal.SIGTERM),
        }
        signal.signal(signal.SIGINT, self.handler)
        signal.signal(signal.SIGTERM, self.handler)

    def restore(self) -> None:
        for signum, previous_handler in self.previous_handlers.items():
            signal.signal(signum, previous_handler)
        self.previous_handlers = {}

    def __enter__(self) -> _SignalHandlers:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()


class KVCacheCalibration:
    """Calibrate the benchmark's per-attention-group block size."""

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int,
        block_size: int,
        per_group_block_bytes: str | None,
    ) -> None:
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self.block_size = block_size
        self.per_group_block_bytes = per_group_block_bytes

    @staticmethod
    @contextlib.contextmanager
    def _redirect_process_output(log_file):
        """Redirect stdout/stderr descriptors for this process and children."""
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        try:
            os.dup2(log_file.fileno(), 1)
            os.dup2(log_file.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)

    @staticmethod
    @contextlib.contextmanager
    def _engine_core_in_process():
        """Keep the V1 engine core in-process for callable worker RPCs."""
        setting = "VLLM_ENABLE_V1_MULTIPROCESSING"
        previous_value = os.environ.get(setting)
        os.environ[setting] = "0"
        try:
            yield
        finally:
            if previous_value is None:
                os.environ.pop(setting, None)
            else:
                os.environ[setting] = previous_value

    @contextlib.contextmanager
    def _engine_with_cleanup(self):
        from vllm import LLM

        def handle_termination(signum: int, _frame: object) -> None:
            raise SystemExit(128 + signum)

        llm = None
        try:
            with _SignalHandlers(handle_termination):
                llm = LLM(
                    model=self.model,
                    tensor_parallel_size=self.tensor_parallel_size,
                    load_format="dummy",
                    max_model_len=8192,
                    disable_log_stats=True,
                    numa_bind=False,
                    enforce_eager=True,
                    block_size=self.block_size,
                )
                yield llm
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()

    @staticmethod
    def _worker_kv_group_info(worker) -> tuple[tuple[str, int], ...]:
        """Return each KV group's kind and rank-local page size."""
        from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
        from vllm.v1.kv_cache_interface import AttentionSpec

        config = worker.model_runner.kv_cache_config
        group_info = []
        for group in config.kv_cache_groups:
            assert all(
                isinstance(spec, AttentionSpec)
                for spec in group.kv_cache_specs.values()
            ), f"Unexpected spec type in group: {group.manager_config}"
            kind = get_kv_cache_kind(
                group.manager_config, group.kv_cache_specs.values()
            )
            group_info.append((kind.value, group.page_size_bytes))
        return tuple(group_info)

    def from_engine(self) -> int:
        """Infer the whole-model per-group block size from a dummy engine."""
        log = Path("block_bytes_calibration.log")
        print(f"Calibration log: {log}")
        with (
            log.open("w") as f,
            self._redirect_process_output(f),
            self._engine_core_in_process(),
            self._engine_with_cleanup() as llm,
        ):
            rank_group_info = llm.collective_rpc(
                self._worker_kv_group_info, timeout=120
            )
            assert len(rank_group_info) == self.tensor_parallel_size
            first_rank_group_info = rank_group_info[0]
            assert all(
                group_info == first_rank_group_info for group_info in rank_group_info
            ), f"TP ranks disagree on KV groups: {rank_group_info}"
            assert len(first_rank_group_info) == 2, "gptoss has FA and SWA"
            assert {kind for kind, _ in first_rank_group_info} == {
                "full_attention",
                "sliding_window",
            }, f"expected only full attention and SWA groups: {first_rank_group_info}"
            rank_local_page_sizes = {
                page_size for _, page_size in first_rank_group_info
            }
            assert len(rank_local_page_sizes) == 1, (
                f"attention groups disagree on block size: {first_rank_group_info}"
            )
        return sum(group_info[0][1] for group_info in rank_group_info)

    def resolve(self) -> float:
        """Return the environment override, or calibrate a new value."""
        if self.per_group_block_bytes is not None:
            return float(self.per_group_block_bytes)
        print("PER_GROUP_BLOCK_BYTES not set; calibrating with a dummy engine...")
        return self.from_engine()


class VLLMServer:
    """Lifecycle of a single `vllm serve` process."""

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int,
        kv_cache_bytes: int,
        config_path: Path | None,
        port: int,
        log_path: Path,
        shm_engine_id: str | None = None,
    ) -> None:
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self.kv_cache_bytes = kv_cache_bytes
        self.config_path = config_path
        self.port = port
        self.log_path = log_path
        self.shm_engine_id = shm_engine_id
        self.proc: subprocess.Popen | None = None
        self.signal_handlers = _SignalHandlers(self._handle_termination)
        self.graceful_shutdown_timeout_s = VLLM_GRACEFUL_SHUTDOWN_TIMEOUT_S
        self.force_shutdown_timeout_s = VLLM_FORCE_SHUTDOWN_TIMEOUT_S
        self.port_release_timeout_s = VLLM_PORT_RELEASE_TIMEOUT_S
        self._stopped = False
        self.pgid: int | None = None

    def _handle_termination(self, signum: int, _frame: object) -> None:
        if self._stopped:
            return
        self.stop()
        raise SystemExit(128 + signum)

    def start(self) -> None:
        env = dict(os.environ, PYTHONHASHSEED="0")
        env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
        # Exposes /reset_prefix_cache, which burst scenarios use to evict the
        # GPU and CPU tiers between the priming pass and each burst.
        env.setdefault("VLLM_SERVER_DEV_MODE", "1")
        cmd = [
            "vllm",
            "serve",
            self.model,
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--kv-cache-memory-bytes",
            str(self.kv_cache_bytes),
        ]
        if self.config_path is not None:
            cmd += ["--kv-transfer-config", self.config_path.read_text()]
        cmd += [
            "--enable-prefix-caching",
            "--no-disable-hybrid-kv-cache-manager",
            "--port",
            str(self.port),
        ]
        self.signal_handlers.install()
        try:
            with self.log_path.open("w") as log:
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            self.pgid = self.proc.pid
        except BaseException:
            self.signal_handlers.restore()
            raise

    def wait_ready(self, timeout: int = 1800) -> None:
        assert self.proc is not None
        print(f"      Waiting for vLLM on port {self.port}...")
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{self.port}/v1/models"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(self._crash_report("crashed during startup"))
            try:
                urlopen(url, timeout=5)
                print("      vLLM is ready!")
                return
            except OSError:
                time.sleep(5)
        raise RuntimeError(
            self._crash_report("timed out waiting to accept connections")
        )

    def stop(self) -> None:
        """Stop the server and wait for its process group to exit."""
        if self._stopped:
            return
        self._stopped = True
        proc = self.proc
        if proc is None:
            return

        try:
            pgid = self.pgid
            deadline = time.monotonic() + self.graceful_shutdown_timeout_s
            if proc.poll() is None:
                print(f"      Sending SIGTERM to vLLM process {proc.pid}...")
                proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0, deadline - time.monotonic()))

            # Wait for the process group to exit
            while self._find_process_group_members(pgid):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(5, remaining))

            if proc.poll() is None or self._find_process_group_members(pgid):
                print(
                    "      The vLLM process group did not exit gracefully. "
                    "Force killing its process group..."
                )
                self._signal_process_group(pgid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=self.force_shutdown_timeout_s)

            if proc.poll() is None:
                raise RuntimeError(
                    f"vLLM process ({proc.pid}) could NOT be killed; GPU VRAM is "
                    "likely still locked. Aborting to prevent cascading failures."
                )

            if survivors := self._find_process_group_members(pgid):
                print(
                    f"      WARNING: vLLM workers {survivors} are still alive "
                    "after shutdown. Continuing."
                )

            if not self._wait_for_port_release():
                raise RuntimeError(
                    f"Port {self.port} did not become available within "
                    f"{self.port_release_timeout_s}s after vLLM shutdown."
                )
            print("      vLLM successfully terminated.")
        finally:
            try:
                self._cleanup_shm()
            finally:
                self.signal_handlers.restore()

    def _signal_process_group(self, pgid: int | None, signum: int) -> None:
        if pgid is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signum)

    @staticmethod
    def _find_process_group_members(pgid: int | None) -> list[int]:
        if pgid is None:
            return []
        members: list[int] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            with contextlib.suppress(OSError):
                if os.getpgid(pid) == pgid and VLLMServer._process_exists(pid):
                    members.append(pid)
        return members

    @staticmethod
    def _process_exists(pid: int) -> bool:
        state = VLLMServer._process_state(pid)
        if state is None or state == "Z":
            return False
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    @staticmethod
    def _process_state(pid: int) -> str | None:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            return None
        for line in status.splitlines():
            if line.startswith("State:"):
                return line.split()[1]
        raise RuntimeError(f"/proc/{pid}/status has no State line")

    def _port_available(self) -> bool:
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.port))
            return True
        except OSError:
            return False

    def _wait_for_port_release(self) -> bool:
        deadline = time.monotonic() + self.port_release_timeout_s
        while time.monotonic() < deadline:
            if self._port_available():
                return True
            time.sleep(0.5)
        return self._port_available()

    def _cleanup_shm(self) -> None:
        if self.shm_engine_id is None:
            return

        uid = os.getuid()
        pattern = f"vllm_offload_{self.shm_engine_id}.mmap*"
        for shm in Path("/dev/shm").glob(pattern):
            if shm.stat().st_uid == uid:
                shm.unlink()

    def assert_running(self) -> None:
        """Raise if the server exited before expected."""
        assert self.proc is not None
        return_code = self.proc.poll()
        if return_code is not None:
            raise RuntimeError(
                self._crash_report(f"Exited before expected: return code {return_code}")
            )

    def _crash_report(self, why: str) -> str:
        assert self.proc is not None
        tail = "\n".join(self.log_path.read_text().splitlines()[-20:])
        return (
            f"vLLM process (PID {self.proc.pid}) {why}.\n"
            f"Last 20 lines of {self.log_path}:\n{tail}"
        )

    def __enter__(self) -> VLLMServer:
        self._cleanup_shm()
        self.start()
        try:
            self.wait_ready()
        except BaseException:
            self.stop()
            raise
        # cleanup safe as we only unlink the mmaps.
        # kernel will free the memory when the process exits.
        self._cleanup_shm()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class GuideLLM:
    """Drives the guidellm load against a running server and parses metrics."""

    def __init__(
        self,
        port: int,
        max_seconds: int,
        phases: dict[str, int],
        turns: int,
        random_seed: int,
    ) -> None:
        self.port = port
        self.max_seconds = max_seconds
        self.phases = phases
        self.turns = turns
        self.random_seed = random_seed

    def run(self, spec: Scenario, log_path: Path) -> dict:
        prefix_count = max(4 * spec.concurrency, 256)
        data = {
            "kind": "synthetic_text",
            "prompt_tokens": spec.isl_tokens,
            "output_tokens": self.phases[spec.phase],
            "turns": self.turns,
            "prefix_buckets": [
                {
                    "bucket_weight": 100,
                    "prefix_count": prefix_count,
                    "prefix_tokens": spec.prefix_tokens,
                }
            ],
        }
        cmd = [
            "guidellm",
            "run",
            "--backend",
            (
                "kind=openai_http,"
                f"target=http://127.0.0.1:{self.port},"
                "request_format=/v1/completions"
            ),
            "--profile",
            f"kind=concurrent,streams={spec.concurrency}",
            "--constraint",
            f"kind=max_duration,seconds={self.max_seconds}",
            "--seed",
            f"kind=static,value={self.random_seed}",
            "--data",
            json.dumps(data),
            "--output",
            f"kind=json,path={log_path.parent / 'guidellm.json'}",
        ]
        with log_path.open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                return_code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)
        return self._parse_report(log_path.with_name("guidellm.json"))

    def _parse_report(self, json_path: Path) -> dict:
        """Extract aggregate metrics from the guidellm JSON report.

        guidellm also records per-request stats under `requests`; those are
        dropped after extraction to keep the report file small.
        """
        report = json.loads(json_path.read_text())
        benchmark = report["benchmarks"][0]
        metrics = benchmark["metrics"]

        def successful(field: str) -> dict:
            return metrics.get(field, {}).get("successful") or {}

        def percentile(field: str, p: str) -> float | None:
            return successful(field).get("percentiles", {}).get(p)

        result = {
            "request_throughput": successful("requests_per_second").get("mean"),
            "request_latency_mean": successful("request_latency").get("mean"),
            "request_latency_p99": percentile("request_latency", "p99"),
            "output_token_throughput": successful("output_tokens_per_second").get(
                "mean"
            ),
            "total_token_throughput": successful("tokens_per_second").get("mean"),
            "ttft_mean": successful("time_to_first_token_ms").get("mean"),
            "ttft_p50": percentile("time_to_first_token_ms", "p50"),
            "ttft_p95": percentile("time_to_first_token_ms", "p95"),
            "ttft_p99": percentile("time_to_first_token_ms", "p99"),
        }
        benchmark.pop("requests", None)
        json_path.write_text(json.dumps(report, indent=2))
        return {k: v for k, v in result.items() if v is not None}


class BurstDriver:
    """Drives a `BurstScenario` against a running server.

    Primes each prompt once so its blocks reach the FS tier, resets the GPU
    and CPU tiers (secondary tiers keep their data across a reset), then
    resubmits the prompts back to back in the listed order and records each
    request's latency. Requests ask for one output token, so a request's
    latency is its time to first token plus one decode step. The FS tier's
    read-bytes delta per burst comes from `/metrics`.
    """

    RESET_PATH = "/reset_prefix_cache?reset_external=true&reset_running_requests=false"
    READ_BYTES = "vllm:kv_offload_tiering_read_bytes"
    WRITE_BYTES = "vllm:kv_offload_tiering_write_bytes"
    # Token ids in this range exist in every tokenizer the benchmark targets
    # and avoid the special tokens at the start of the vocabulary.
    TOKEN_ID_RANGE = (1000, 20000)
    RESET_TIMEOUT_S = 120.0
    SETTLE_POLLS = 3  # consecutive 1 s polls with unchanged write bytes

    def __init__(
        self,
        port: int,
        model: str,
        random_seed: int,
        request_timeout_s: float = 1800.0,
    ) -> None:
        self.base_url = f"http://127.0.0.1:{port}"
        self.model = model
        self.random_seed = random_seed
        self.request_timeout_s = request_timeout_s

    def run(self, spec: BurstScenario, log_path: Path) -> dict:
        prompts = [
            self._prompt(index, n_tokens)
            for index, n_tokens in enumerate(spec.prompt_tokens)
        ]
        with log_path.open("w") as log:
            write_before = self._counter(self.WRITE_BYTES)
            prime_ms = []
            for index, prompt in enumerate(prompts):
                prime_ms.append(self._complete(prompt))
                print(
                    f"prime {index}: {len(prompt)} tokens {prime_ms[-1]:.0f} ms",
                    file=log,
                    flush=True,
                )
            self._wait_counter_settles(self.WRITE_BYTES)

            repeats = []
            fs_write_bytes = 0
            for rep in range(spec.repeats):
                self._reset()
                if rep == 0:
                    # The reset drains the FS tier's thread pool before it
                    # succeeds, so every cascade from priming has landed and
                    # the write counter is final here.
                    fs_write_bytes = self._counter(self.WRITE_BYTES) - write_before
                    print(
                        f"fs write bytes after priming: {fs_write_bytes}",
                        file=log,
                        flush=True,
                    )
                read_before = self._counter(self.READ_BYTES)
                ttft_ms, submit_offset_ms = self._burst(prompts, spec.stagger_ms)
                read_bytes = self._counter(self.READ_BYTES) - read_before
                repeats.append(
                    {
                        "ttft_ms": ttft_ms,
                        "submit_offset_ms": submit_offset_ms,
                        "fs_read_bytes": read_bytes,
                    }
                )
                print(
                    f"burst {rep}: ttft ms {[round(t) for t in ttft_ms]} "
                    f"fs read bytes {read_bytes}",
                    file=log,
                    flush=True,
                )

        pooled = [t for r in repeats for t in r["ttft_ms"]]
        result = {
            "ttft_mean": statistics.fmean(pooled),
            "ttft_p50": statistics.median(pooled),
            "ttft_max": max(pooled),
            "prompt_tokens": list(spec.prompt_tokens),
            "prime_ttft_ms": prime_ms,
            "fs_write_bytes": fs_write_bytes,
            "repeats": repeats,
        }
        log_path.with_name("burst.json").write_text(json.dumps(result, indent=2))
        return result

    def _prompt(self, index: int, n_tokens: int) -> list[int]:
        rng = random.Random(f"{self.random_seed}-{index}")
        return [rng.randrange(*self.TOKEN_ID_RANGE) for _ in range(n_tokens)]

    def _post(self, path: str, body: dict | None, timeout: float) -> bytes:
        data = json.dumps(body).encode() if body is not None else b""
        request = Request(
            self.base_url + path,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        return urlopen(request, timeout=timeout).read()

    def _complete(self, prompt: list[int]) -> float:
        """Send one prompt for a single output token; returns latency in ms."""
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
        }
        start = time.perf_counter()
        try:
            self._post("/v1/completions", body, self.request_timeout_s)
        except HTTPError as e:
            raise RuntimeError(
                f"completion failed: HTTP {e.code} {e.read()[:500]!r}"
            ) from None
        return (time.perf_counter() - start) * 1000

    def _burst(
        self, prompts: list[list[int]], stagger_ms: int
    ) -> tuple[list[float], list[float]]:
        """Submit prompts back to back; returns latencies and submit offsets."""
        n = len(prompts)
        ttft_ms: list[float] = [0.0] * n
        submit_offset_ms: list[float] = [0.0] * n
        errors: list[BaseException] = []
        barrier = threading.Barrier(n + 1)

        def submit(index: int) -> None:
            try:
                barrier.wait()
                time.sleep(index * stagger_ms / 1000)
                submit_offset_ms[index] = (time.perf_counter() - start) * 1000
                ttft_ms[index] = self._complete(prompts[index])
            except BaseException as e:  # reported below on the main thread
                errors.append(e)

        threads = [
            threading.Thread(target=submit, args=(i,), daemon=True) for i in range(n)
        ]
        for t in threads:
            t.start()
        start = time.perf_counter()
        barrier.wait()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError(f"burst request failed: {errors[0]}") from errors[0]
        return ttft_ms, submit_offset_ms

    def _reset(self) -> None:
        """Evict the GPU and CPU tiers; retried while transfers are in flight."""
        deadline = time.monotonic() + self.RESET_TIMEOUT_S
        while True:
            reply = json.loads(self._post(self.RESET_PATH, None, 60.0))
            if reply.get("success"):
                # Promotions are held briefly after a reset until the engine
                # confirms no late DMA can touch freed primary memory.
                time.sleep(1.0)
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"prefix cache reset did not succeed: {reply}")
            time.sleep(1.0)

    def _counter(self, name: str) -> int:
        """Sum of a Prometheus counter over its labels; 0 when absent."""
        text = urlopen(self.base_url + "/metrics", timeout=30).read().decode()
        total = 0.0
        for line in text.splitlines():
            if not (
                line.startswith(name + "{")
                or line.startswith(name + " ")
                or line.startswith(name + "_total{")
                or line.startswith(name + "_total ")
            ):
                continue
            total += float(line.rsplit(" ", 1)[1])
        return int(total)

    def _wait_counter_settles(self, name: str) -> int:
        """Return the counter once it has been unchanged for SETTLE_POLLS polls."""
        last, stable = self._counter(name), 0
        while stable < self.SETTLE_POLLS:
            time.sleep(1.0)
            current = self._counter(name)
            stable = stable + 1 if current == last else 0
            last = current
        return last
