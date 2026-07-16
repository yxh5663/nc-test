"""Asynchronous JSON client for SGLang's WAN ``/v1/videos`` API."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, urlparse

import aiohttp

from utils.naming import iso_now
from wan_benchmark.metrics import WanMetrics, calculate_metrics


_RUNNING_STATUSES = frozenset({"queued", "pending", "processing", "running", "in_progress"})
_OUTPUT_LIST_KEYS = ("file_paths", "urls", "output_paths", "outputs")
_OUTPUT_SCALAR_KEYS = ("file_path", "url", "output_path", "video_url")


@dataclass(frozen=True)
class WanVideoRequest:
    """One image-to-video request with every benchmark-controlled field explicit."""

    request_id: str
    input_reference: str | Path
    prompt: str
    width: int
    height: int
    num_frames: int
    num_inference_steps: int
    fps: int
    seed: int
    num_outputs_per_prompt: int = 1
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must not be empty")
        if not str(self.input_reference).strip():
            raise ValueError("input_reference must not be empty")
        for name in (
            "width",
            "height",
            "num_frames",
            "num_inference_steps",
            "fps",
            "num_outputs_per_prompt",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive: {getattr(self, name)!r}")

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"

    def as_payload(self) -> dict[str, Any]:
        """Build the JSON body; required benchmark fields cannot be overridden."""

        payload = dict(self.extra_body)
        payload.update(
            {
                "input_reference": str(self.input_reference),
                "prompt": self.prompt,
                "size": self.size,
                "num_frames": self.num_frames,
                "num_inference_steps": self.num_inference_steps,
                "fps": self.fps,
                "seed": self.seed,
                "num_outputs_per_prompt": self.num_outputs_per_prompt,
            }
        )
        return payload


@dataclass(frozen=True)
class WanClientConfig:
    """Traffic and timeout controls for a benchmark combination."""

    base_url: str
    max_concurrency: int
    request_rate: float | str = math.inf
    poll_interval_s: float = 1.0
    request_timeout_s: float = 3600.0
    http_timeout_s: float = 30.0
    schedule_seed: int = 42
    headers: Mapping[str, str] = field(default_factory=dict)
    output_base_dir: str | Path | None = None
    require_local_output_exists: bool = False

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must not be empty")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        if self.poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        if self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive")
        if self.http_timeout_s <= 0:
            raise ValueError("http_timeout_s must be positive")
        _normalize_request_rate(self.request_rate)

    @property
    def normalized_request_rate(self) -> float:
        return _normalize_request_rate(self.request_rate)

    @property
    def videos_url(self) -> str:
        base = self.base_url.rstrip("/")
        return base if base.endswith("/v1/videos") else f"{base}/v1/videos"


@dataclass(frozen=True)
class WanRequestResult:
    """Auditable record for one submitted or rejected video job."""

    request_id: str
    input_reference: str
    prompt: str
    status: str
    success: bool
    latency_s: float
    job_id: str = ""
    output_references: tuple[str, ...] = ()
    error: str = ""
    started_at: str = ""
    finished_at: str = ""
    request_payload: Mapping[str, Any] = field(default_factory=dict)
    submit_response: Mapping[str, Any] = field(default_factory=dict)
    final_response: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "input_reference": self.input_reference,
            "prompt": self.prompt,
            "status": self.status,
            "success": self.success,
            "latency_s": self.latency_s,
            "job_id": self.job_id,
            "output_references": list(self.output_references),
            "output_count": len(self.output_references),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "request_payload": dict(self.request_payload),
            "submit_response": dict(self.submit_response),
            "final_response": dict(self.final_response),
        }


@dataclass(frozen=True)
class WanBenchmarkResult:
    """Ordered request records plus aggregate metrics for one traffic run."""

    results: tuple[WanRequestResult, ...]
    metrics: WanMetrics
    duration_s: float

    @property
    def strict_success(self) -> bool:
        return self.metrics.strict_success

    @property
    def cancelled(self) -> bool:
        return any(result.status == "cancelled" for result in self.results)

    def as_dict(self) -> dict[str, Any]:
        return {
            "duration_s": self.duration_s,
            "strict_success": self.strict_success,
            "cancelled": self.cancelled,
            "metrics": self.metrics.as_dict(),
            "requests": [result.as_dict() for result in self.results],
        }


class WanClientProtocolError(RuntimeError):
    """The WAN endpoint returned an invalid HTTP or JSON response."""


def _normalize_request_rate(value: float | str) -> float:
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"inf", "+inf", "infinity", "+infinity"}:
            return math.inf
        try:
            normalized = float(stripped)
        except ValueError as exc:
            raise ValueError(f"invalid request_rate: {value!r}") from exc
    else:
        normalized = float(value)
    if math.isnan(normalized) or normalized <= 0:
        raise ValueError(f"request_rate must be positive or inf: {value!r}")
    return normalized


def _is_cancelled(cancel_event: Any | None) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


async def _sleep_interruptibly(delay_s: float, cancel_event: Any | None) -> bool:
    """Sleep for ``delay_s`` and return True if cancellation was observed."""

    deadline = time.monotonic() + max(delay_s, 0.0)
    while True:
        if _is_cancelled(cancel_event):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(remaining, 0.1))


async def _wait_until_cancelled(cancel_event: Any) -> None:
    while not _is_cancelled(cancel_event):
        await asyncio.sleep(0.05)


def _format_error(value: Any) -> str:
    if value is None:
        return "unknown server error"
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _collect_output_value(value: Any) -> list[str]:
    references: list[str] = []
    if isinstance(value, str) and value.strip():
        references.append(value.strip())
    elif isinstance(value, Mapping):
        for key in (*_OUTPUT_LIST_KEYS, *_OUTPUT_SCALAR_KEYS):
            if key in value:
                references.extend(_collect_output_value(value[key]))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            references.extend(_collect_output_value(item))
    return references


def extract_output_references(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract only explicitly output-shaped paths/URLs from a terminal response."""

    references: list[str] = []
    for key in (*_OUTPUT_LIST_KEYS, *_OUTPUT_SCALAR_KEYS, "data"):
        if key in payload:
            references.extend(_collect_output_value(payload[key]))
    # Keep server order while preventing duplicate output counts.
    return tuple(dict.fromkeys(references))


def validate_output_references(
    references: Sequence[str],
    *,
    base_dir: str | Path | None = None,
    require_local_exists: bool = False,
) -> tuple[str, ...]:
    """Filter empty, malformed, and optionally missing local output references.

    HTTP(S) URLs are valid without a network probe.  When
    ``require_local_exists`` is true, absolute local paths must name an existing
    file; relative paths are resolved below ``base_dir`` and are rejected when
    no base directory was supplied.  ``file://`` references follow the same
    local-file rule.
    """

    valid: list[str] = []
    root = Path(base_dir).expanduser() if base_dir is not None else None
    for raw_reference in references:
        if not isinstance(raw_reference, str) or not raw_reference.strip():
            continue
        reference = raw_reference.strip()
        parsed = urlparse(reference)
        if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
            valid.append(reference)
            continue

        if parsed.scheme.lower() == "file":
            local_path = Path(unquote(parsed.path))
        elif parsed.scheme and len(parsed.scheme) > 1:
            # Preserve other well-formed remote schemes such as s3://.
            if parsed.netloc or parsed.path:
                valid.append(reference)
            continue
        else:
            local_path = Path(reference).expanduser()

        if not require_local_exists:
            valid.append(reference)
            continue
        if not local_path.is_absolute():
            if root is None:
                continue
            local_path = root / local_path
        if local_path.is_file():
            valid.append(reference)
    return tuple(dict.fromkeys(valid))


class WanAsyncClient:
    """Submit and poll WAN jobs with deterministic load generation."""

    def __init__(
        self,
        config: WanClientConfig,
        *,
        cancel_event: Any | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.config = config
        self.cancel_event = cancel_event
        self._session = session

    async def run(self, requests: Sequence[WanVideoRequest]) -> WanBenchmarkResult:
        request_tuple = tuple(requests)
        request_ids = [request.request_id for request in request_tuple]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request_id values must be unique within one benchmark run")

        started = time.perf_counter()
        if self._session is not None:
            results = await self._run_with_session(request_tuple, self._session)
        else:
            timeout = aiohttp.ClientTimeout(total=self.config.http_timeout_s)
            async with aiohttp.ClientSession(
                timeout=timeout,
                headers=dict(self.config.headers),
            ) as session:
                results = await self._run_with_session(request_tuple, session)
        duration_s = time.perf_counter() - started
        metrics = calculate_metrics(results, duration_s)
        return WanBenchmarkResult(results=results, metrics=metrics, duration_s=duration_s)

    async def _run_with_session(
        self,
        requests: tuple[WanVideoRequest, ...],
        session: aiohttp.ClientSession,
    ) -> tuple[WanRequestResult, ...]:
        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        rate = self.config.normalized_request_rate
        random_source = random.Random(self.config.schedule_seed)
        tasks: list[tuple[int, asyncio.Task[WanRequestResult]]] = []
        results: list[WanRequestResult | None] = [None] * len(requests)

        try:
            for index, request in enumerate(requests):
                if math.isfinite(rate):
                    interval_s = random_source.expovariate(rate)
                    if await _sleep_interruptibly(interval_s, self.cancel_event):
                        for cancelled_index in range(index, len(requests)):
                            results[cancelled_index] = self._terminal_client_result(
                                requests[cancelled_index],
                                status="cancelled",
                                error="benchmark cancelled before request submission",
                            )
                        break
                elif _is_cancelled(self.cancel_event):
                    for cancelled_index in range(index, len(requests)):
                        results[cancelled_index] = self._terminal_client_result(
                            requests[cancelled_index],
                            status="cancelled",
                            error="benchmark cancelled before request submission",
                        )
                    break

                task = asyncio.create_task(
                    self._run_one(request, session, semaphore),
                    name=f"wan-request-{request.request_id}",
                )
                tasks.append((index, task))

            if tasks:
                gathered = await asyncio.gather(*(task for _, task in tasks))
                for (index, _), result in zip(tasks, gathered):
                    results[index] = result
        except asyncio.CancelledError:
            for _, task in tasks:
                task.cancel()
            await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)
            raise

        return tuple(
            result
            if result is not None
            else self._terminal_client_result(
                request,
                status="cancelled",
                error="benchmark stopped before request submission",
            )
            for request, result in zip(requests, results)
        )

    async def _run_one(
        self,
        request: WanVideoRequest,
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
    ) -> WanRequestResult:
        # Queueing behind max_concurrency belongs to total benchmark duration,
        # but must not consume this request's execution timeout or latency.
        async with semaphore:
            if _is_cancelled(self.cancel_event):
                return self._terminal_client_result(
                    request,
                    status="cancelled",
                    error="benchmark cancelled",
                )
            launched_at = time.perf_counter()
            job_task = asyncio.create_task(self._submit_and_poll(request, session))
            cancel_task: asyncio.Task[None] | None = None
            if self.cancel_event is not None:
                cancel_task = asyncio.create_task(_wait_until_cancelled(self.cancel_event))

            wait_set: set[asyncio.Task[Any]] = {job_task}
            if cancel_task is not None:
                wait_set.add(cancel_task)
            try:
                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=self.config.request_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if job_task in done:
                    return await job_task

                job_task.cancel()
                await asyncio.gather(job_task, return_exceptions=True)
                if cancel_task is not None and cancel_task in done:
                    return self._terminal_client_result(
                        request,
                        status="cancelled",
                        error="benchmark cancelled",
                        latency_s=time.perf_counter() - launched_at,
                    )
                return self._terminal_client_result(
                    request,
                    status="timeout",
                    error=(
                        "request exceeded timeout of "
                        f"{self.config.request_timeout_s:g}s"
                    ),
                    latency_s=time.perf_counter() - launched_at,
                )
            except asyncio.CancelledError:
                job_task.cancel()
                await asyncio.gather(job_task, return_exceptions=True)
                raise
            finally:
                if cancel_task is not None:
                    cancel_task.cancel()
                    await asyncio.gather(cancel_task, return_exceptions=True)

    async def _submit_and_poll(
        self,
        request: WanVideoRequest,
        session: aiohttp.ClientSession,
    ) -> WanRequestResult:
        start = time.perf_counter()
        started_at = iso_now()
        request_payload = request.as_payload()
        submit_response: Mapping[str, Any] = {}
        final_response: Mapping[str, Any] = {}
        job_id = ""
        try:
            submit_response = await self._request_json(
                session,
                "POST",
                self.config.videos_url,
                json_payload=request_payload,
            )
            raw_job_id = (
                submit_response.get("id")
                or submit_response.get("job_id")
                or submit_response.get("task_id")
            )
            if raw_job_id is None or not str(raw_job_id).strip():
                raise WanClientProtocolError("submit response did not contain a non-empty job id")
            job_id = str(raw_job_id)
            poll_url = f"{self.config.videos_url}/{job_id}"

            while True:
                if _is_cancelled(self.cancel_event):
                    return self._result(
                        request,
                        start,
                        started_at,
                        request_payload,
                        submit_response,
                        final_response,
                        job_id,
                        status="cancelled",
                        error="benchmark cancelled",
                    )
                final_response = await self._request_json(session, "GET", poll_url)
                raw_status = final_response.get("status")
                if not isinstance(raw_status, str) or not raw_status.strip():
                    raise WanClientProtocolError("poll response did not contain a string status")
                status = raw_status.strip().lower()
                if status == "completed":
                    output_references = validate_output_references(
                        extract_output_references(final_response),
                        base_dir=self.config.output_base_dir,
                        require_local_exists=self.config.require_local_output_exists,
                    )
                    if not output_references:
                        return self._result(
                            request,
                            start,
                            started_at,
                            request_payload,
                            submit_response,
                            final_response,
                            job_id,
                            status="completed",
                            error="job completed without a valid output path or URL",
                        )
                    return self._result(
                        request,
                        start,
                        started_at,
                        request_payload,
                        submit_response,
                        final_response,
                        job_id,
                        status="completed",
                        output_references=output_references,
                        success=True,
                    )
                if status == "failed":
                    return self._result(
                        request,
                        start,
                        started_at,
                        request_payload,
                        submit_response,
                        final_response,
                        job_id,
                        status="failed",
                        error=_format_error(final_response.get("error")),
                    )
                if status not in _RUNNING_STATUSES:
                    raise WanClientProtocolError(f"unknown video job status: {raw_status!r}")
                if await _sleep_interruptibly(
                    self.config.poll_interval_s, self.cancel_event
                ):
                    return self._result(
                        request,
                        start,
                        started_at,
                        request_payload,
                        submit_response,
                        final_response,
                        job_id,
                        status="cancelled",
                        error="benchmark cancelled",
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._result(
                request,
                start,
                started_at,
                request_payload,
                submit_response,
                final_response,
                job_id,
                status="client_error",
                error=str(exc),
            )

    async def _request_json(
        self,
        session: aiohttp.ClientSession,
        method: str,
        url: str,
        *,
        json_payload: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        timeout = aiohttp.ClientTimeout(total=self.config.http_timeout_s)
        async with session.request(
            method,
            url,
            json=dict(json_payload) if json_payload is not None else None,
            timeout=timeout,
        ) as response:
            if not 200 <= response.status < 300:
                body = (await response.text())[:4096]
                raise WanClientProtocolError(f"HTTP {response.status} from {url}: {body}")
            try:
                payload = await response.json(content_type=None)
            except (aiohttp.ContentTypeError, json.JSONDecodeError, ValueError) as exc:
                body = (await response.text())[:4096]
                raise WanClientProtocolError(f"non-JSON response from {url}: {body}") from exc
        if not isinstance(payload, Mapping):
            raise WanClientProtocolError(f"JSON response from {url} must be an object")
        return dict(payload)

    @staticmethod
    def _terminal_client_result(
        request: WanVideoRequest,
        *,
        status: str,
        error: str,
        latency_s: float = 0.0,
    ) -> WanRequestResult:
        now = iso_now()
        return WanRequestResult(
            request_id=request.request_id,
            input_reference=str(request.input_reference),
            prompt=request.prompt,
            status=status,
            success=False,
            latency_s=latency_s,
            error=error,
            started_at=now,
            finished_at=now,
            request_payload=request.as_payload(),
        )

    @staticmethod
    def _result(
        request: WanVideoRequest,
        start: float,
        started_at: str,
        request_payload: Mapping[str, Any],
        submit_response: Mapping[str, Any],
        final_response: Mapping[str, Any],
        job_id: str,
        *,
        status: str,
        error: str = "",
        output_references: tuple[str, ...] = (),
        success: bool = False,
    ) -> WanRequestResult:
        return WanRequestResult(
            request_id=request.request_id,
            input_reference=str(request.input_reference),
            prompt=request.prompt,
            status=status,
            success=success,
            latency_s=time.perf_counter() - start,
            job_id=job_id,
            output_references=output_references,
            error=error,
            started_at=started_at,
            finished_at=iso_now(),
            request_payload=dict(request_payload),
            submit_response=dict(submit_response),
            final_response=dict(final_response),
        )


async def run_benchmark(
    requests: Sequence[WanVideoRequest],
    config: WanClientConfig,
    *,
    cancel_event: Any | None = None,
    session: aiohttp.ClientSession | None = None,
) -> WanBenchmarkResult:
    """Convenience wrapper around :class:`WanAsyncClient`."""

    return await WanAsyncClient(
        config,
        cancel_event=cancel_event,
        session=session,
    ).run(requests)


__all__ = [
    "WanAsyncClient",
    "WanBenchmarkResult",
    "WanClientConfig",
    "WanClientProtocolError",
    "WanRequestResult",
    "WanVideoRequest",
    "extract_output_references",
    "run_benchmark",
    "validate_output_references",
]
