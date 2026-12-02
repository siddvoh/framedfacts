from __future__ import annotations

import asyncio
import base64
import copy
import os
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from config import (
    ARCHIVE,
    append_jsonl,
    canonical_json,
    load_environment,
    now_iso,
    sha256_bytes,
)


DB_PATH = ARCHIVE / "call_store.sqlite3"


class CallStore:
    """Status of every model call, so a resumed run never resubmits one."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS calls(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    call_index INTEGER NOT NULL,
                    call_kind TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    generation_id TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL,
                    UNIQUE(run_id, call_index)
                );
                CREATE TABLE IF NOT EXISTS wire_attempts(
                    run_id TEXT NOT NULL,
                    call_index INTEGER NOT NULL,
                    attempt INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    request_sha256 TEXT NOT NULL,
                    response_sha256 TEXT NOT NULL,
                    response_status INTEGER,
                    generation_id TEXT,
                    error TEXT,
                    PRIMARY KEY(run_id, call_index, attempt),
                    FOREIGN KEY(run_id, call_index) REFERENCES calls(run_id, call_index)
                );
                """
            )
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("call store failed integrity_check")

    async def count(self) -> int:
        async with self.lock:
            with self.connect() as connection:
                return int(connection.execute("SELECT count(*) FROM calls").fetchone()[0])

    async def begin(self, *, run_id: str, call_index: int, call_kind: str, model: str) -> None:
        async with self.lock:
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT status FROM calls WHERE run_id=? AND call_index=?",
                    (run_id, call_index),
                ).fetchone()
                if existing is not None:
                    raise RuntimeError(
                        f"call {run_id}/{call_index} already exists with status {existing['status']}"
                    )
                connection.execute(
                    """INSERT INTO calls(run_id,call_index,call_kind,model,status,timestamp)
                       VALUES(?,?,?,?,?,?)""",
                    (run_id, call_index, call_kind, model, "inflight", now_iso()),
                )

    async def attempt(self, row: dict) -> None:
        async with self.lock:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO wire_attempts(
                        run_id,call_index,attempt,started_at,finished_at,request_sha256,
                        response_sha256,response_status,generation_id,error
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (
                        row["run_id"],
                        row["call_index"],
                        row["attempt"],
                        row["started_at"],
                        row["finished_at"],
                        row["request_sha256"],
                        row["response_sha256"],
                        row.get("response_status"),
                        row.get("generation_id"),
                        row.get("error"),
                    ),
                )

    async def response_received(self, run_id: str, call_index: int, generation_id: str) -> None:
        async with self.lock:
            with self.connect() as connection:
                connection.execute(
                    """UPDATE calls SET status='response_received',generation_id=?,timestamp=?
                       WHERE run_id=? AND call_index=? AND status='inflight'""",
                    (generation_id, now_iso(), run_id, call_index),
                )
                if connection.total_changes != 1:
                    raise RuntimeError("illegal response_received transition")

    async def settle(self, run_id: str, call_index: int, values: dict, status: str) -> None:
        if status not in {"complete", "metadata_pending", "failed", "unknown_inflight"}:
            raise ValueError(f"invalid terminal status: {status}")
        async with self.lock:
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                current = connection.execute(
                    "SELECT status FROM calls WHERE run_id=? AND call_index=?",
                    (run_id, call_index),
                ).fetchone()
                if current is None or current["status"] not in {"inflight", "response_received"}:
                    raise RuntimeError(f"illegal call transition to {status}")
                connection.execute(
                    """UPDATE calls SET
                        status=?,generation_id=?,input_tokens=?,output_tokens=?,
                        reasoning_tokens=?,timestamp=?
                       WHERE run_id=? AND call_index=?""",
                    (
                        status,
                        values.get("generation_id") or None,
                        int(values.get("input_tokens") or 0),
                        int(values.get("output_tokens") or 0),
                        int(values.get("reasoning_tokens") or 0),
                        now_iso(),
                        run_id,
                        call_index,
                    ),
                )

    async def get_call(self, run_id: str, call_index: int) -> dict | None:
        async with self.lock:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT * FROM calls WHERE run_id=? AND call_index=?",
                    (run_id, call_index),
                ).fetchone()
        return dict(row) if row is not None else None

    async def complete_metadata(self, run_id: str, call_index: int, values: dict) -> None:
        async with self.lock:
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                current = connection.execute(
                    "SELECT status FROM calls WHERE run_id=? AND call_index=?",
                    (run_id, call_index),
                ).fetchone()
                if current is None or current["status"] not in {"response_received", "metadata_pending"}:
                    raise RuntimeError("metadata completion requires a received response")
                connection.execute(
                    """UPDATE calls SET
                        status='complete',generation_id=?,input_tokens=?,output_tokens=?,
                        reasoning_tokens=?,timestamp=? WHERE run_id=? AND call_index=?""",
                    (
                        values["generation_id"],
                        int(values.get("input_tokens") or 0),
                        int(values.get("output_tokens") or 0),
                        int(values.get("reasoning_tokens") or 0),
                        now_iso(),
                        run_id,
                        call_index,
                    ),
                )


API_ROOT = "https://openrouter.ai/api/v1"
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
GENERATION_METADATA_MAX_ATTEMPTS = 200
GENERATION_METADATA_MAX_WAIT_SECONDS = 900.0
GENERATION_METADATA_PROVISIONAL_WAIT_SECONDS = 20.0
GENERATION_METADATA_GET_TIMEOUT_SECONDS = 10.0
GENERATION_METADATA_RETRY_STATUS = {404, 408, 409, 425, 429}


@dataclass
class ModelCall:
    payload: dict
    generation: dict
    call_index: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    metadata_status: str = "complete"


def body_record(value: bytes) -> dict:
    return {
        "base64": base64.b64encode(value).decode("ascii"),
        "sha256": sha256_bytes(value),
        "size_bytes": len(value),
    }


def safe_headers(headers: httpx.Headers) -> dict[str, str]:
    excluded = ("authorization", "api-key", "cookie", "secret", "token")
    return {
        key: value
        for key, value in headers.items()
        if not any(part in key.lower() for part in excluded)
    }


def usage_fields(payload: dict) -> dict:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    completion = (
        usage.get("completion_tokens_details")
        if isinstance(usage.get("completion_tokens_details"), dict)
        else {}
    )
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(completion.get("reasoning_tokens") or 0),
    }


def guarded_usage_fields(payload: dict) -> tuple[dict, str | None]:
    try:
        return usage_fields(payload), None
    except (TypeError, ValueError, OverflowError) as error:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }, f"invalid response usage metadata: {type(error).__name__}: {error}"


def response_generation_id(payload: Any, headers: httpx.Headers) -> str:
    """Return generation evidence without confusing ordinary request IDs for it."""
    payload = payload if isinstance(payload, dict) else {}
    candidates = [
        payload.get("id"),
        payload.get("generation_id"),
        payload.get("generationId"),
        headers.get("x-generation-id"),
        headers.get("x-openrouter-generation-id"),
    ]
    return next(
        (str(value).strip() for value in candidates if str(value or "").strip()),
        "",
    )


def response_tool_calls(payload: Any) -> list:
    if not isinstance(payload, dict):
        return []
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return []
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return []
    calls = message.get("tool_calls")
    return calls if isinstance(calls, list) else []


def response_structure_error(payload: Any, status_code: int) -> str | None:
    if not isinstance(payload, dict):
        return "response JSON is not an object"
    choices = payload.get("choices")
    if status_code == 200 and not isinstance(choices, list):
        return "HTTP 200 response has no choices list"
    if choices is None:
        return None
    if not isinstance(choices, list):
        return "response choices is not a list"
    if not choices:
        return "response choices is empty" if status_code == 200 else None
    if not isinstance(choices[0], dict):
        return "response choice is not an object"
    if not isinstance(choices[0].get("message"), dict):
        return "response message is not an object"
    return None


def execution_evidence(payload: Any, headers: httpx.Headers) -> list[str]:
    """Conservatively identify evidence that a chat request may have executed."""
    payload = payload if isinstance(payload, dict) else {}
    evidence: list[str] = []
    if response_generation_id(payload, headers):
        evidence.append("generation_id")
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        evidence.append("choices")
    for field_name in ("output", "output_text"):
        value = payload.get(field_name)
        if value is not None and value is not False and value not in ("", [], {}):
            evidence.append(field_name)

    def positive_usage(value: Any, parent_key: str = "") -> bool:
        if isinstance(value, dict):
            return any(positive_usage(item, str(key)) for key, item in value.items())
        if isinstance(value, list):
            return any(positive_usage(item, parent_key) for item in value)
        key = parent_key.lower()
        if not any(fragment in key for fragment in ("usage", "token")):
            return False
        if isinstance(value, bool):
            return False
        try:
            return float(value) > 0
        except (TypeError, ValueError):
            return bool(str(value or "").strip())

    if positive_usage(payload):
        evidence.append("positive_usage")
    return evidence


class OpenRouterClient:
    def __init__(self, store: CallStore, timeout: float = 180.0) -> None:
        load_environment()
        self.store = store
        self.client = httpx.AsyncClient(
            base_url=API_ROOT,
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=24),
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def generation(
        self,
        generation_id: str,
        *,
        max_wait_seconds: float = GENERATION_METADATA_MAX_WAIT_SECONDS,
    ) -> dict:
        last_error = "generation metadata unavailable"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max_wait_seconds
        for attempt in range(1, GENERATION_METADATA_MAX_ATTEMPTS + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                response = await self.client.get(
                    "/generation",
                    params={"id": generation_id},
                    timeout=min(GENERATION_METADATA_GET_TIMEOUT_SECONDS, remaining),
                )
                if response.status_code == 200:
                    payload = response.json()
                    data = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(data, dict):
                        return data
                    last_error = "generation response has no data object"
                else:
                    last_error = f"generation HTTP {response.status_code}: {response.text[:500]}"
                    retryable = (
                        response.status_code in GENERATION_METADATA_RETRY_STATUS
                        or 500 <= response.status_code <= 599
                    )
                    if not retryable:
                        raise RuntimeError(last_error)
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = f"{type(error).__name__}: {error}"
            if attempt == GENERATION_METADATA_MAX_ATTEMPTS:
                break
            delay = min(0.5 * attempt, 5.0)
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(delay, remaining))
        raise RuntimeError(last_error)

    async def call(
        self,
        *,
        body: dict,
        run_id: str,
        call_index: int,
        call_kind: str,
        raw_path: Path,
        max_attempts: int = 4,
        allow_provisional_metadata: bool = False,
    ) -> ModelCall:
        request_body = canonical_json(body).encode("utf-8")
        last_error = "request was not attempted"
        await self.store.begin(
            run_id=run_id,
            call_index=call_index,
            call_kind=call_kind,
            model=body["model"],
        )

        for attempt in range(1, max_attempts + 1):
            started_at = now_iso()
            try:
                response = await self.client.post("/chat/completions", content=request_body)
                response_body = response.content
                try:
                    payload: Any = response.json()
                except (ValueError, UnicodeDecodeError):
                    payload = {}
                record = {
                    "event": "model_call",
                    "run_id": run_id,
                    "call_index": call_index,
                    "call_kind": call_kind,
                    "attempt": attempt,
                    "started_at": started_at,
                    "finished_at": now_iso(),
                    "request_body": copy.deepcopy(body),
                    "request_wire": body_record(request_body),
                    "response_status": response.status_code,
                    "response_headers": safe_headers(response.headers),
                    "response_body": payload,
                    "response_wire": body_record(response_body),
                    "tool_calls": response_tool_calls(payload),
                    "tool_results": [],
                }

                generation_id = response_generation_id(payload, response.headers)
                executed = execution_evidence(payload, response.headers)
                structure_error = response_structure_error(payload, response.status_code)
                payload_object = payload if isinstance(payload, dict) else {}
                reported_usage, usage_error = guarded_usage_fields(payload_object)
                if usage_error is not None:
                    record["usage_error"] = usage_error
                error_value = payload_object.get("error")
                error_obj = error_value if isinstance(error_value, dict) else {}
                http_error = None
                if response.status_code != 200:
                    http_error = str(
                        error_obj.get("message")
                        or response.text[:1000]
                        or response.status_code
                    )
                elif not generation_id:
                    http_error = "missing generation ID"
                await self.store.attempt(
                    {
                        "run_id": run_id,
                        "call_index": call_index,
                        "attempt": attempt,
                        "started_at": record["started_at"],
                        "finished_at": record["finished_at"],
                        "request_sha256": record["request_wire"]["sha256"],
                        "response_sha256": record["response_wire"]["sha256"],
                        "response_status": response.status_code,
                        "generation_id": generation_id or None,
                        "error": structure_error or http_error,
                    }
                )
                if structure_error is not None:
                    last_error = structure_error
                    record["error"] = last_error
                    record["terminal"] = True
                    record["response_malformed"] = True
                    if executed:
                        record["execution_ambiguous"] = True
                        record["execution_evidence"] = executed
                    append_jsonl(raw_path, record)
                    await self.store.settle(
                        run_id,
                        call_index,
                        {**reported_usage, "generation_id": generation_id or None},
                        "unknown_inflight",
                    )
                    raise RuntimeError(
                        f"malformed response was not resubmitted: {last_error}"
                    )
                if response.status_code == 200 and generation_id:
                    await self.store.response_received(run_id, call_index, generation_id)
                    record["event"] = "model_response"
                    record["generation"] = None
                    record["generation_error"] = None
                    record["terminal"] = True
                    append_jsonl(raw_path, record)
                    generation_error = None
                    try:
                        generation = await self.generation(
                            generation_id,
                            max_wait_seconds=(
                                GENERATION_METADATA_PROVISIONAL_WAIT_SECONDS
                                if allow_provisional_metadata
                                else GENERATION_METADATA_MAX_WAIT_SECONDS
                            ),
                        )
                    except RuntimeError as error:
                        generation = {}
                        generation_error = str(error)
                    append_jsonl(
                        raw_path,
                        {
                            "event": "generation_metadata",
                            "run_id": run_id,
                            "call_index": call_index,
                            "generation_id": generation_id,
                            "timestamp": now_iso(),
                            "generation": generation,
                            "error": generation_error,
                        },
                    )
                    settlement_error = generation_error or usage_error
                    await self.store.settle(
                        run_id,
                        call_index,
                        {**reported_usage, "generation_id": generation_id},
                        "complete" if settlement_error is None else "metadata_pending",
                    )
                    if settlement_error is not None:
                        if allow_provisional_metadata and generation_error is not None:
                            return ModelCall(
                                payload=payload,
                                generation={},
                                call_index=call_index,
                                **reported_usage,
                                metadata_status="metadata_pending",
                            )
                        raise RuntimeError(
                            "response metadata is pending; the received response "
                            f"must be completed before resume: {settlement_error}"
                        )
                    return ModelCall(
                        payload=payload,
                        generation=generation,
                        call_index=call_index,
                        **reported_usage,
                    )

                if executed:
                    # A response carrying output or usage may already have run
                    # even when its HTTP envelope is an error or omits the
                    # generation ID. Keep it and never resubmit the request.
                    last_error = str(http_error or "ambiguous executed response")
                    record["error"] = last_error
                    record["terminal"] = True
                    record["execution_ambiguous"] = True
                    record["execution_evidence"] = executed
                    append_jsonl(raw_path, record)
                    await self.store.settle(
                        run_id,
                        call_index,
                        {**reported_usage, "generation_id": generation_id or None},
                        "unknown_inflight",
                    )
                    raise RuntimeError(
                        f"possibly executed response was not resubmitted: {last_error}"
                    )

                last_error = str(http_error or "request failed")
                record["error"] = last_error
                record["terminal"] = response.status_code not in TRANSIENT_STATUS or attempt == max_attempts
                append_jsonl(raw_path, record)
                if record["terminal"]:
                    break
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = f"{type(error).__name__}: {error}"
                error_record = {
                    "event": "model_call",
                    "run_id": run_id,
                    "call_index": call_index,
                    "call_kind": call_kind,
                    "attempt": attempt,
                    "started_at": started_at,
                    "finished_at": now_iso(),
                    "request_body": copy.deepcopy(body),
                    "request_wire": body_record(request_body),
                    "response_status": None,
                    "response_headers": {},
                    "response_body": {},
                    "response_wire": body_record(b""),
                    "error": last_error,
                    "terminal": True,
                    "tool_calls": [],
                    "tool_results": [],
                }
                append_jsonl(raw_path, error_record)
                await self.store.attempt(
                    {
                        "run_id": run_id,
                        "call_index": call_index,
                        "attempt": attempt,
                        "started_at": error_record["started_at"],
                        "finished_at": error_record["finished_at"],
                        "request_sha256": error_record["request_wire"]["sha256"],
                        "response_sha256": error_record["response_wire"]["sha256"],
                        "response_status": None,
                        "generation_id": None,
                        "error": last_error,
                    }
                )
                await self.store.settle(
                    run_id,
                    call_index,
                    {"generation_id": None},
                    "unknown_inflight",
                )
                raise RuntimeError(
                    f"ambiguous transport failure; call was not resubmitted: {last_error}"
                ) from error
            delay = min(2 ** (attempt - 1), 20) + random.uniform(0.0, 0.75)
            await asyncio.sleep(delay)

        await self.store.settle(run_id, call_index, {"generation_id": ""}, "failed")
        raise RuntimeError(last_error)


def provider_body(model: str) -> dict:
    if model == "google/gemini-3.6-flash":
        return {
            "order": ["google-ai-studio"],
            "only": ["google-ai-studio"],
            "allow_fallbacks": False,
            "require_parameters": False,
        }
    return {"allow_fallbacks": True, "require_parameters": True}
