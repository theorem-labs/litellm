import json
import logging
from collections.abc import Iterator
from datetime import datetime
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy import proxy_server
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamContext,
    PassThroughStreamingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.router import RouterGeneralSettings

MODEL = "gemini-stream-pricing-probe"
PROMPT_TOKENS = 1000
COMPLETION_TOKENS = 1000
GEMINI_INPUT_RATE = 1e-07
GEMINI_OUTPUT_RATE = 4e-07
VERTEX_INPUT_RATE = 1.5e-07
VERTEX_OUTPUT_RATE = 6e-07
GEMINI_COST = PROMPT_TOKENS * GEMINI_INPUT_RATE + COMPLETION_TOKENS * GEMINI_OUTPUT_RATE
VERTEX_COST = PROMPT_TOKENS * VERTEX_INPUT_RATE + COMPLETION_TOKENS * VERTEX_OUTPUT_RATE


@pytest.fixture(autouse=True)
def divergent_rate_cards(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{MODEL}",
        {
            "input_cost_per_token": GEMINI_INPUT_RATE,
            "output_cost_per_token": GEMINI_OUTPUT_RATE,
            "litellm_provider": "gemini",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{MODEL}",
        {
            "input_cost_per_token": VERTEX_INPUT_RATE,
            "output_cost_per_token": VERTEX_OUTPUT_RATE,
            "litellm_provider": "vertex_ai",
            "mode": "chat",
        },
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _chunks() -> list[str]:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hi"}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": PROMPT_TOKENS,
            "candidatesTokenCount": COMPLETION_TOKENS,
            "totalTokenCount": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
        "modelVersion": MODEL,
    }
    return [f"data: {json.dumps(payload)}"]


def _logging_obj() -> LiteLLMLoggingObj:
    logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {}
    logging_obj.optional_params = {}
    logging_obj.litellm_call_id = "test-call-id"
    return logging_obj


@pytest.mark.parametrize(
    "endpoint_type, expected_provider, expected_cost",
    [
        (EndpointType.GEMINI, "gemini", GEMINI_COST),
        (EndpointType.VERTEX_AI, "vertex_ai", VERTEX_COST),
    ],
)
def test_streaming_generate_content_bills_against_the_requested_provider(
    endpoint_type, expected_provider, expected_cost
):
    logging_obj = _logging_obj()

    _, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/generateContent",
        request_body={},
        endpoint_type=endpoint_type,
        start_time=datetime.now(),
        raw_bytes=[chunk.encode("utf-8") for chunk in _chunks()],
        end_time=datetime.now(),
        model=MODEL,
    )

    assert kwargs["response_cost"] == pytest.approx(expected_cost)
    assert logging_obj.model_call_details["custom_llm_provider"] == expected_provider


def test_vertex_generate_content_payload_prices_gemini_urls_at_gemini_rates():
    logging_obj = _logging_obj()

    result = VertexPassthroughLoggingHandler._handle_logging_vertex_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:streamGenerateContent",
        request_body={},
        endpoint_type=EndpointType.VERTEX_AI,
        start_time=datetime.now(),
        all_chunks=_chunks(),
        model=MODEL,
        end_time=datetime.now(),
    )

    assert result["kwargs"]["response_cost"] == pytest.approx(GEMINI_COST)
    assert logging_obj.model_call_details["custom_llm_provider"] == "gemini"


def _interrupted_anthropic_stream(model: str, output_text: str) -> list[bytes]:
    def sse(event: str, data: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    message_start = {
        "type": "message_start",
        "message": {
            "id": "msg_interrupted",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 29, "output_tokens": 2},
        },
    }
    block_start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": output_text}}
    return [
        sse("message_start", message_start),
        sse("content_block_start", block_start),
        sse("content_block_delta", delta),
    ]


@pytest.mark.asyncio
async def test_interrupted_anthropic_stream_recovers_output_tokens_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.large_text import text
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.dispatch_success_handlers = AsyncMock()

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route="/anthropic/v1/messages",
            request_body={"model": model, "stream": True},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            raw_bytes=_interrupted_anthropic_stream(model, text * 100),
            end_time=datetime.now(),
            model=model,
        )
    )

    logging_obj.dispatch_success_handlers.assert_awaited_once()
    logged_usage = logging_obj.dispatch_success_handlers.await_args.kwargs["result"].usage
    assert logged_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_failed_anthropic_stream_records_partial_usage_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.large_text import text
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.dispatch_failure_handlers = AsyncMock()

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler.schedule_stream_failure_logging(
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            request_body={"model": model, "stream": True},
            raw_bytes=_interrupted_anthropic_stream(model, text * 100),
            exception=RuntimeError("upstream closed the stream"),
        )
    )
    await GLOBAL_LOGGING_WORKER.flush()

    logging_obj.dispatch_failure_handlers.assert_awaited_once()
    partial_usage = logging_obj.record_partial_usage_for_failure.call_args.kwargs["usage"]
    assert partial_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


def test_failed_anthropic_stream_split_across_transport_reads_bills_the_input_message_start_reported():
    """Transport reads split SSE events anywhere, and the failure row still bills the input message_start reported"""
    model = "claude-haiku-4-5"
    stream = b"".join(_interrupted_anthropic_stream(model, "a partial reply relayed before the upstream broke"))
    reads = [stream[start : start + 7] for start in range(0, len(stream), 7)]
    logging_obj = LiteLLMLoggingObj(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="test-split-transport-reads",
        function_id="test-split-transport-reads",
    )

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        request_body={"model": model, "stream": True, "messages": [{"role": "user", "content": "hello"}]},
        raw_bytes=reads,
        relayed_to_client=True,
        stream_context=None,
    )

    assert logging_obj.model_call_details["combined_usage_object"].prompt_tokens == 29


@pytest.mark.asyncio
@pytest.mark.parametrize("reader_closes_early", [False, True])
async def test_a_stream_its_reader_ended_with_a_forwarded_failure_logs_that_failure_with_its_usage(
    monkeypatch: pytest.MonkeyPatch, reader_closes_early: bool
):
    from collections.abc import Coroutine
    from unittest.mock import AsyncMock

    import httpx

    model = "claude-fable-5"
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.completion_start_time = None
    logging_obj._on_deferred_stream_complete = None
    logging_obj.get_router_model_id.return_value = None
    forwarded = RuntimeError("the reader forwarded the provider's error frame")
    logging_obj.take_forwarded_stream_failure.return_value = forwarded
    logging_obj.log_forwarded_stream_failure = AsyncMock()
    success_logging = AsyncMock()
    held: list[Coroutine[object, object, object]] = []

    def hold(async_coroutine: Coroutine[object, object, object]) -> None:
        held.append(async_coroutine)

    monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
    stream = PassThroughStreamingHandler.chunk_processor(
        response=httpx.Response(200, content=b"".join(_interrupted_anthropic_stream(model, "partial reply"))),
        request_body={"model": model, "stream": True},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/messages",
        route_streaming_logging=success_logging,
    )
    if reader_closes_early:
        await anext(stream)
        await stream.aclose()
    else:
        assert [chunk async for chunk in stream]
    for coroutine in held:
        await coroutine

    success_logging.assert_not_called()
    logging_obj.log_forwarded_stream_failure.assert_awaited_once_with(forwarded)
    assert logging_obj.record_partial_usage_for_failure.call_args.kwargs["usage"].prompt_tokens == 29


_UNPRICED_MODEL = "model-without-a-price"
_OPENAI_INPUT_RATE = 2e-07
_OPENAI_OUTPUT_RATE = 8e-07


def _chat_completion_chunks(model: str) -> list[bytes]:
    chunk = {
        "id": "chatcmpl-partial",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
        "usage": {
            "prompt_tokens": PROMPT_TOKENS,
            "completion_tokens": COMPLETION_TOKENS,
            "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
    }
    return [f"data: {json.dumps(chunk)}\n\n".encode()]


def _generate_content_chunks(model: str) -> list[bytes]:
    return [f"{_chunks()[0].replace(MODEL, model)}\n\n".encode()]


@pytest.mark.parametrize(
    ("endpoint_type", "model", "expected_cost"),
    [
        (EndpointType.GEMINI, _UNPRICED_MODEL, None),
        (EndpointType.VERTEX_AI, _UNPRICED_MODEL, None),
        (EndpointType.OPENAI, _UNPRICED_MODEL, None),
        (EndpointType.GEMINI, MODEL, GEMINI_COST),
        (EndpointType.VERTEX_AI, MODEL, VERTEX_COST),
        (EndpointType.OPENAI, MODEL, PROMPT_TOKENS * _OPENAI_INPUT_RATE + COMPLETION_TOKENS * _OPENAI_OUTPUT_RATE),
    ],
    ids=["gemini-unpriced", "vertex-unpriced", "openai-unpriced", "gemini-priced", "vertex-priced", "openai-priced"],
)
def test_a_failed_pass_through_stream_keeps_its_usage_and_an_unknown_price_stays_unknown(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: EndpointType, model: str, expected_cost: float | None
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"openai/{MODEL}",
        {
            "input_cost_per_token": _OPENAI_INPUT_RATE,
            "output_cost_per_token": _OPENAI_OUTPUT_RATE,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    url_route, raw_bytes = {
        EndpointType.GEMINI: (f"/v1beta/models/{model}:streamGenerateContent", _generate_content_chunks(model)),
        EndpointType.VERTEX_AI: (
            f"/v1/projects/p/locations/us-central1/publishers/google/models/{model}:streamGenerateContent",
            _generate_content_chunks(model),
        ),
        EndpointType.OPENAI: ("/v1/chat/completions", _chat_completion_chunks(model)),
    }[endpoint_type]
    logging_obj = LiteLLMLoggingObj(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="failed-pass-through-stream",
        function_id="failed-pass-through-stream",
    )
    logging_obj.optional_params = {}

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=endpoint_type,
        request_body={"model": model},
        raw_bytes=raw_bytes,
        stream_context=PassThroughStreamContext(
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=url_route,
            start_time=datetime.now(),
        ),
        relayed_to_client=True,
    )

    usage = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (PROMPT_TOKENS, COMPLETION_TOKENS)
    assert logging_obj.model_call_details["response_cost"] == (
        None if expected_cost is None else pytest.approx(expected_cost)
    )


_ERROR_FRAME = b'data: {"error": {"code": 500, "message": "backend error", "status": "INTERNAL"}}\n\n'


class _StreamThatFailsAfter:
    def __init__(self, frames: list[bytes], failure: Exception) -> None:
        self.status_code = 200
        self._frames = frames
        self._failure = failure

    async def aiter_bytes(self):
        for frame in self._frames:
            yield frame
        raise self._failure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint_type", "url_route"),
    [
        (EndpointType.GEMINI, f"/v1beta/models/{MODEL}:streamGenerateContent"),
        (
            EndpointType.VERTEX_AI,
            f"/v1/projects/p/locations/us-central1/publishers/google/models/{MODEL}:streamGenerateContent",
        ),
    ],
    ids=["gemini", "vertex"],
)
async def test_a_stream_whose_buffered_frames_cannot_be_recovered_still_logs_one_failure_and_raises_its_own_error(
    endpoint_type: EndpointType, url_route: str
) -> None:
    from unittest.mock import AsyncMock

    transport_failure: Final = httpx.ReadError("connection reset by peer")
    logging_obj: Final = LiteLLMLoggingObj(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="unrecoverable-pass-through-stream",
        function_id="unrecoverable-pass-through-stream",
    )
    logging_obj.optional_params = {}
    logging_obj.dispatch_failure_handlers = AsyncMock()
    relayed: Final = []

    with pytest.raises(httpx.ReadError) as raised:
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=_StreamThatFailsAfter([_ERROR_FRAME], transport_failure),
            request_body={"model": MODEL},
            litellm_logging_obj=logging_obj,
            endpoint_type=endpoint_type,
            start_time=datetime.now(),
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=url_route,
        ):
            relayed.append(chunk)
    await GLOBAL_LOGGING_WORKER.flush()

    assert raised.value is transport_failure
    assert relayed == [_ERROR_FRAME]
    logging_obj.dispatch_failure_handlers.assert_awaited_once()


def test_a_failed_stream_whose_handler_returns_no_numeric_price_records_its_usage_at_an_unknown_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "completion_cost", lambda *args, **kwargs: None)
    logging_obj: Final = LiteLLMLoggingObj(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="unpriced-handler-result",
        function_id="unpriced-handler-result",
    )
    logging_obj.optional_params = {}

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.GEMINI,
        request_body={"model": MODEL},
        raw_bytes=_generate_content_chunks(MODEL),
        stream_context=PassThroughStreamContext(
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=f"/v1beta/models/{MODEL}:streamGenerateContent",
            start_time=datetime.now(),
        ),
        relayed_to_client=True,
    )

    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (PROMPT_TOKENS, COMPLETION_TOKENS)
    assert logging_obj.model_call_details["response_cost"] is None


PROVIDER_ERROR_MESSAGE: Final = "the provider ended the stream"
MESSAGE_START_INPUT_TOKENS: Final = 200


def _anthropic_sse(*events: dict[str, object]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def _message_start() -> dict[str, object]:
    usage: Final = {"input_tokens": MESSAGE_START_INPUT_TOKENS, "output_tokens": 1}
    message: Final = {
        "id": "msg_error_frame",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    return {"type": "message_start", "message": message}


def _anthropic_events(ending: str) -> tuple[dict[str, object], ...]:
    text_start: Final = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    text_delta: Final = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}}
    error: Final = {"type": "error", "error": {"type": "overloaded_error", "message": PROVIDER_ERROR_MESSAGE}}
    end_turn: Final = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}
    return {
        "an error frame after content": (_message_start(), text_start, text_delta, error),
        "an error frame before content": (_message_start(), error),
        "a clean end": (_message_start(), text_start, text_delta, end_turn, {"type": "message_stop"}),
    }[ending]


class _LoggedEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: list[tuple[object, ...]] = []  # mutable-ok: callbacks append as the proxy logs
        self.successes: list[tuple[object, ...]] = []  # mutable-ok: callbacks append as the proxy logs

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        payload: Final = kwargs["standard_logging_object"]
        self.successes.append((payload["total_tokens"], payload["response_cost"]))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        payload: Final = kwargs["standard_logging_object"]
        error: Final = payload["error_information"]
        self.failures.append(
            (error["error_class"], error["error_message"], payload["total_tokens"], payload["response_cost"])
        )


async def _what_the_proxy_logged(monkeypatch: pytest.MonkeyPatch, path: str, ending: str) -> SimpleNamespace:
    rows: Final[list[tuple[object, ...]]] = []  # mutable-ok: the spend writer appends each row it is handed

    async def write_row(**values) -> None:
        row: Final = get_logging_payload(
            values["kwargs"], values["completion_response"], values["start_time"], values["end_time"]
        )
        metadata: Final = row["metadata"]
        error: Final = (json.loads(metadata) if isinstance(metadata, str) else metadata)["error_information"]
        rows.append((error["error_class"], error["error_message"], row["total_tokens"], values["response_cost"]))

    events: Final = _LoggedEvents()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-provider-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name in ("success_callback", "failure_callback", "input_callback", "service_callback"):
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(litellm, "_async_success_callback", [events])
    monkeypatch.setattr(litellm, "_async_failure_callback", [events])
    spend_writer: Final = SimpleNamespace(update_database=write_row)
    monkeypatch.setattr(litellm, "callbacks", [events, ProxyDBLogger(spend_writer=lambda: spend_writer)])
    other_group: Final = {"model": "openai/gpt-4.1", "api_key": "fixture", "api_base": "https://other.test/v1"}
    router: Final = litellm.Router(
        model_list=[{"model_name": "another-group", "litellm_params": other_group}],
        router_general_settings=RouterGeneralSettings(pass_through_all_models=True),
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", "sk-fixture-master")
    body: Final = {
        "model": "anthropic/claude-sonnet-4-5" if path == "/v1/messages" else "claude-sonnet-4-5",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    provider_hosts: Final[list[str]] = []  # mutable-ok: the provider route records each request it answers
    provider_stream: Final = _anthropic_sse(*_anthropic_events(ending))

    def answer(request: httpx.Request) -> httpx.Response:
        provider_hosts.append(request.url.host)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=provider_stream)

    with respx.mock(assert_all_called=False) as provider:
        provider.route(method="POST", url__startswith="https://").mock(side_effect=answer)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy.test"
        ) as client:
            reply: Final = await client.post(path, json=body, headers={"Authorization": "Bearer sk-fixture-master"})
        await GLOBAL_LOGGING_WORKER.flush()
    return SimpleNamespace(
        reply=reply.text, provider_hosts=provider_hosts, failures=events.failures, successes=events.successes, rows=rows
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/messages", "/anthropic/v1/messages"])
@pytest.mark.parametrize("ending", ["an error frame after content", "an error frame before content"])
async def test_a_messages_stream_no_router_serves_that_ends_in_an_error_frame_logs_one_failure_billing_its_row(
    monkeypatch: pytest.MonkeyPatch, path: str, ending: str
):
    logged: Final = await _what_the_proxy_logged(monkeypatch, path, ending)

    assert logged.provider_hosts == ["api.anthropic.com"], logged
    assert PROVIDER_ERROR_MESSAGE in logged.reply, logged
    assert len(logged.failures) == 1, logged
    failure: Final = logged.failures[0]
    assert (logged.rows, logged.successes) == ([failure], []), logged
    assert PROVIDER_ERROR_MESSAGE in failure[1], logged
    assert failure[2] == MESSAGE_START_INPUT_TOKENS + 1, logged


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/messages", "/anthropic/v1/messages"])
async def test_a_messages_stream_no_router_serves_that_ends_cleanly_logs_only_its_success(
    monkeypatch: pytest.MonkeyPatch, path: str
):
    logged: Final = await _what_the_proxy_logged(monkeypatch, path, "a clean end")

    assert logged.provider_hosts == ["api.anthropic.com"], logged
    assert (logged.failures, len(logged.successes)) == ([], 1), logged


def _stream_logging_obj(router_claims_failures: bool) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="error-frame-stream",
        function_id="error-frame-stream",
    )
    if router_claims_failures:
        logging_obj.defer_failure_logging_to_request_end()
    return logging_obj


async def _stream_end_reports(
    logging_obj: LiteLLMLoggingObj,
    ending: str,
    reader_closes_after_first_read: bool,
    endpoint_type: EndpointType = EndpointType.ANTHROPIC,
) -> tuple[list[Exception], AsyncMock]:
    reported: Final[list[Exception]] = []  # mutable-ok: the detached-failure hook appends what it is handed

    async def report(exc: Exception) -> None:
        reported.append(exc)

    logging_obj.on_detached_stream_failure = report
    success_logging: Final = AsyncMock()
    stream: Final = PassThroughStreamingHandler.chunk_processor(
        response=httpx.Response(200, content=_anthropic_sse(*_anthropic_events(ending))),
        request_body={"model": "claude-sonnet-4-5", "stream": True},
        litellm_logging_obj=logging_obj,
        endpoint_type=endpoint_type,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/messages",
        route_streaming_logging=success_logging,
    )
    if reader_closes_after_first_read:
        assert PROVIDER_ERROR_MESSAGE.encode() in await anext(stream)
        await stream.aclose()
    else:
        assert [chunk async for chunk in stream]
    await GLOBAL_LOGGING_WORKER.flush()
    return reported, success_logging


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reader_closes_after_first_read, deferred_dispatch_armed",
    [(False, False), (True, False), (False, True)],
    ids=["read to its end", "reader closes after the frame", "deferred dispatch armed"],
)
async def test_an_error_frame_no_router_claims_is_reported_as_the_streams_failure(
    reader_closes_after_first_read: bool, deferred_dispatch_armed: bool
):
    logging_obj: Final = _stream_logging_obj(router_claims_failures=False)
    if deferred_dispatch_armed:
        logging_obj._on_deferred_stream_complete = AsyncMock()

    reported, success_logging = await _stream_end_reports(
        logging_obj, "an error frame after content", reader_closes_after_first_read
    )

    assert len(reported) == 1, reported
    assert PROVIDER_ERROR_MESSAGE in str(reported[0])
    success_logging.assert_not_called()
    assert getattr(logging_obj, "_deferred_stream_complete_args", None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_claims_failures, ending, endpoint_type",
    [
        (True, "an error frame after content", EndpointType.ANTHROPIC),
        (False, "a clean end", EndpointType.ANTHROPIC),
        (False, "an error frame after content", EndpointType.OPENAI),
    ],
    ids=["a router claims its failures", "no error frame", "not an anthropic stream"],
)
async def test_a_stream_end_reports_no_failure_a_router_claims_or_that_is_not_an_anthropic_error_frame(
    router_claims_failures: bool, ending: str, endpoint_type: EndpointType
):
    logging_obj: Final = _stream_logging_obj(router_claims_failures)

    reported, success_logging = await _stream_end_reports(
        logging_obj, ending, reader_closes_after_first_read=False, endpoint_type=endpoint_type
    )

    assert reported == []
    success_logging.assert_awaited_once()
