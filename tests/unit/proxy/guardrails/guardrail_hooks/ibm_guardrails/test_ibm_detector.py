import json
from typing import Final

import httpx
import pytest
import respx

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.ibm_guardrails.ibm_detector import IBMGuardrailDetector
from litellm.types.utils import Choices, Message, ModelResponse

pytestmark = pytest.mark.usefixtures("httpx_transport")

_BASE_URL: Final = "https://ibm-guardrails.example.test"
_REFUSAL: Final = "I can't repeat the social security number 078-05-1120"


def _request() -> dict[str, list[dict[str, str]]]:
    return {"messages": [{"role": "user", "content": "What is his SSN?"}]}


def _guardrail(is_detector_server: bool) -> IBMGuardrailDetector:
    return IBMGuardrailDetector(
        guardrail_name="ibm-guard",
        auth_token="ibm-token",
        base_url=_BASE_URL,
        detector_id="pii-detector",
        is_detector_server=is_detector_server,
        event_hook="post_call",
        default_on=True,
    )


def _response(content: str | None) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(index=0, finish_reason="stop", message=Message(content=content, refusal=_REFUSAL))]
    )


def _detections(text: str) -> list[dict[str, object]]:
    if _REFUSAL not in text:
        return []
    return [{"start": 0, "end": len(text), "text": text, "detection_type": "pii", "detection": "ssn", "score": 0.99}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [pytest.param(None, id="refusal-only"), pytest.param("Here is what I can say.", id="content-and-refusal")],
)
async def test_detector_server_post_call_sends_refusal_so_a_flagged_refusal_is_blocked(
    respx_mock: respx.MockRouter, content: str | None
) -> None:
    route: Final = respx_mock.post(f"{_BASE_URL}/api/v1/text/contents").mock(
        side_effect=lambda request: httpx.Response(
            200, json=[_detections(text) for text in json.loads(request.content)["contents"]]
        )
    )

    with pytest.raises(ValueError, match="1 violation"):
        await _guardrail(is_detector_server=True).async_post_call_success_hook(
            data=_request(), user_api_key_dict=UserAPIKeyAuth(), response=_response(content)
        )

    assert json.loads(route.calls.last.request.content)["contents"] == [text for text in (content, _REFUSAL) if text]


@pytest.mark.asyncio
async def test_orchestrator_post_call_sends_refusal_so_a_flagged_refusal_is_blocked(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(f"{_BASE_URL}/api/v2/text/detection/content").mock(
        side_effect=lambda request: httpx.Response(
            200, json={"detections": _detections(json.loads(request.content)["content"])}
        )
    )

    with pytest.raises(ValueError, match="1 violation"):
        await _guardrail(is_detector_server=False).async_post_call_success_hook(
            data=_request(), user_api_key_dict=UserAPIKeyAuth(), response=_response(None)
        )

    assert json.loads(route.calls.last.request.content)["content"] == _REFUSAL
