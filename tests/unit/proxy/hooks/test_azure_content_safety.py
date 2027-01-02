import sys
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType, SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety
from litellm.types.utils import Choices, Message, ModelResponse

_FLAGGED_MARKER: Final = "synthetic-hate-marker"
_FLAGGED_SEVERITY: Final = 6


class _TextCategory(str, Enum):
    HATE = "Hate"
    SELF_HARM = "SelfHarm"
    SEXUAL = "Sexual"
    VIOLENCE = "Violence"


@dataclass(frozen=True, slots=True)
class _AnalyzeTextOptions:
    text: str
    output_type: str


@dataclass(frozen=True, slots=True)
class _CategoryAnalysis:
    category: _TextCategory
    severity: int


@dataclass(frozen=True, slots=True)
class _AnalyzeTextResult:
    categories_analysis: tuple[_CategoryAnalysis, ...]


@dataclass(frozen=True, slots=True)
class _AzureKeyCredential:
    key: str


@dataclass(frozen=True, slots=True)
class _ContentSafetyClient:
    endpoint: str
    credential: _AzureKeyCredential

    async def analyze_text(self, request: _AnalyzeTextOptions) -> _AnalyzeTextResult:
        severity: Final = _FLAGGED_SEVERITY if _FLAGGED_MARKER in request.text else 0
        return _AnalyzeTextResult(categories_analysis=(_CategoryAnalysis(_TextCategory.HATE, severity),))


class _HttpResponseError(Exception):
    pass


_CONTENT_SAFETY_SDK: Final = MappingProxyType(
    {
        "azure.ai.contentsafety.aio": SimpleNamespace(ContentSafetyClient=_ContentSafetyClient),
        "azure.ai.contentsafety.models": SimpleNamespace(
            AnalyzeTextOptions=_AnalyzeTextOptions,
            AnalyzeTextOutputType=SimpleNamespace(EIGHT_SEVERITY_LEVELS="EightSeverityLevels"),
            TextCategory=_TextCategory,
        ),
        "azure.core.credentials": SimpleNamespace(AzureKeyCredential=_AzureKeyCredential),
        "azure.core.exceptions": SimpleNamespace(HttpResponseError=_HttpResponseError),
    }
)


@pytest.fixture
def content_safety(monkeypatch: pytest.MonkeyPatch) -> PROXY_AzureContentSafety:
    for module_name, module in _CONTENT_SAFETY_SDK.items():
        monkeypatch.setitem(sys.modules, module_name, module)
    return PROXY_AzureContentSafety(endpoint="https://content-safety.invalid", api_key="test-key")


def _refusal_response(content: str | None, refusal: str) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(index=0, message=Message(role="assistant", content=content, refusal=refusal))]
    )


@pytest.mark.parametrize("content", [None, "a clean answer"])
async def test_post_call_success_hook_blocks_a_policy_violating_refusal(
    content_safety: PROXY_AzureContentSafety, content: str | None
) -> None:
    await content_safety.async_post_call_success_hook(
        data={}, user_api_key_dict=UserAPIKeyAuth(), response=_refusal_response(content, "a clean refusal")
    )

    with pytest.raises(HTTPException) as blocked:
        await content_safety.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(),
            response=_refusal_response(content, f"I refuse, {_FLAGGED_MARKER}"),
        )

    assert (blocked.value.detail["category"], blocked.value.detail["severity"]) == (
        _TextCategory.HATE,
        _FLAGGED_SEVERITY,
    ), blocked.value.detail
