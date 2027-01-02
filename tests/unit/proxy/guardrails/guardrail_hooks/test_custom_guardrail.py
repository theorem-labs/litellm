import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.custom_guardrail import myCustomGuardrail
from litellm.types.utils import Choices, Message, ModelResponse


def _refusal_response(refusal: str) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(role="assistant", content=None, refusal=refusal),
            )
        ]
    )


@pytest.mark.asyncio
async def test_post_call_success_hook_blocks_a_banned_word_in_the_refusal():
    guardrail = myCustomGuardrail(guardrail_name="custom-post-guard", event_hook="post_call", default_on=True)

    with pytest.raises(ValueError, match="Coffee Detected"):
        await guardrail.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(),
            response=_refusal_response("I won't recommend a coffee brand."),
        )

