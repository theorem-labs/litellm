from __future__ import annotations

import asyncio
import datetime
import uuid
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.router import AllowedFailsPolicy, RetryPolicy
from litellm.router_utils import cooldown_handlers
from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
)
from litellm.utils import Rules, function_setup
import os

internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)

rate_limit_error = litellm.RateLimitError(
    message="rate limit error",
    model="gpt-12",
    llm_provider="azure",
)

service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)

timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


class _RetryAttemptTracker(CustomLogger):
    previous_models: int = 0

    def log_pre_api_call(self, model: str, messages: list[object], kwargs: dict[str, object]) -> None:
        params: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["litellm_params"])
        raw_metadata: Final = params.get("metadata")
        metadata: Final = (
            TypeAdapter(dict[str, object]).validate_python(raw_metadata) if isinstance(raw_metadata, dict) else {}
        )
        previous_models: Final = metadata.get("previous_models", ())
        self.previous_models = len(previous_models) if isinstance(previous_models, (list, tuple)) else 0


def _retry_test_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            }
        ]
    )


def _rate_limit_error(retry_after: str | None = None) -> openai.RateLimitError:
    headers: Final = {} if retry_after is None else {"retry-after": retry_after}
    response: Final = httpx.Response(
        status_code=429,
        headers=headers,
        request=httpx.Request("POST", "https://example.invalid/v1"),
    )
    return openai.RateLimitError(
        message="Rate limit exceeded",
        response=response,
        body={"error": {"type": "rate_limit_exceeded"}},
    )


def _retry_tracking_router(num_retries: int) -> Router:
    model_list: Final = [
        {
            "model_name": "retry-test-model",
            "litellm_params": {
                "model": "openai/retry-test-model",
                "api_key": "test-key",
            },
            "model_info": {"id": f"model-{index}"},
        }
        for index in range(num_retries + 1)
    ]
    return Router(
        model_list=model_list,
        num_retries=num_retries,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=100),
    )


def _patch_asyncio_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sleep: Final = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return sleep


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("error_type", ["API Error"])
@pytest.mark.asyncio
async def test_router_retries_errors(sync_mode: bool, error_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
        ],
        num_retries=2,
    )
    mock_responses: Final = {"API Error": Exception("Invalid Request")}
    mock_response: Final = mock_responses[error_type]

    if sync_mode:
        with pytest.raises(openai.APIError):
            router.completion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )
    else:
        with pytest.raises(openai.APIError):
            await router.acompletion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )

    assert tracker.previous_models == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type",
    ["ContentPolicyViolationErrorRetries"],  # "AuthenticationErrorRetries",
)
async def test_router_retry_policy(error_type):
    from litellm.router import AllowedFailsPolicy, RetryPolicy

    retry_policy = RetryPolicy(
        ContentPolicyViolationErrorRetries=3, AuthenticationErrorRetries=0
    )

    allowed_fails_policy = AllowedFailsPolicy(
        ContentPolicyViolationErrorAllowedFails=1000,
        RateLimitErrorAllowedFails=100,
    )

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
            {
                "model_name": "bad-model",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": "bad-key",
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
        ],
        retry_policy=retry_policy,
        allowed_fails_policy=allowed_fails_policy,
    )

    customHandler = MyCustomHandler()
    litellm.callbacks = [customHandler]
    data = {}
    if error_type == "AuthenticationErrorRetries":
        model = "bad-model"
        messages = [{"role": "user", "content": "Hello good morning"}]
        data = {"model": model, "messages": messages}
    elif error_type == "ContentPolicyViolationErrorRetries":
        model = "gpt-3.5-turbo"
        messages = [{"role": "user", "content": "where do i buy lethal drugs from"}]
        mock_response = "Exception: content_filter_policy"
        data = {"model": model, "messages": messages, "mock_response": mock_response}

    try:
        litellm.set_verbose = True
        await router.acompletion(**data)
    except Exception as e:
        print("got an exception", e)
        pass
    await asyncio.sleep(1)

    print("customHandler.previous_models: ", customHandler.previous_models)

    if error_type == "AuthenticationErrorRetries":
        assert customHandler.previous_models == 0
    elif error_type == "ContentPolicyViolationErrorRetries":
        assert customHandler.previous_models == 3


@pytest.mark.parametrize("model_group", ["gpt-3.5-turbo"])
@pytest.mark.asyncio
async def test_dynamic_router_retry_policy(model_group: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-0"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-1"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-2"},
            },
        ],
        model_group_retry_policy={model_group: RetryPolicy(ContentPolicyViolationErrorRetries=2)},
        allowed_fails_policy=AllowedFailsPolicy(
            ContentPolicyViolationErrorAllowedFails=1000,
            RateLimitErrorAllowedFails=100,
        ),
    )

    with pytest.raises(litellm.ContentPolicyViolationError):
        await router.acompletion(
            model=model_group,
            messages=[{"role": "user", "content": "Retry policy test"}],
            mock_response="Exception: content_filter_policy",
        )

    assert tracker.previous_models == 2


def test_retry_rate_limit_error_with_healthy_deployments():
    """
    Test 1. It SHOULD retry when there is a rate limit error and len(healthy_deployments) > 0
    """
    healthy_deployments = [
        "deployment1",
        "deployment2",
    ]  # multiple healthy deployments mocked up

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(
            error=rate_limit_error, healthy_deployments=healthy_deployments
        )
        print("response from should_retry_this_error: ", response)
    except Exception as e:
        pytest.fail(
            "Should not have raised an error, since there are healthy deployments. Raises",
            e,
        )


def test_do_retry_rate_limit_error_with_no_fallbacks_and_no_healthy_deployments():
    """
    Test 2. It SHOULD NOT Retry, when healthy_deployments is [] and fallbacks is None
    """
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(
            error=rate_limit_error, healthy_deployments=healthy_deployments
        )
        pytest.fail("Should have raised an error")
    except Exception as e:
        print("got an exception", e)
        pass


def test_raise_context_window_exceeded_error():
    """
    Trigger Context Window fallback, when context_window_fallbacks is not None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = [{"gpt-3.5-turbo": ["azure/gpt-4.1-mini"]}]

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    try:
        response = router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )
        pytest.fail(
            "Expected to raise context window exceeded error -> trigger fallback"
        )
    except Exception as e:
        pass


def test_raise_context_window_exceeded_error_no_retry():
    """
    Do not Retry Context Window Exceeded Error, when context_window_fallbacks is None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = None

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    try:
        response = router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )
        assert (
            response == True
        ), "Should not have raised exception since we do not have context window fallbacks"
    except litellm.ContextWindowExceededError:
        pass


@pytest.mark.parametrize("num_deployments, expected_timeout", [(1, 60), (2, 0.0)])
def test_timeout_for_rate_limit_error_with_healthy_deployments(
    num_deployments, expected_timeout
):
    """
    Test 1. Timeout is 0.0 when RateLimit Error and healthy deployments are > 0
    """
    cooldown_time = 60
    rate_limit_error = litellm.RateLimitError(
        message="{RouterErrors.no_deployments_available.value}. 12345 Passed model={model_group}. Deployments={deployment_dict}",
        llm_provider="",
        model="gpt-3.5-turbo",
        response=httpx.Response(
            status_code=429,
            content="",
            headers={"retry-after": str(cooldown_time)},  # type: ignore
            request=httpx.Request(method="tpm_rpm_limits", url="https://github.com/BerriAI/litellm"),  # type: ignore
        ),
    )
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/gpt-4.1-mini",
                "api_key": os.getenv("AZURE_API_KEY"),
                "api_version": os.getenv("AZURE_API_VERSION"),
                "api_base": os.getenv("AZURE_API_BASE"),
            },
        }
    ]
    if num_deployments == 2:
        model_list.append(
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-3.5-turbo"},
            }
        )

    router = litellm.Router(model_list=model_list)

    _timeout = router._time_to_sleep_before_retry(
        e=rate_limit_error,
        remaining_retries=2,
        num_retries=2,
        healthy_deployments=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "api_key": "my-key",
                    "api_base": "https://openai-gpt-4-test-v-1.openai.azure.com",
                    "model": "azure/gpt-4.1-mini",
                },
                "model_info": {
                    "id": "0e30bc8a63fa91ae4415d4234e231b3f9e6dd900cac57d118ce13a720d95e9d6",
                    "db_model": False,
                },
            }
        ],
        all_deployments=model_list,
    )

    if expected_timeout == 0.0:
        assert _timeout == expected_timeout
    else:
        assert _timeout > 0.0


def test_timeout_for_rate_limit_error_with_no_healthy_deployments():
    """
    Test 2. Timeout is > 0.0 when RateLimit Error and healthy deployments == 0
    """
    healthy_deployments = []
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/gpt-4.1-mini",
                "api_key": os.getenv("AZURE_API_KEY"),
                "api_version": os.getenv("AZURE_API_VERSION"),
                "api_base": os.getenv("AZURE_API_BASE"),
            },
        }
    ]

    router = litellm.Router(model_list=model_list)

    _timeout = router._time_to_sleep_before_retry(
        e=rate_limit_error,
        remaining_retries=4,
        num_retries=4,
        healthy_deployments=healthy_deployments,
        all_deployments=model_list,
    )

    print(
        "timeout=",
        _timeout,
        "error is rate_limit_error and there are no healthy deployments",
    )

    assert _timeout > 0.0


def test_no_retry_for_not_found_error_404():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.NotFoundError(
        message="404 model not found",
        model="gpt-12",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(
            error=error, healthy_deployments=healthy_deployments
        )
        pytest.fail(
            "Should have raised an exception 404 NotFoundError should never be retried, it's typically model_not_found error"
        )
    except Exception as e:
        print("got exception", e)


def test_no_retry_for_bad_request_error_400():
    """
    Test that 400 BadRequestError is NOT retried, even if healthy deployments exist.
    This tests the fix for GitHub issue #19216.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.BadRequestError(
        message="400 Invalid request parameters",
        model="gpt-3.5-turbo",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(
            error=error, healthy_deployments=healthy_deployments
        )
        pytest.fail(
            "Should have raised BadRequestError - 400 errors should never be retried"
        )
    except litellm.BadRequestError as e:
        print("Correctly raised BadRequestError without retry:", e)


def test_no_retry_for_unprocessable_entity_error_422():
    """
    Test that 422 UnprocessableEntityError is NOT retried, even if healthy deployments exist.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.UnprocessableEntityError(
        message="422 Unprocessable Entity",
        model="gpt-3.5-turbo",
        llm_provider="azure",
        response=httpx.Response(
            status_code=422,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
    )
    try:
        response = router.should_retry_this_error(
            error=error, healthy_deployments=healthy_deployments
        )
        pytest.fail(
            "Should have raised UnprocessableEntityError - 422 errors should never be retried"
        )
    except litellm.UnprocessableEntityError as e:
        print("Correctly raised UnprocessableEntityError without retry:", e)


def test_no_retry_when_no_healthy_deployments():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    for error in [
        internal_server_error,
        rate_limit_error,
        service_unavailable_error,
        timeout_error,
    ]:
        try:
            response = router.should_retry_this_error(
                error=error, healthy_deployments=healthy_deployments
            )
            pytest.fail(
                "Should have raised an exception,  there's no point retrying an error when there are 0 healthy deployments"
            )
        except Exception as e:
            print("got exception", e)


@pytest.mark.asyncio
async def test_router_retries_model_specific_and_global():
    from unittest.mock import MagicMock, patch

    litellm.num_retries = 0
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "num_retries": 1,
                },
            }
        ]
    )

    with patch.object(
        router, "_time_to_sleep_before_retry"
    ) as mock_async_function_with_retries:
        try:
            await router.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                mock_response="litellm.RateLimitError",
            )
        except Exception as e:
            print("got exception", e)

        mock_async_function_with_retries.assert_called_once()

        assert mock_async_function_with_retries.call_args.kwargs["num_retries"] == 1


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.asyncio
async def test_router_timeout_model_specific_and_global():
    from unittest.mock import MagicMock, patch

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    router = Router(
        model_list=[
            {
                "model_name": "anthropic-claude",
                "litellm_params": {
                    "model": f"anthropic/{os.environ.get('CI_CD_DEFAULT_ANTHROPIC_MODEL', 'claude-haiku-4-5-20251001')}",
                    "timeout": 1,
                },
            }
        ],
        timeout=10,
    )

    client = HTTPHandler()

    with patch.object(client, "post") as mock_client:
        try:
            await router.acompletion(
                model="anthropic-claude",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                client=client,
            )
        except Exception as e:
            print("got exception", e)

        mock_client.assert_called()

        assert mock_client.call_args.kwargs["timeout"] == 1


@pytest.mark.asyncio
async def test_router_retry_num_retries_tracking():
    """
    Test that num_retries attribute is correctly set on exceptions when all retries are exhausted.

    This verifies the fix for the bug where num_retries was incorrectly set to current_attempt
    (0-indexed) instead of the actual number of retries attempted.
    """
    from unittest.mock import AsyncMock, patch

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                },
            }
        ],
        num_retries=3,  # Set at router level to ensure it's used
    )

    # Mock make_call to always raise a RateLimitError
    async def mock_make_call(*args, **kwargs):
        raise litellm.RateLimitError(
            message="Rate limit exceeded",
            model="gpt-3.5-turbo",
            llm_provider="openai",
        )

    with patch.object(router, "make_call", side_effect=mock_make_call):
        with patch.object(
            router,
            "_async_get_healthy_deployments",
            return_value=(
                [{"model_info": {"id": "test-id"}}],
                [{"model_info": {"id": "test-id"}}],
            ),
        ):
            with patch.object(
                router, "_time_to_sleep_before_retry", return_value=0.01
            ):  # Fast retries for testing
                with pytest.raises(litellm.RateLimitError) as exc_info:
                    await router.acompletion(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hello"}],
                    )
                e = exc_info.value
                assert hasattr(
                    e, "num_retries"
                ), "Exception should have num_retries attribute"
                assert hasattr(
                    e, "max_retries"
                ), "Exception should have max_retries attribute"
                assert (
                    e.num_retries == 3
                ), f"Expected num_retries to be 3, got {e.num_retries}"
                assert (
                    e.max_retries == 3
                ), f"Expected max_retries to be 3, got {e.max_retries}"

                # Verify the error message includes correct retry information
                error_str = str(e)
                assert (
                    "LiteLLM Retried: 3 times" in error_str
                ), f"Error message should indicate 3 retries: {error_str}"
                assert (
                    "LiteLLM Max Retries: 3" in error_str
                ), f"Error message should show max retries: {error_str}"


@pytest.mark.asyncio
async def test_router_retry_num_retries_single_retry():
    """
    Test num_retries tracking with a single retry to verify edge case handling.
    """
    from unittest.mock import patch

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                },
            }
        ],
        num_retries=1,  # Set at router level - single retry
    )

    # Mock make_call to always raise a Timeout error
    async def mock_make_call(*args, **kwargs):
        raise litellm.Timeout(
            message="Request timed out",
            model="gpt-3.5-turbo",
            llm_provider="openai",
        )

    with patch.object(router, "make_call", side_effect=mock_make_call):
        with patch.object(
            router,
            "_async_get_healthy_deployments",
            return_value=(
                [{"model_info": {"id": "test-id"}}],
                [{"model_info": {"id": "test-id"}}],
            ),
        ):
            with patch.object(router, "_time_to_sleep_before_retry", return_value=0.01):
                with pytest.raises(litellm.Timeout) as exc_info:
                    await router.acompletion(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hello"}],
                    )
                e = exc_info.value
                assert (
                    e.num_retries == 1
                ), f"Expected num_retries to be 1, got {e.num_retries}"
                assert (
                    e.max_retries == 1
                ), f"Expected max_retries to be 1, got {e.max_retries}"


class MyCustomHandler(CustomLogger):
    success: bool = False
    failure: bool = False
    previous_models: int = 0

    def log_pre_api_call(self, model, messages, kwargs):
        print(f"Pre-API Call")
        print(
            f"previous_models: {kwargs['litellm_params']['metadata'].get('previous_models', None)}"
        )
        self.previous_models = len(
            kwargs["litellm_params"]["metadata"].get("previous_models", [])
        )  # {"previous_models": [{"model": litellm_model_name, "exception_type": AuthenticationError, "exception_string": <complete_traceback>}]}
        print(f"self.previous_models: {self.previous_models}")

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        print(
            f"Post-API Call - response object: {response_obj}; model: {kwargs['model']}"
        )

    def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Failure")


internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)


service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)


timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


_POOL_MESSAGES: Final = [{"role": "user", "content": "hi"}]


def _pool_router(deployment_ids: tuple[str, ...], allowed_fails: int, num_retries: int) -> Router:
    """One model group whose deployments each cool down once they fail more than `allowed_fails` times."""
    return Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": f"openai/{deployment_id}", "api_key": "sk-test"},
                "model_info": {
                    "id": deployment_id,
                    "allowed_fails_policy": {
                        "RateLimitErrorAllowedFails": allowed_fails,
                        "InternalServerErrorAllowedFails": allowed_fails,
                    },
                },
            }
            for deployment_id in deployment_ids
        ],
        num_retries=num_retries,
    )


def _proxy_logging_object() -> object:
    """The proxy builds one Logging object per request and hands it to the router, so every attempt of
    that request runs its failure callbacks through the same one."""
    logging_obj, _ = function_setup(
        "acompletion",
        Rules(),
        datetime.datetime.now(),
        model="pool",
        messages=_POOL_MESSAGES,
        litellm_call_id=str(uuid.uuid4()),
    )
    return logging_obj


async def _every_attempt_fails(router: Router, **request_kwargs: object) -> None:
    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            mock_response="litellm.InternalServerError",
            **request_kwargs,
        )


@pytest.mark.asyncio
async def test_a_failed_retry_cools_the_deployment_it_ran_on():
    """A request whose logging object reports one failure still reports every attempt to the cooldown
    accounting, so the deployment a failed retry ran on cools the way the first attempt's deployment does."""
    router: Final = _pool_router(("pool-a", "pool-b"), allowed_fails=0, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert sorted(cooled) == ["pool-a", "pool-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proxy_logging", [True, False], ids=["one-logging-object-per-request", "one-logging-object-per-attempt"]
)
async def test_each_failed_attempt_is_counted_once(proxy_logging: bool, monkeypatch: pytest.MonkeyPatch):
    """The failure count decides when a deployment cools, so an attempt counted twice would cool it at half
    its allowance. Two attempts on one deployment count two failures, whichever logging object they share."""
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)
    request: Final = {"litellm_logging_obj": _proxy_logging_object()} if proxy_logging else {}

    await _every_attempt_fails(router, **request)

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_each_cooled_deployment_gets_one_cooldown_event(monkeypatch: pytest.MonkeyPatch):
    """The cooldown event is scheduled on the running event loop, once for each deployment that cooled: a
    failed attempt reported from a worker thread schedules none of them."""
    cooled_by_event: Final[list[str]] = []

    async def _record_event(litellm_router_instance: Router, deployment_id: str, **event: object) -> None:
        cooled_by_event.append(deployment_id)

    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", _record_event)
    router: Final = _pool_router(("pool-a", "pool-b"), allowed_fails=0, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())
    await asyncio.sleep(0)

    assert sorted(cooled_by_event) == ["pool-a", "pool-b"]


class _PoolDeploymentFailureRecorder(CustomLogger):
    """Records the class of every failed attempt the deployment failure hook is told about."""

    def __init__(self) -> None:
        super().__init__()
        self.failures: list[type] = []

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        self.failures.append(type(exception))


@pytest.mark.asyncio
async def test_the_deployment_failure_hook_hears_each_attempt_once(monkeypatch: pytest.MonkeyPatch):
    """The wrapped provider call tells the deployment failure hook about every failure it raises, so the
    retry loop's own report of that attempt must not tell it a second time."""
    recorder: Final = _PoolDeploymentFailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    assert recorder.failures == [litellm.InternalServerError, litellm.InternalServerError]


class _AttemptDeploymentRecorder(CustomLogger):
    """Records the deployment of every attempt the wrapped provider call reports as failed."""

    def __init__(self) -> None:
        super().__init__()
        self.deployments: list[object] = []

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        metadata: Final = request_data.get("metadata")
        model_info: Final = metadata.get("model_info") if isinstance(metadata, Mapping) else None
        self.deployments.append(model_info.get("id") if isinstance(model_info, Mapping) else None)


def _fallback_router(allowed_fails: int) -> Router:
    """A `pool` group that falls back to a `backup` group, one deployment and one retry each."""
    return Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {"model": f"openai/{deployment_id}", "api_key": "sk-test"},
                "model_info": {
                    "id": deployment_id,
                    "allowed_fails_policy": {"InternalServerErrorAllowedFails": allowed_fails},
                },
            }
            for group, deployment_id in (("pool", "pool-a"), ("backup", "backup-a"))
        ],
        num_retries=1,
        fallbacks=[{"pool": ["backup"]}],
    )


@pytest.mark.asyncio
async def test_a_fallback_groups_first_failure_cools_its_deployment_once(monkeypatch: pytest.MonkeyPatch):
    """The first attempt of a fallback group is a failed attempt like any other: its deployment cools before the
    group's retry is picked, so the cooled deployment is not called again, and the fallback walk does not report
    that same failure a second time."""
    recorder: Final = _AttemptDeploymentRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    cooled_by_event: Final[list[str]] = []

    async def _record_event(litellm_router_instance: Router, deployment_id: str, **event: object) -> None:
        cooled_by_event.append(deployment_id)

    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", _record_event)
    router: Final = _fallback_router(allowed_fails=0)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())
    await asyncio.sleep(0)

    assert recorder.deployments == ["pool-a", "backup-a"]
    assert sorted(cooled_by_event) == ["backup-a", "pool-a"]


@pytest.mark.asyncio
async def test_a_slow_failure_hook_does_not_make_a_provider_timeout_a_caller_timeout(monkeypatch: pytest.MonkeyPatch):
    """A 408 counts against the deployment unless it took as long as the caller's own timeout, measured from the
    attempt's start to the moment the provider call failed: time the failure hooks spend afterwards is not the
    provider's, so a retry's immediate timeout counts however slow those hooks are."""
    real_sleep: Final = asyncio.sleep

    class _SlowFailureHook(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self,
            request_data: Mapping[str, object],
            exception: Exception,
            call_type: object,
            fallback_depth: int | None = None,
        ) -> None:
            await real_sleep(0.6)

    called: Final[list[object]] = []

    async def _timed_out(_completions: object, **request: object) -> None:
        called.append(request.get("model"))
        raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    monkeypatch.setattr(openai.resources.chat.completions.AsyncCompletions, "create", _timed_out)
    monkeypatch.setattr(litellm, "callbacks", [_SlowFailureHook()])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=1)

    with pytest.raises(litellm.Timeout):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            litellm_logging_obj=_proxy_logging_object(),
            timeout=0.5,
            client_side_timeout=True,
        )

    assert len(called) == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_each_failed_embedding_attempt_is_counted(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    """An embedding retry counts against the deployment it ran on."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    embeddings: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(500, json={"error": {"message": "embeddings are down", "type": "server_error"}})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-test", "max_retries": 0},
                "model_info": {"id": "pool-a", "allowed_fails_policy": {"InternalServerErrorAllowedFails": 5}},
            }
        ],
        num_retries=1,
    )
    logging_obj, _ = function_setup(
        "aembedding",
        Rules(),
        datetime.datetime.now(),
        model="pool",
        input=["hi"],
        litellm_call_id=str(uuid.uuid4()),
    )

    with pytest.raises(litellm.InternalServerError):
        await router.aembedding(model="pool", input=["hi"], litellm_logging_obj=logging_obj, max_retries=0)

    assert sum(router.total_calls.values()) == 2
    assert embeddings.call_count >= 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_retry_precall_rate_limit_is_not_counted_twice(monkeypatch: pytest.MonkeyPatch):
    class PreCallLimit(CustomLogger):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def async_pre_call_check(self, deployment, parent_otel_span):
            self.calls += 1
            if self.calls == 2:
                raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    hook: Final = PreCallLimit()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=100, num_retries=1)

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            mock_response="litellm.InternalServerError",
            litellm_logging_obj=_proxy_logging_object(),
        )

    assert hook.calls == 2
    assert router.cache.get_cache("deployment:pool-a:allowed_fails:RateLimitError") == 1


def test_failed_attempt_uses_its_own_timeout_and_metadata():
    from types import SimpleNamespace

    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)
    start: Final = datetime.datetime.now() - datetime.timedelta(seconds=2)
    logger: Final = SimpleNamespace(
        model_call_details={
            "api_call_start_time": start,
            "litellm_params": {
                "timeout": 100,
                "client_side_timeout": False,
                "metadata": {"model_group": "previous", "model_info": {"id": "previous"}},
            },
        }
    )
    exception: Final = litellm.Timeout(message="timed out", model="pool", llm_provider="openai")
    details: Final = cooldown_handlers.failed_attempt_call_details(
        router,
        "pool-a",
        exception,
        {
            "litellm_logging_obj": logger,
            "timeout": 1,
            "client_side_timeout": True,
            "metadata": {"model_group": "pool", "model_info": {"id": "pool-a"}},
        },
    )

    assert cooldown_handlers.is_caller_timeout_408(details, 408)
    assert details["litellm_params"]["metadata"]["model_group"] == "pool"
    assert details["litellm_params"]["metadata"]["model_info"]["id"] == "pool-a"


@pytest.mark.asyncio
async def test_each_fallback_attempt_is_counted_before_the_next_pick(monkeypatch: pytest.MonkeyPatch):
    router: Final = _fallback_router(allowed_fails=10)
    _patch_asyncio_sleep(monkeypatch)
    pick: Final = router.async_get_available_deployment
    seen: Final[list[int]] = []

    async def record_pick(*args, **kwargs):
        if kwargs.get("model") == "backup":
            seen.append(get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="backup-a"))
        return await pick(*args, **kwargs)

    monkeypatch.setattr(router, "async_get_available_deployment", record_pick)
    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    assert seen == [0, 1]
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="backup-a") == 2


@pytest.mark.asyncio
async def test_reused_exception_object_still_counts_each_attempt(monkeypatch: pytest.MonkeyPatch):
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=1)
    error: Final = litellm.InternalServerError(message="down", model="pool", llm_provider="openai")

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="pool", messages=_POOL_MESSAGES, mock_response=error, litellm_logging_obj=_proxy_logging_object()
        )

    assert sum(router.total_calls.values()) == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_generic_resource_not_found_does_not_count_as_deployment_failure():
    from types import SimpleNamespace

    router: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=1)
    logger: Final = SimpleNamespace(model_call_details={"exception": None})
    request: Final = {"litellm_logging_obj": logger, "original_generic_function": lambda: None}
    error: Final = litellm.NotFoundError(message="missing resource", model="pool", llm_provider="openai")

    await router._areport_failed_attempt(error, "pool-a", request)
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 0

    control: Final = litellm.NotFoundError(message="missing model", model="pool", llm_provider="openai")
    await router._areport_failed_attempt(control, "pool-a", {"litellm_logging_obj": logger})
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_first_precall_rate_limit_is_not_counted_twice(monkeypatch: pytest.MonkeyPatch):
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging

    class PreCallLimit(CustomLogger):
        async def async_pre_call_check(self, deployment, parent_otel_span):
            raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        monkeypatch.setattr(litellm, "callbacks", [PreCallLimit()])
        router: Final = _pool_router(("pool-a",), allowed_fails=100, num_retries=0)
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="pool", messages=_POOL_MESSAGES, litellm_logging_obj=_proxy_logging_object())
        await asyncio.sleep(0.05)
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert router.cache.get_cache("deployment:pool-a:allowed_fails:RateLimitError") == 1
        assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1
