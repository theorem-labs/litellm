from typing import Final

from litellm.litellm_core_utils.served_output_texts import (
    SERVED_OUTPUT_TEXTS_KEY,
    ServedChoiceText,
    ServedTexts,
    overlay_served_output_texts,
    record_served_output_texts,
    served_output_texts,
    served_stream_output_texts,
)
from litellm.types.utils import Choices, Delta, Message, ModelResponse, ModelResponseStream, StreamingChoices

RAW = "Card: 4111 1111 1111 1111"
MASKED = "Card: <CREDIT_CARD>"


def _chat_response(*texts: str) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(index=i, message=Message(content=text, role="assistant")) for i, text in enumerate(texts)]
    )


def _chat_dict(*texts: str) -> dict[str, object]:
    return {
        "id": "x",
        "choices": [
            {"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
            for i, text in enumerate(texts)
        ],
    }


def _served(*contents: str | None) -> ServedTexts:
    return tuple(ServedChoiceText(content) for content in contents)


def _choice_texts(response: object) -> ServedTexts:
    texts = served_output_texts(response)
    assert texts is not None, response
    return texts


def _stream_chunk(text: str, index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(content=text))])


def test_served_output_texts_reads_each_response_shape():
    assert served_output_texts(_chat_response(MASKED, "second")) == _served(MASKED, "second")
    assert served_output_texts(_chat_dict(MASKED)) == _served(MASKED)
    assert served_output_texts(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        }
    ) == _served("ab")
    responses_api: dict[str, object] = {
        "object": "response",
        "output": [
            {"type": "reasoning", "content": []},
            {"type": "message", "content": [{"type": "output_text", "text": MASKED}]},
        ],
    }
    assert served_output_texts(responses_api) == _served(MASKED)
    assert served_output_texts({"data": [{"embedding": [0.1]}]}) is None
    assert served_output_texts("plain") is None


def test_served_stream_output_texts_joins_chat_chunks_and_reads_anthropic_sse():
    assert served_stream_output_texts([_stream_chunk("Card: "), _stream_chunk("<CREDIT_CARD>")]) == _served(MASKED)
    sse = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message","role":"assistant",'
        '"content":[],"model":"x","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{MASKED}"}}}}\n\n',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    assert served_stream_output_texts(tuple(chunk.encode() for chunk in sse)) == _served(MASKED)
    assert served_stream_output_texts([]) is None
    assert served_stream_output_texts([b"not sse"]) is None


def test_served_stream_output_texts_keeps_every_choice_index_when_chunks_carry_one_choice_each():
    chunks = [_stream_chunk("first ", 0), _stream_chunk(MASKED, 1), _stream_chunk("choice", 0)]
    assert served_stream_output_texts(chunks) == _served("first choice", MASKED)


def test_blanked_output_is_served_as_empty_text_and_overlaid():
    assert served_output_texts(_chat_response("")) == _served("")
    assert served_output_texts(
        {"type": "message", "role": "assistant", "content": [{"type": "text", "text": ""}]}
    ) == _served("")
    assert served_stream_output_texts([_stream_chunk("")]) == _served("")
    assert _choice_texts(overlay_served_output_texts(_chat_dict(RAW), _served(""))) == _served("")


def test_overlay_replaces_logged_choice_text_with_served_text():
    logged = _chat_dict(RAW, RAW)
    overlaid = overlay_served_output_texts(logged, _served(MASKED))
    assert _choice_texts(overlaid) == _served(MASKED, RAW)
    assert isinstance(overlaid, dict)
    assert overlaid["id"] == "x"
    assert _choice_texts(logged) == _served(RAW, RAW)


def test_overlay_leaves_unreadable_inputs_untouched():
    logged = _chat_dict(RAW)
    assert overlay_served_output_texts(logged, None) is logged
    assert overlay_served_output_texts(logged, "not a tuple") is logged
    assert overlay_served_output_texts(logged, (MASKED,)) is logged
    assert overlay_served_output_texts(logged, _served(None)) == logged
    assert overlay_served_output_texts("text", _served(MASKED)) == "text"
    assert overlay_served_output_texts({"data": []}, _served(MASKED)) == {"data": []}


def test_record_served_output_texts_only_writes_readable_texts():
    details: dict[str, object] = {}
    record_served_output_texts(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details
    record_served_output_texts(details, _served(MASKED))
    assert details[SERVED_OUTPUT_TEXTS_KEY] == _served(MASKED)


def _refusal_chunk(refusal: str, index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(content=None, refusal=refusal))])


def test_a_served_refusal_stream_overwrites_the_logged_refusal():
    served: Final = served_stream_output_texts([_refusal_chunk("I can't "), _refusal_chunk(MASKED)])
    assert served == (ServedChoiceText(None, f"I can't {MASKED}"),)
    logged: Final = {
        "id": "x",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "refusal": f"I can't {RAW}"}}],
    }
    overlaid: Final = overlay_served_output_texts(logged, served)
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    assert choices[0]["message"] == {"role": "assistant", "content": None, "refusal": f"I can't {MASKED}"}


def test_a_served_refusal_keeps_its_place_beside_the_served_content_of_each_choice():
    response: Final = ModelResponse(
        choices=[
            Choices(index=0, message=Message(content=None, refusal=MASKED, role="assistant")),
            Choices(index=1, message=Message(content="second", role="assistant")),
        ]
    )
    assert served_output_texts(response) == (ServedChoiceText(None, MASKED), ServedChoiceText("second"))
    assert served_stream_output_texts([_refusal_chunk(MASKED), _stream_chunk("second", 1)]) == (
        ServedChoiceText(None, MASKED),
        ServedChoiceText("second"),
    )


def test_an_unchanged_refusal_beside_empty_served_content_leaves_the_logged_choice_alone():
    logged: Final = {
        "id": "x",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "refusal": RAW}}],
    }
    assert overlay_served_output_texts(logged, (ServedChoiceText("", RAW),)) == logged


def test_a_served_refusal_is_not_added_to_a_logged_message_without_one():
    logged: Final = _chat_dict(RAW)
    overlaid: Final = overlay_served_output_texts(logged, (ServedChoiceText(MASKED, "I can't help."),))
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    assert choices[0]["message"] == {"role": "assistant", "content": MASKED}
