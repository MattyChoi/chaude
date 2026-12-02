"""Wire shapes for the OpenAI chat-completions API as served by llama-server upstream.

Includes llama-server's extensions (`timings`, `reasoning_content`, `top_k`, `min_p`,
`repeat_penalty`, `chat_template_kwargs`). Only the fields this shim uses are modelled.
"""

from typing import Any, Literal, NotRequired, TypedDict

Role = Literal["system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "tool_calls"]


# ------------------------------------------------------------- messages
class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class ImageUrl(TypedDict):
    url: str  # e.g. "data:image/png;base64,..."


class ImageUrlPart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageUrl


ContentPart = TextPart | ImageUrlPart


class FunctionCall(TypedDict):
    name: str
    arguments: str  # JSON-encoded string, unlike Ollama


class ToolCall(TypedDict):
    id: str
    type: Literal["function"]
    function: FunctionCall


class Message(TypedDict):
    role: Role
    content: str | list[ContentPart] | None
    tool_calls: NotRequired[list[ToolCall]]
    tool_call_id: NotRequired[str]  # required on role="tool"
    name: NotRequired[str]
    reasoning_content: NotRequired[str]  # llama-server: thinking text


# ------------------------------------------------------------- request
class FunctionDef(TypedDict):
    name: str
    description: NotRequired[str]
    parameters: NotRequired[dict[str, Any]]  # JSON Schema


class Tool(TypedDict):
    type: Literal["function"]
    function: FunctionDef


class JsonObjectFormat(TypedDict):
    type: Literal["json_object"]


class JsonSchemaSpec(TypedDict):
    name: str
    schema: dict[str, Any]
    strict: NotRequired[bool]


class JsonSchemaFormat(TypedDict):
    type: Literal["json_schema"]
    json_schema: JsonSchemaSpec


ResponseFormat = JsonObjectFormat | JsonSchemaFormat


class StreamOptions(TypedDict):
    include_usage: bool


class ChatTemplateKwargs(TypedDict, total=False):
    enable_thinking: bool


class ChatCompletionRequest(TypedDict):
    """POST /v1/chat/completions"""

    model: str
    messages: list[Message]
    stream: NotRequired[bool]
    stream_options: NotRequired[StreamOptions]
    temperature: NotRequired[float]
    top_p: NotRequired[float]
    top_k: NotRequired[int]
    min_p: NotRequired[float]
    seed: NotRequired[int]
    stop: NotRequired[str | list[str]]
    presence_penalty: NotRequired[float]
    frequency_penalty: NotRequired[float]
    repeat_penalty: NotRequired[float]
    max_tokens: NotRequired[int]
    response_format: NotRequired[ResponseFormat]
    tools: NotRequired[list[Tool]]
    chat_template_kwargs: NotRequired[ChatTemplateKwargs]


# ------------------------------------------------------------- response
class Usage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Timings(TypedDict, total=False):
    """llama-server extension; the source of the TTFT / tokens/s / draft metrics."""

    prompt_n: int
    prompt_ms: float
    prompt_per_second: float
    predicted_n: int
    predicted_ms: float
    predicted_per_second: float
    draft_n: int  # speculative tokens drafted
    draft_n_accepted: int


class Choice(TypedDict):
    index: int
    message: Message
    finish_reason: FinishReason | None


class ChatCompletion(TypedDict):
    """Non-streaming response body."""

    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: list[Choice]
    usage: NotRequired[Usage]
    timings: NotRequired[Timings]


# ------------------------------------------------------------- streaming
class FunctionCallDelta(TypedDict, total=False):
    name: str
    arguments: str  # fragments; concatenate across chunks


class ToolCallDelta(TypedDict):
    index: int  # which tool call this fragment belongs to
    id: NotRequired[str]
    type: NotRequired[Literal["function"]]
    function: NotRequired[FunctionCallDelta]


class Delta(TypedDict, total=False):
    role: Role
    content: str | None
    reasoning_content: str | None
    tool_calls: list[ToolCallDelta]


class ChunkChoice(TypedDict):
    index: int
    delta: Delta
    finish_reason: FinishReason | None


class ChatCompletionChunk(TypedDict):
    """One `data: {...}` SSE event. The stream ends with `data: [DONE]`.

    With stream_options.include_usage, a final chunk has empty choices and `usage`.
    """

    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: NotRequired[Usage | None]
    timings: NotRequired[Timings]


class ErrorDetail(TypedDict):
    message: str
    type: NotRequired[str]
    code: NotRequired[int | str]


class ErrorResponse(TypedDict):
    error: ErrorDetail
