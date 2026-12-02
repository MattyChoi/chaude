"""Wire shapes for the Ollama HTTP API (the side clients talk to).

Only the fields this shim reads or writes are modelled.

- Request bodies (`*Request`) are Pydantic models: FastAPI validates them on the way in,
  so malformed client input is rejected before any handler code runs. Unknown fields are
  ignored, since Ollama clients send plenty this shim has no use for.
- Everything else is a TypedDict: plain JSON dicts the shim builds itself, typed for mypy
  and free at runtime. Pydantic also validates the TypedDicts nested inside a request.
"""

from typing import Any, Literal, NotRequired, TypedDict

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
Format = Literal["", "json"] | dict[str, Any]  # "json" or a JSON Schema; "" means none
Think = bool | Literal["low", "medium", "high"]  # levels are treated as True
KeepAlive = str | float  # ignored: llama-server keeps the model loaded
DoneReason = Literal["stop", "length", "load"]


# ------------------------------------------------------------------ shared
class Options(TypedDict, total=False):
    """`options` on /api/chat and /api/generate. Mapped onto OpenAI sampling params."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: int
    stop: list[str]
    presence_penalty: float
    frequency_penalty: float
    repeat_penalty: float
    num_predict: int  # -1 / -2 mean "unlimited"
    num_ctx: int  # ignored: context size is fixed by llama-server


class ToolCallFunction(TypedDict):
    name: str
    arguments: dict[str, Any]  # Ollama sends parsed JSON, not a string


class ToolCall(TypedDict):
    """Ollama tool calls carry no id; results are matched to calls by order."""

    function: ToolCallFunction


class ToolFunction(TypedDict):
    name: str
    description: NotRequired[str]
    parameters: NotRequired[dict[str, Any]]  # JSON Schema


class Tool(TypedDict):
    type: Literal["function"]
    function: ToolFunction


class Message(TypedDict):
    role: Role
    content: NotRequired[str | None]  # clients may omit it on assistant tool-call turns
    thinking: NotRequired[str]
    images: NotRequired[list[str] | None]  # base64-encoded
    tool_calls: NotRequired[list[ToolCall]]
    tool_name: NotRequired[str]  # on role="tool": which tool produced this result
    tool_call_id: NotRequired[str]  # non-standard; honoured if a client sends it


class FinalStats(TypedDict):
    """Fields added to the last (done=True) chunk. Durations are nanoseconds."""

    done_reason: DoneReason
    total_duration: int
    load_duration: int
    prompt_eval_count: int
    prompt_eval_duration: int
    eval_count: int
    eval_duration: int


class ErrorResponse(TypedDict):
    error: str


# ------------------------------------------------------------- requests
class _Request(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ChatRequest(_Request):
    """POST /api/chat"""

    model: str
    messages: list[Message] = Field(default_factory=list)
    tools: list[Tool] | None = None
    format: Format | None = None
    options: Options | None = None
    stream: bool = True
    think: Think | None = None
    keep_alive: KeepAlive | None = None


class GenerateRequest(_Request):
    """POST /api/generate. An empty prompt is Ollama's "load the model" call."""

    model: str
    prompt: str = ""
    system: str | None = None
    images: list[str] | None = None  # base64-encoded
    format: Format | None = None
    options: Options | None = None
    stream: bool = True
    think: Think | None = None
    raw: bool = False  # prompt is sent verbatim: no chat template, no system prompt
    keep_alive: KeepAlive | None = None


class ShowRequest(_Request):
    """POST /api/show. Older clients send `name` instead of `model`."""

    model: str = Field(validation_alias=AliasChoices("model", "name"))


class PullRequest(_Request):
    """POST /api/pull (a no-op here: the model is fixed by llama-server)."""

    model: str = Field(validation_alias=AliasChoices("model", "name"))
    stream: bool = True


# ------------------------------------------------------------- responses
class ChatResponse(TypedDict):
    """One NDJSON line when streaming, or the whole body when not.

    The final chunk has done=True plus the FinalStats fields.
    """

    model: str
    created_at: str  # ISO-8601, "Z" suffix
    message: Message
    done: bool
    done_reason: NotRequired[DoneReason]
    total_duration: NotRequired[int]
    load_duration: NotRequired[int]
    prompt_eval_count: NotRequired[int]
    prompt_eval_duration: NotRequired[int]
    eval_count: NotRequired[int]
    eval_duration: NotRequired[int]


class GenerateResponse(TypedDict):
    model: str
    created_at: str
    response: str
    thinking: NotRequired[str]
    done: bool
    done_reason: NotRequired[DoneReason]
    total_duration: NotRequired[int]
    load_duration: NotRequired[int]
    prompt_eval_count: NotRequired[int]
    prompt_eval_duration: NotRequired[int]
    eval_count: NotRequired[int]
    eval_duration: NotRequired[int]


# ------------------------------------------------------ model metadata
class ModelDetails(TypedDict):
    format: str
    family: str
    families: list[str]
    parameter_size: str
    quantization_level: str
    parent_model: str


class ModelEntry(TypedDict):
    name: str
    model: str
    modified_at: str
    size: int
    digest: str
    details: ModelDetails


class RunningModelEntry(ModelEntry):
    expires_at: str
    size_vram: int


class VersionResponse(TypedDict):
    """GET /api/version"""

    version: str


class TagsResponse(TypedDict):
    """GET /api/tags"""

    models: list[ModelEntry]


class PsResponse(TypedDict):
    """GET /api/ps"""

    models: list[RunningModelEntry]


class ShowResponse(TypedDict):
    modelfile: str
    parameters: str
    template: str
    details: ModelDetails
    model_info: dict[str, Any]
    capabilities: list[str]
    modified_at: str


class PullStatus(TypedDict):
    status: str
