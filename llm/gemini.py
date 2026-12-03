"""Gemini API backend: function calling (query), streaming generation (generate),
   prompt compilation, retry logic, and function-calling specs."""

import json
import logging
import time
import traceback
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import backoff
import jsonschema
from dataclasses_json import DataClassJsonMixin
from funcy import notnone, select_values
from google import genai
from google.genai import types
from config import Config
from .model_profiles import request_max_tokens, stage_config

logger = logging.getLogger("MLEvolve")

# ---------------------------------------------------------------------------
#  Type aliases
# ---------------------------------------------------------------------------
PromptType = str | dict | list
FunctionCallType = dict
OutputType = str | FunctionCallType


def _finish_reason(response) -> str | None:
    candidates = getattr(response, "candidates", None)
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return getattr(reason, "value", reason)


def _build_thinking_config(model_name: str, level: str = "high"):
    """Return a ThinkingConfig appropriate for the model, or None if unsupported.

    - Gemini 3.x: uses thinking_level ("minimal"/"low"/"medium"/"high")
    - Gemini 2.5 Pro: uses thinking_budget (128-32768; cannot disable)
    - Gemini 2.5 Flash/Flash-Lite: uses thinking_budget (0-24576; 0 disables)
    - Other Gemini: no thinking config
    """
    name = (model_name or "").lower()
    if name.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level=level)
    if name.startswith("gemini-2.5"):
        # Map level → budget. "high" forces max thinking.
        budget_map = {"minimal": 128, "low": 4096, "medium": 16384, "high": 32768}
        budget = budget_map.get(level, 32768)
        # Flash variants cap at 24576
        if "flash" in name:
            budget = min(budget, 24576)
        return types.ThinkingConfig(thinking_budget=budget)
    return None


# ---------------------------------------------------------------------------
#  Prompt & message helpers
# ---------------------------------------------------------------------------

@backoff.on_predicate(
    wait_gen=backoff.constant,
    interval=5,
    max_time=300,
)
def backoff_create(
    create_fn: Callable, retry_exceptions: list[Exception], *args, **kwargs
):
    """Call *create_fn* with automatic retry on transient errors."""
    try:
        return create_fn(*args, **kwargs)
    except retry_exceptions as e:
        logger.warning(f"Retryable error: {e}\n{traceback.format_exc()}")
        return False


def compile_prompt_to_md(prompt: PromptType, _header_depth: int = 1) -> str:
    if isinstance(prompt, str):
        return prompt.strip() + "\n"
    elif isinstance(prompt, list):
        return "\n".join([f"- {s.strip()}" for s in prompt] + ["\n"])

    out = []
    header_prefix = "#" * _header_depth
    for k, v in prompt.items():
        out.append(f"{header_prefix} {k}\n")
        out.append(compile_prompt_to_md(v, _header_depth=_header_depth + 1))
    return "\n".join(out)


@dataclass
class FunctionSpec(DataClassJsonMixin):
    name: str
    json_schema: dict  # JSON schema
    description: str

    def __post_init__(self):
        # validate the schema
        jsonschema.Draft7Validator.check_schema(self.json_schema)

    @property
    def as_openai_tool_dict(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.json_schema,
            },
            "strict": True,
        }

    @property
    def openai_tool_choice_dict(self):
        return {
            "type": "function",
            "function": {"name": self.name},
        }

# ---------------------------------------------------------------------------
#  Gemini client
# ---------------------------------------------------------------------------

_client: genai.Client = None  # type: ignore


GEMINI_TIMEOUT_EXCEPTIONS = (
    Exception,  # Gemini SDK may throw various exceptions
)


@lru_cache(maxsize=8)
def _configured_gemini_client(base_url: str, api_key: str) -> genai.Client:
    options = {"timeout": 1200000}
    if base_url:
        options["base_url"] = base_url.rstrip("/")
    return genai.Client(api_key=api_key or None, http_options=options)


def _client_for_stage(stage) -> genai.Client:
    return _configured_gemini_client(stage.base_url, stage.api_key)


def _convert_func_spec_to_gemini_tool(func_spec: FunctionSpec) -> types.Tool:
    """Convert FunctionSpec to Gemini Tool format."""
    function_declaration = types.FunctionDeclaration(
        name=func_spec.name,
        description=func_spec.description,
        parameters=func_spec.json_schema
    )
    return types.Tool(function_declarations=[function_declaration])


def query(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
    cfg: Config = None,
    *,
    stage: str | None = None,
    **model_kwargs,
) -> tuple[OutputType, float, int, int, dict]:
    filtered_kwargs: dict = select_values(notnone, model_kwargs)  # type: ignore
    model = filtered_kwargs.get("model", "gemini-3-pro-preview")
    stage = stage_config(cfg, model, stage)
    client = _client_for_stage(stage)

    # Construct contents for Gemini
    contents = []
    if system_message:
        if user_message:
            contents = f"{system_message}\n\n{user_message}"
        else:
            contents = system_message
    elif user_message:
        contents = user_message
    else:
        raise ValueError("Either system_message or user_message must be provided")

    # Build generation config with tools if func_spec is provided
    config_params = {
        "temperature": filtered_kwargs.get("temperature", 1.0),
        "max_output_tokens": request_max_tokens(model, getattr(stage, "max_tokens", 16384), filtered_kwargs.get("max_tokens")),
    }
    thinking_cfg = _build_thinking_config(filtered_kwargs.get("model", ""), level="low")
    if thinking_cfg is not None:
        config_params["thinking_config"] = thinking_cfg

    if func_spec is not None:
        config_params["response_mime_type"] = "application/json"
        config_params["response_json_schema"] = func_spec.json_schema

    generation_config = types.GenerateContentConfig(**config_params)

    t0 = time.time()
    logger.info(f"Querying Gemini with model: {filtered_kwargs.get('model')}")

    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=generation_config,
        )
        req_time = time.time() - t0
        usage = getattr(response, "usage_metadata", None)
        text = response.text

        # Parse response
        if func_spec is None:
            output = text
            logger.info(f"Gemini response: {output}", extra={"verbose": True})
        else:
            if not (text and text.strip()):
                raise ValueError("No response text from Gemini for structured output")
            output = json.loads(text)
            if isinstance(output, list):
                if len(output) > 0:
                    output = output[0]
                else:
                    raise ValueError("Gemini returned empty array for structured output")
            logger.info(f"Gemini structured output response: {output}", extra={"verbose": True})

        in_tokens = getattr(usage, "prompt_token_count", 0)
        out_tokens = getattr(usage, "candidates_token_count", 0)

        info = {
            "model": filtered_kwargs.get("model", "gemini-3-pro-preview"),
            "created": int(time.time()),
        }

        return output, req_time, in_tokens, out_tokens, info

    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        raise e


def generate(
    prompt: str | dict | list,
    cfg: Config,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stop_tokens: list[str] | None = None,
    json_schema: dict | None = None,
    max_retries: int = 20,
    retry_delay: float = 3,
) -> str:
    """Streaming text generation via Gemini API.

    Args:
        prompt: The text prompt to complete.
        cfg: Config instance (provides model name and initializes client).
        temperature: Sampling temperature (default 1.0).
        max_tokens: Max output tokens (default 16384).
        stop_tokens: Optional stop sequences.
        json_schema: Optional JSON schema for structured output.
        max_retries: Max retry attempts on failure.
        retry_delay: Seconds to wait between retries.

    Returns:
        The generated text (with <think> blocks stripped).
    """
    stage = cfg.agent.code
    client = _client_for_stage(stage)

    # Convert dict/list prompts to markdown string
    if prompt is not None and not isinstance(prompt, str):
        prompt = compile_prompt_to_md(prompt)

    logger.info(f"generate prompt: {prompt}", extra={"verbose": True})

    config_params = {
        "temperature": temperature if temperature is not None else 1.0,
        "max_output_tokens": request_max_tokens(stage.model, getattr(stage, "max_tokens", 16384), max_tokens),
        "stop_sequences": stop_tokens,
    }
    thinking_cfg = _build_thinking_config(cfg.agent.code.model, level="high")
    if thinking_cfg is not None:
        config_params["thinking_config"] = thinking_cfg

    if json_schema is not None:
        config_params["response_mime_type"] = "application/json"
        config_params["response_json_schema"] = json_schema
        logger.info("Enforcing JSON output with schema", extra={"verbose": True})

    generation_config = types.GenerateContentConfig(**config_params)
    model_name = cfg.agent.code.model
    can_retry_with_less_thinking = thinking_cfg is not None
    initial_output = None

    for attempt in range(max_retries):
        finish_reason = None
        try:
            response = client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
                config=generation_config,
            )
            full_text = ""
            for chunk in response:
                finish_reason = _finish_reason(chunk) or finish_reason
                if chunk.text:
                    full_text += chunk.text

            if "</think>" in full_text:
                full_text = full_text.split("</think>", 1)[1]
            empty = not full_text.strip()
            truncated = finish_reason == "MAX_TOKENS"
            if truncated or empty:
                status = "truncated" if truncated else "empty"
                logger.warning(
                    "Gemini generation %s for %s (finish_reason=%s, max_output_tokens=%s)",
                    status, model_name, finish_reason, config_params["max_output_tokens"],
                )
                recoverable = truncated or finish_reason in (None, "STOP", "FINISH_REASON_UNSPECIFIED")
                if recoverable and can_retry_with_less_thinking and attempt + 1 < max_retries:
                    can_retry_with_less_thinking = False
                    initial_output = full_text
                    generation_config = types.GenerateContentConfig(
                        **{**config_params, "thinking_config": _build_thinking_config(model_name, level="low")}
                    )
                    logger.info("Retrying Gemini generation once with lower thinking")
                    continue
            else:
                status = "completed"

            logger.info(f"generate response: {full_text}", extra={"verbose": True})
            # Retain partial output for the diff parser if the recovery came back empty.
            if empty and finish_reason in (None, "STOP", "FINISH_REASON_UNSPECIFIED", "MAX_TOKENS"):
                return initial_output or full_text
            return full_text

        except Exception as e:
            logger.warning(f"generate failed, retrying {attempt + 1}/{max_retries}: {e}")
            if attempt >= max_retries - 1:
                logger.error("generate retry limit reached")
                raise
            time.sleep(retry_delay)
