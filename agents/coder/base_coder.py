"""Base code generation mode (single-shot plan + code).

The simplest generation strategy: one LLM call produces a natural language
plan followed by a complete code block. Used as the default / fallback mode
when diff or stepwise generation is not enabled or fails.
"""

from __future__ import annotations

import logging
from typing import Tuple

from llm import generate
from utils.response import extract_code, extract_text_up_to_code

logger = logging.getLogger("MLEvolve")


# ============ Response format prompt (rewrite mode specific) ============

RESPONSE_FORMAT = {
    "Response format": (
        "Your response should be a brief outline/sketch of your proposed solution in natural language, "
        "followed by a single markdown code block (wrapped in ```) which implements this solution and prints out the evaluation metric. "
        "There should be no additional headings or text in your response. Just natural language text followed by a newline and then the markdown code block. "
    )
}


DIFF_REWRITE_NOTE = (
    "The previous patch did not produce usable changed code for the parent solution. "
    "Return the complete runnable script with the intended changes applied, and preserve unrelated code."
)


def plan_and_code_query(
    agent_instance,
    prompt,
    retries: int = 3,
    *,
    parent_code: str | None = None,
    retry_note: str = "",
) -> Tuple[str, str]:
    """Generate plan + code; raise if code extraction exhausts its retries."""
    completion_text = None
    for _ in range(retries):
        request_prompt = prompt
        if retry_note:
            if isinstance(prompt, dict):
                request_prompt = {**prompt, "user": f"{prompt.get('user', '')}\n\n{retry_note}"}
            else:
                request_prompt = f"{prompt}\n\n{retry_note}"
        completion_text = generate(
            prompt=request_prompt,
            temperature=agent_instance.acfg.code.temp,
            cfg=agent_instance.cfg,
        )
        code = extract_code(completion_text)
        nl_text = extract_text_up_to_code(completion_text)

        if code and (parent_code is None or code.strip() != parent_code.strip()):
            return nl_text, code
        if code:
            logger.warning("Rewrite returned unchanged parent code")
            retry_note = (
                "The previous rewrite returned the same code as the parent. "
                "Apply a concrete change that addresses the task and return the complete runnable script."
            )

        logger.debug("Extraction retry...")

    logger.warning("Code extraction failed after retries")
    raise ValueError("Code extraction failed after retries")
