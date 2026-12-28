from __future__ import annotations

import logging

from fastmcp import FastMCP

logger = logging.getLogger(__name__)


def register_prompts(mcp: FastMCP) -> None:
    """Register MCP Prompts (reusable, parameterized prompt templates)."""

    @mcp.prompt(
        title="Summarize Text",
        description="Generate a structured summary of any input text in a chosen style.",
    )
    def summarize_text(text: str, style: str = "bullet_points") -> str:
        """Create a prompt asking the LLM to summarize text."""
        logger.info("Prompt 'summarize_text' requested with style=%s", style)
        return (
            f"Summarize the following text using the '{style}' style. "
            f"Keep the summary accurate, concise, and focused on key takeaways.\n\n"
            f"Text:\n{text}"
        )

    @mcp.prompt(
        title="Debug Error",
        description="Create a structured debugging prompt for diagnosing an error message.",
    )
    def debug_error(error_message: str, language: str = "python") -> str:
        """Create a prompt asking the LLM to diagnose an error and propose fixes."""
        logger.info("Prompt 'debug_error' requested for language=%s", language)
        return (
            f"You are a senior {language} engineer. Analyze the error below and provide:\n"
            "1. Most likely root cause\n"
            "2. Step-by-step fix\n"
            "3. How to prevent this issue in production\n\n"
            f"Error:\n```\n{error_message}\n```"
        )
