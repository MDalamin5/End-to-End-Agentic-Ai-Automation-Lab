from __future__ import annotations

import logging
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastmcp import FastMCP

logger = logging.getLogger(__name__)


def register_tools(mcp: FastMCP) -> None:
    """Register MCP Tools (model-controlled actions and computations)."""

    @mcp.tool(tags={"math"})
    def add(a: int, b: int) -> int:
        """Add two integers together and return the sum.

        Args:
            a: First integer.
            b: Second integer.
        """
        logger.info("Tool 'add' called with a=%s, b=%s", a, b)
        return a + b

    @mcp.tool(tags={"utility"})
    def get_current_time(timezone_name: str = "UTC") -> dict[str, str]:
        """Return the current date and time in the requested IANA timezone.

        Args:
            timezone_name: IANA timezone name (e.g. 'UTC', 'Asia/Dhaka', 'America/New_York').
        """
        logger.info("Tool 'get_current_time' called with timezone_name=%s", timezone_name)
        try:
            tz = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone: '{timezone_name}'. Use an IANA name like 'UTC'.") from exc

        now = datetime.now(tz)
        return {
            "timezone": timezone_name,
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
        }
