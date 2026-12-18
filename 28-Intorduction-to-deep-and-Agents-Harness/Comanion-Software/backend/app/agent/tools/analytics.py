"""Read-only analytics & revenue forecasting tools for analytics_agent."""

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class ReadOnlySQLInput(BaseModel):
    sql: str = Field(..., min_length=6, description="Read-only SELECT SQL query against the CRM tables.")
    max_rows: int = Field(default=100, ge=1, le=100)


@tool("run_readonly_sql", args_schema=ReadOnlySQLInput)
def run_readonly_sql_tool(sql: str, max_rows: int = 100) -> dict:
    """Execute a strictly validated read-only SELECT query (max 100 rows) against the CRM database."""
    with get_session() as db:
        return repo.run_readonly_sql(db, sql=sql, max_rows=max_rows)


@tool("get_pipeline_summary")
def get_pipeline_summary_tool() -> dict:
    """Compute weighted open pipeline, retainer MRR/ARR, stalled proposal value, at-risk MRR, and win rate."""
    with get_session() as db:
        return repo.get_pipeline_summary(db)


ANALYTICS_TOOLS = [
    run_readonly_sql_tool,
    get_pipeline_summary_tool,
]
