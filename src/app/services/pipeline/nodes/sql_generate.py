from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.schemas.sql import SQLResult
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.sql_generate import PROMPT as _SYSTEM
from app.services.sql.schema import DATABASE_SCHEMA

logger = get_logger(__name__)


def sql_generate(state: PipelineState) -> PipelineState:
    plan = state.get("query_plan") or {}
    query = state.get("rewritten_query") or ""
    entities = plan.get("entities_to_resolve") or []
    entity_lines = "\n".join(f'- {e["type"]}: "{e["mention"]}"' for e in entities)

    if plan.get("operation") == "unsupported":
        return {**state, "sql_query": None, "sql_error": "unsupported operation"}

    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(
            content=f"""
Database Schema:
{DATABASE_SCHEMA}

Rewritten Query:
{query}

Resolved Entities (exact database values, copy character for character):
{entity_lines}

Query Plan:
{plan}
"""
        ),
    ]
    result = invoke_structured(SQLResult, messages, temperature=0)
    logger.info("generated_sql=%s", result.sql[:200])
    return {
        **state,
        "sql_query": result.sql,
    } 