from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.schemas.sql import QueryPlan
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.sql_plan import PROMPT as _SYSTEM
from app.services.sql.schema import DATABASE_SCHEMA

logger = get_logger(__name__)


def sql_plan(state: PipelineState) -> PipelineState:
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(
            content=f"Database Schema:\n{DATABASE_SCHEMA}\n\nUser Query:\n{state['rewritten_query']}"
        ),
    ]
    plan = invoke_structured(QueryPlan, messages, temperature=0)
    logger.info("sql_plan operation=%s target=%s", plan.operation, plan.target)
    return {
        **state,
        "query_plan": plan.model_dump(),
    }