from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.extraction import DecomposedQuery
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.decompose_query import PROMPT as _SYSTEM_PROMPT

from app.core.logging import get_logger

logger = get_logger(__name__)


def decompose_query(state: PipelineState) -> list[str]:
    query = state.get("rewritten_query") or state.get("raw_query")
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]
    result = invoke_structured(DecomposedQuery, messages, temperature=0.0)
    subqueries = result.subqueries
    # if len(subqueries) > 1 and query not in subqueries:
    #     subqueries = [*subqueries, query]
    logger.info("decompose_query query=%s subqueries=%s", query, subqueries)
    return {"subqueries": subqueries}
