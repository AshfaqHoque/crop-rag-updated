"""Decide whether a crop_query should be answered via SQL or semantic RAG."""
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.schemas.sql import RetrievalModeDecision
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.decide_retrieval_mode import PROMPT as _SYSTEM
from app.services.sql.schema import DATABASE_SCHEMA   # we will put the schema string here

logger = get_logger(__name__)


def decide_retrieval_mode(state: PipelineState) -> PipelineState:
    messages = [
        SystemMessage(content=_SYSTEM.format(schema=DATABASE_SCHEMA)),
        HumanMessage(content=(f"User Query:\n{state['rewritten_query']}")),
    ]
    result = invoke_structured(RetrievalModeDecision, messages, temperature=0)

    logger.info("retrieval_mode=%s , reason=%s", result.mode, result.reason)
    return {
        **state,
        "retrieval_mode": result.mode,
        "retrieval_mode_reason": result.reason,
    }