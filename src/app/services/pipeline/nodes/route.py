"""Route user queries before running agricultural retrieval."""
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.schemas.extraction import QueryUnderstanding
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.route import PROMPT as _SYSTEM_TEMPLATE

logger = get_logger(__name__)


def route(state: PipelineState) -> PipelineState:
    conversation = list(state.get("messages") or [])
    history = conversation[-3:-1] if conversation else []  
    messages = [
        SystemMessage(content=_SYSTEM_TEMPLATE),
        *history,
        HumanMessage(content=state["raw_query"]),
    ]
    result = invoke_structured(QueryUnderstanding, messages)
    if result.intent == "company_query":
        result.intent = "out_of_scope"  # company queries will be handled later
    logger.info("route intent=%s reason=%s", result.intent, result.reason)
    return {
        **state,
        "intent": result.intent,
        "intent_reason": result.reason,
    }