"""Generate a natural-language answer from SQL results."""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.services.llm.client import invoke_text
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.generate_sql_answer import PROMPT as _SYSTEM

logger = get_logger(__name__)


def generate_sql_answer(state: PipelineState) -> PipelineState:
    language = "Bangla" if state.get("language_type") == "bn" else "English"
    results = state.get("sql_results") or []
    error = state.get("sql_error")

    context = {
        "query": state["raw_query"],
        "rewritten_query": state["rewritten_query"],
        "sql": state.get("sql_query"),
        "results": results,
        "error": error,
    }

    messages = [
        SystemMessage(content=_SYSTEM.format(answer_language=language)),
        HumanMessage(content=str(context)),
    ]

    answer = invoke_text(messages)
    logger.info("sql_answer_generated length=%d", len(answer))

    return {
        **state,
        "answer": answer.strip(),
        "messages": [AIMessage(content=answer.strip())],
    }