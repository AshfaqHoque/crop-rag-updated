"""Generate concise, friendly responses for casual conversation."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.services.llm.client import invoke_text
from app.services.pipeline.nodes.generate import _answer_language
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.generate_chitchat import PROMPT as _SYSTEM_TEMPLATE

logger = get_logger(__name__)


def generate_chitchat(state: PipelineState) -> PipelineState:
    conversation = list(state.get("messages") or [])
    history = conversation[-3:-1] if conversation else []
    messages = [
        SystemMessage(
            content=_SYSTEM_TEMPLATE.format(
                answer_language=_answer_language(state.get("language_type", "english"))
            )
        ),
        *history,
        HumanMessage(content=state.get("raw_query", "")),
    ]

    answer = invoke_text(messages).strip()
    logger.info("generate_chitchat answer_chars=%d, history_used=%d", len(answer), len(history))
    return {
        **state,
        "messages": [AIMessage(content=answer)],
        "answer": answer,
    }