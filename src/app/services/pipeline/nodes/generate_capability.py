"""Answer questions about the assistant's supported coverage."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.logging import get_logger
from app.services.llm.client import invoke_text
from app.services.pipeline.nodes.generate import _answer_language
from app.services.pipeline.registry import get_known_crops
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.generate_capability import PROMPT as _SYSTEM_TEMPLATE

logger = get_logger(__name__)


def generate_capability(state: PipelineState) -> PipelineState:
    crops = get_known_crops()
    crop_registry = "\n".join(
        f"- {crop.crop_name} ({crop.crop_bangla_name})" if crop.crop_bangla_name else f"- {crop.crop_name}"
        for crop in crops
    ) or "(No crop list is currently available.)"
    conversation = list(state.get("messages") or [])
    history = conversation[-3:-1] if conversation else []
    messages = [
        SystemMessage(
            content=_SYSTEM_TEMPLATE.format(
                answer_language=_answer_language(state.get("language_type", "english")),
                crop_registry=crop_registry,
            )
        ),
        *history,
        HumanMessage(content=state.get("raw_query", "")),
    ]

    answer = invoke_text(messages).strip()
    logger.info("generate_capability answer_chars=%d, crops=%d", len(answer), len(crops))
    return {
        **state,
        "messages": [AIMessage(content=answer)],
        "answer": answer,
    }