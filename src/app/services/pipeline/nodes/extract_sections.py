from langchain_core.messages import SystemMessage, HumanMessage

from app.schemas.extraction import SectionIdentifier
from app.services.llm.client import invoke_structured
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.extract_sections import PROMPT as SYSTEM_PROMPT
from app.core.logging import get_logger

logger = get_logger(__name__)


def extract_sections(state: PipelineState) -> PipelineState:
    query = state.get("rewritten_query") or state.get("raw_query")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Query:\n{query}"),
    ]
    result = invoke_structured(SectionIdentifier, messages, temperature=0.0)
    logger.info("extract_sections query=%r sections=%s entities=%s",query, result.sections, result.entities)

    return {
        **state,
        "sections": result.sections,
        "entities_to_resolve": [e.model_dump() for e in result.entities],
    }