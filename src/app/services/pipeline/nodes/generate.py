"""Grounded final-answer generation node."""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.config import get_settings
from app.core.exceptions import LLMGenerationError
from app.core.logging import get_logger
from app.services.llm.client import invoke_text
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.generate import PROMPT as _SYSTEM_TEMPLATE
from app.prompts.pipeline.generate_unit_conversions import PROMPT as _UNIT_CONVERSIONS

logger = get_logger(__name__)


_UNIT_KEYWORDS = (
    # শতক / ডেসিমেল (decimal)
    "শতক", "শতাংশ", "ডেসিমেল", "ডেসিমাল", "শতকে", "শতাংশে", "ডেসিমেলে",
    # বিঘা (bigha)
    "বিঘা", "বিঘাতে", "বিঘায়",
    # কাঠা
    "কাঠা", "কাঠায়", "কাঠাতে",
    # একর (acre)
    "একর", "একরে",
    # হেক্টর (hectare)
    "হেক্টর", "হেক্টরে"
)


def _needs_units(text: str) -> bool:
    return any(keyword in text for keyword in _UNIT_KEYWORDS)


def _answer_language(language_type: str) -> str:
    if language_type == "bn":
        return "clear Bangla script (বাংলা লিপি)"
    if language_type == "ar":
        return "clear Arabic"
    if language_type == "en":
        return "clear English"
    return "clear English"


def _format_context(documents: list[Document]) -> str:
    if not documents:
        return "Empty context."
    max_chars = get_settings().context_max_chars_per_chunk
    formatted = []
    for index, document in enumerate(documents, start=1):
        chunk_id = document.metadata.get("chunk_id", "unknown")
        formatted.append(f"\n{document.page_content[:max_chars]}")
    return "\n\n".join(formatted)

def _fallback_message(language_type: str) -> str:
    if language_type == "bn":
        return "দুঃখিত, এই সম্পর্কে বর্তমানে আমার কাছে পর্যাপ্ত তথ্য নেই। আপনি কি একজন কৃষিবিদের সাথে কথা বলতে চান?"
    return "Sorry, I currently don't have enough information about this. Would you like to speak with an agronomist?"

def generate(state: PipelineState) -> PipelineState:
    conversation = list(state.get("messages") or [])
    history = conversation[-3:-1] if conversation else []
    context_documents = state.get("compressed_documents") or []
    context = _format_context(context_documents)

    if not context_documents:
        answer = _fallback_message(state.get("language_type", "en"))
        return {
            **state,
            "messages": [AIMessage(content=answer)],
            "answer": answer,
        }
    
    query = (state.get("raw_query") or state.get("raw_query", ""))
    # current_message = f"Retrieved Documents:\n{_format_context(context_documents)}\n\nUser Query: {query}"
    unit_check_text = state.get("rewritten_query") or query
    unit_block = _UNIT_CONVERSIONS if _needs_units(unit_check_text) else ""

    messages = [
        SystemMessage(
            content=_SYSTEM_TEMPLATE.format(
                answer_language=_answer_language(state.get("language_type", "en")),
                context=f"<knowledge_context>\n{context}\n</knowledge_context>",
                unit_conversion_list=unit_block,
            )
        ),
        *history,
        HumanMessage(content=query),
    ]

    total_chars = sum(len(str(m.content)) for m in messages)

    if total_chars > 20000:
        logger.warning("generate context truncated: total_chars=%d, context_chars=%d -> %d",total_chars,len(context),min(len(context), 18000),)
        messages[0].content = messages[0].content.replace(context, context[:18000])
    
    try:
        answer = invoke_text(messages).strip()
    except LLMGenerationError as e:
        err = str(e).lower()
        if any(k in err for k in ("token", "context length", "maximum context", "8192", "too long")):
            logger.warning("generate context overflow: %s", e)
            answer = _fallback_message(state.get("language_type", "english"))
        else:
            raise  # let other LLM failures bubble up as before

    logger.info("generate answer_chars=%d, length of history used=%d", len(answer), len(history))
    return {
        **state,
        "messages": [AIMessage(content=answer)],
        "answer": answer,
    }
