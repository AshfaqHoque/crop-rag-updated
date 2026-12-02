"""Extract crops from a query with the LLM."""

from langchain_core.messages import SystemMessage, HumanMessage

from app.core.logging import get_logger
from app.schemas.extraction import CropExtraction
from app.services.llm.client import invoke_structured
from app.services.pipeline.registry import get_known_crops
from app.services.pipeline.state import PipelineState
from app.prompts.pipeline.extract_crop import PROMPT as _SYSTEM_PROMPT

logger = get_logger(__name__)


def extract_crop(state: PipelineState) -> PipelineState:
    query = state.get("rewritten_query") or state.get("raw_query")
    crops = get_known_crops()
    crop_registry = "\n".join(
        f"- crop_name: {crop.crop_name} | bangla_name: {crop.crop_bangla_name}"
        for crop in crops
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT.format(crop_registry=crop_registry or "(empty)")),
        HumanMessage(content=query),
    ]

    result = invoke_structured(CropExtraction, messages, temperature=0.0)

    selected_crops = list(result.crops)
    # if any(crop in selected_crops for crop in _PADDY_CROPS):
    #     for crop in _PADDY_CROPS:
    #         if crop not in selected_crops:
    #             selected_crops.append(crop)
    logger.info("extract_crops query=%r crops=%s", query, selected_crops)
    return {
        **state,
        "crops": selected_crops,
    }