import json
import logging
import re
from typing import Literal, Dict, Any, List

from langgraph.graph import StateGraph, END
from pydantic import ValidationError

from app.schemas.state import FeedbackState, FeedbackAnalysis
from app.services.llm_service import run_completion

logger = logging.getLogger(__name__)

# System instructions detailing the structured JSON schema requested
ANALYSIS_SYSTEM_PROMPT = f"""
You are an expert AI customer support analyst.
Your task is to analyze the customer feedback and return a JSON object.
Do not include any explanation or extra text. Return ONLY the JSON object.

The JSON schema must strictly conform to this structure:
{json.dumps(FeedbackAnalysis.model_json_schema(), indent=2)}
"""

def clean_and_parse_json(text: str) -> dict:
    """Cleans potential markdown codeblocks and extracts the JSON block from text."""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # Fallback to regex search for '{ ... }' block if there's surrounding text
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)

    data = json.loads(cleaned)
    # Validate structure using Pydantic
    validated = FeedbackAnalysis.model_validate(data)
    return validated.model_dump()

# --- Graph Nodes ---

def extract_feedback(state: FeedbackState) -> Dict[str, Any]:
    """Node: Extract feedback data using LLM and validate with Pydantic."""
    logger.info("Entering extract_feedback node")
    text = state["feedback_text"]
    disable_groq = state.get("disable_groq", False)
    disable_openai = state.get("disable_openai", False)
    
    messages = [
        {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
        {"role": "user", "content": f"Feedback to analyze:\n\n{text}"}
    ]

    try:
        raw_response = run_completion(
            messages,
            json_format=True,
            disable_groq=disable_groq,
            disable_openai=disable_openai
        )
        analysis_data = clean_and_parse_json(raw_response)
        return {
            "analysis": analysis_data,
            "success": True,
            "validation_errors": None
        }
    except Exception as e:
        error_msg = f"Validation or model execution error: {str(e)}"
        logger.warning(error_msg)
        return {
            "success": False,
            "validation_errors": [error_msg],
            "retry_count": state.get("retry_count", 0) + 1
        }

def repair_feedback(state: FeedbackState) -> Dict[str, Any]:
    """Node: Fallback node to repair invalid JSON or incorrect schema responses."""
    logger.info("Entering repair_feedback node (fallback/repair)")
    text = state["feedback_text"]
    errors = state.get("validation_errors", [])
    disable_groq = state.get("disable_groq", False)
    disable_openai = state.get("disable_openai", False)
    
    repair_prompt = f"""
We attempted to parse the feedback, but it failed validation with these errors:
{json.dumps(errors, indent=2)}

Please output the analysis in correct JSON matching this schema:
{json.dumps(FeedbackAnalysis.model_json_schema(), indent=2)}

Original Feedback:
"{text}"
"""
    messages = [
        {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
        {"role": "user", "content": repair_prompt}
    ]

    try:
        raw_response = run_completion(
            messages,
            json_format=True,
            disable_groq=disable_groq,
            disable_openai=disable_openai
        )
        analysis_data = clean_and_parse_json(raw_response)
        return {
            "analysis": analysis_data,
            "success": True,
            "validation_errors": None
        }
    except Exception as e:
        error_msg = f"Repair attempt failed: {str(e)}"
        logger.error(error_msg)
        return {
            "success": False,
            "validation_errors": errors + [error_msg],
            "retry_count": state.get("retry_count", 0) + 1
        }

def generate_draft_response(state: FeedbackState) -> Dict[str, Any]:
    """Node: Finalize draft email reply based on analysis."""
    logger.info("Entering generate_draft_response node")
    # This node just formats/finalizes the draft response.
    # The response was drafted by the LLM in the validation model,
    # but we can optionally polish it or just output the analysis.
    return {}

# --- Conditional Edges / Routing ---

def route_validation(state: FeedbackState) -> Literal["generate_draft_response", "repair_feedback", "END"]:
    """Conditional Edge: Routing decision based on node execution success."""
    if state.get("success"):
        return "generate_draft_response"
    
    # If failed and retry limit not exceeded, try to repair
    if state.get("retry_count", 0) < 2:
        return "repair_feedback"
    
    # Otherwise exit
    return "END"

# --- Building the State Graph ---

workflow = StateGraph(FeedbackState)

# Add Nodes
workflow.add_node("extract_feedback", extract_feedback)
workflow.add_node("repair_feedback", repair_feedback)
workflow.add_node("generate_draft_response", generate_draft_response)

# Set Entry Point
workflow.set_entry_point("extract_feedback")

# Set Conditional Edges
workflow.add_conditional_edges(
    "extract_feedback",
    route_validation,
    {
        "generate_draft_response": "generate_draft_response",
        "repair_feedback": "repair_feedback",
        "END": END
    }
)

workflow.add_conditional_edges(
    "repair_feedback",
    route_validation,
    {
        "generate_draft_response": "generate_draft_response",
        "repair_feedback": "repair_feedback",  # Will stop if max retries hit
        "END": END
    }
)

# Set Normal Edges
workflow.add_edge("generate_draft_response", END)

# Compile the graph
app_graph = workflow.compile()
