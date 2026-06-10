import litellm
import logging
from typing import List, Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)

# Configure LangSmith tracing globally in LiteLLM if active
if settings.langchain_tracing_v2 and settings.langchain_tracing_v2.lower() == "true":
    try:
        litellm.success_callback = ["langsmith"]
        logger.info("LiteLLM LangSmith success callback registered.")
    except Exception as e:
        logger.warning(f"Failed to register LangSmith callback: {e}")

def get_model_pipeline(disable_groq: bool = False, disable_openai: bool = False) -> List[Dict[str, Any]]:
    """
    Returns the ordered list of LLM attempts with their respective providers,
    model names, api_bases, and api_keys, filtered by bypass flags.
    """
    attempts = []

    # 1. Groq (Primary Model)
    if settings.groq_api_key and not disable_groq:
        attempts.append({
            "name": "Groq",
            # We prefix with 'openai/' to instruct LiteLLM to use standard OpenAI-compatible completions
            "model": f"openai/{settings.groq_default_model}",
            "api_base": settings.groq_api_url,
            "api_key": settings.groq_api_key,
        })

    # 2. OpenAI (Fallback 1)
    if settings.openai_api_key and not disable_openai:
        attempts.append({
            "name": "OpenAI",
            "model": settings.openai_default_model,
            "api_key": settings.openai_api_key,
        })

    # 3. Regolo.ai (Fallback 2)
    if settings.regolo_api_key:
        attempts.append({
            "name": "Regolo.ai",
            "model": f"openai/{settings.regolo_default_model}",
            "api_base": settings.regolo_api_url,
            "api_key": settings.regolo_api_key,
        })

    return attempts

def run_completion(
    messages: List[Dict[str, str]],
    json_format: bool = False,
    disable_groq: bool = False,
    disable_openai: bool = False
) -> str:
    """
    Executes a chat completion attempting models in sequence.
    If a model call fails (e.g. rate limit, auth error, API down),
    it logs the failure and falls back to the next model in the pipeline.
    """
    pipeline = get_model_pipeline(disable_groq=disable_groq, disable_openai=disable_openai)
    if not pipeline:
        raise ValueError("No models or API keys are configured (or all were disabled).")

    last_exception = None
    for idx, attempt in enumerate(pipeline):
        try:
            logger.info(f"Attempting completion using {attempt['name']} ({attempt['model']})...")
            
            # Setup tags for LangSmith
            tags = ["poc-langgraph", f"provider-{attempt['name'].lower()}"]
            if idx > 0:
                tags.append("fallback-triggered")
                tags.append(f"fallback-depth-{idx}")

            metadata = {
                "project_name": settings.langchain_project,
                "run_name": f"feedback-analysis-{attempt['name'].lower()}",
                "tags": tags,
                "metadata": {
                    "disable_groq": disable_groq,
                    "disable_openai": disable_openai,
                    "provider": attempt["name"],
                    "model": attempt["model"],
                    "attempt_index": idx
                }
            }

            kwargs = {
                "model": attempt["model"],
                "messages": messages,
                "api_key": attempt["api_key"],
                "timeout": 10.0, # Avoid getting stuck on slow APIs
                "metadata": metadata
            }
            if "api_base" in attempt:
                kwargs["api_base"] = attempt["api_base"]
            if json_format:
                # Direct JSON response format enforcement if supported
                kwargs["response_format"] = {"type": "json_object"}

            response = litellm.completion(**kwargs)
            content = response.choices[0].message.content
            logger.info(f"Successfully received response from {attempt['name']}.")
            return content
        except Exception as e:
            logger.error(f"{attempt['name']} execution failed: {e}")
            last_exception = e
            continue

    raise last_exception or RuntimeError("All LLM providers in the fallback list failed.")
