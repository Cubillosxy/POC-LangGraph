import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

from app.schemas.state import AnalyzeRequest, AnalyzeResponse
from app.services.graph import app_graph

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Customer Feedback Analysis POC",
    description="A basic FastAPI and LangGraph system utilizing LiteLLM with cascading fallbacks.",
    version="1.0.0"
)

# Enable CORS for the POC frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local POC testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import os
from fastapi.responses import FileResponse

@app.get("/", tags=["UI"])
def read_root():
    """Serves the front-end dashboard UI."""
    # Resolve the path relative to the file's location
    html_path = os.path.join(os.path.dirname(__file__), "..", "front", "index.html")
    return FileResponse(html_path)

@app.get("/health", tags=["Health"])
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok"}

@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
async def analyze_feedback(payload: AnalyzeRequest):
    """
    Accepts feedback text, executes the LangGraph state machine,
    and returns a structured analysis plus response email.
    """
    logger.info(f"Received feedback analysis request (length={len(payload.text)} characters)")
    
    # Initialize the workflow state
    initial_state = {
        "feedback_text": payload.text,
        "disable_groq": payload.disable_groq,
        "disable_openai": payload.disable_openai,
        "analysis": None,
        "validation_errors": None,
        "retry_count": 0,
        "success": False
    }

    try:
        # Run the compiled LangGraph workflow asynchronously
        final_state = await app_graph.ainvoke(initial_state)
        
        success = final_state.get("success", False)
        analysis = final_state.get("analysis")

        if success and analysis:
            return AnalyzeResponse(
                success=True,
                sentiment=analysis.get("sentiment"),
                category=analysis.get("category"),
                urgency=analysis.get("urgency"),
                key_points=analysis.get("key_points"),
                suggested_reply=analysis.get("suggested_reply"),
                retry_count=final_state.get("retry_count", 0),
                validation_errors=final_state.get("validation_errors")
            )
        else:
            errors = final_state.get("validation_errors", [])
            logger.warning(f"Workflow finished without success. Errors: {errors}")
            return AnalyzeResponse(
                success=False,
                retry_count=final_state.get("retry_count", 0),
                validation_errors=errors if errors else ["Workflow terminated unexpectedly without success."]
            )

    except Exception as e:
        logger.error(f"Error executing LangGraph workflow: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"LangGraph workflow execution failed: {str(e)}"
        )
