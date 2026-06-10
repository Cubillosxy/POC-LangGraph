from typing import List, Optional, TypedDict
from pydantic import BaseModel, Field

# 1. Structured Output from the LLM
class FeedbackAnalysis(BaseModel):
    sentiment: str = Field(
        description="The sentiment of the customer feedback (POSITIVE, NEGATIVE, or NEUTRAL)"
    )
    category: str = Field(
        description="The category of the feedback (Billing, Technical Support, Sales, or General)"
    )
    urgency: str = Field(
        description="Urgency level (HIGH, MEDIUM, or LOW)"
    )
    key_points: List[str] = Field(
        description="List of key points extracted from the feedback"
    )
    suggested_reply: str = Field(
        description="A polite and helpful draft email reply to send to the customer addressing their points"
    )

# 2. LangGraph State representation
class FeedbackState(TypedDict):
    # Input
    feedback_text: str
    disable_groq: Optional[bool]
    disable_openai: Optional[bool]
    
    # Internal variables / outputs
    analysis: Optional[dict]  # Holds validation output of FeedbackAnalysis if successful
    validation_errors: Optional[List[str]]
    retry_count: int
    success: bool

# 3. FastAPI Endpoint request/response models
class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        examples=["I ordered a subscription yesterday but cannot access the premium features. Please help!"]
    )
    disable_groq: bool = Field(
        default=False,
        description="Force bypass of Groq API to test cascading fallback logic"
    )
    disable_openai: bool = Field(
        default=False,
        description="Force bypass of OpenAI API to test cascading fallback logic"
    )

class AnalyzeResponse(BaseModel):
    success: bool
    sentiment: Optional[str] = None
    category: Optional[str] = None
    urgency: Optional[str] = None
    key_points: Optional[List[str]] = None
    suggested_reply: Optional[str] = None
    retry_count: int
    validation_errors: Optional[List[str]] = None
