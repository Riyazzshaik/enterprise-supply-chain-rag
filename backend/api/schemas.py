from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator
from backend.config import settings


class ChatMessage(BaseModel):
    user: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_HISTORY_MESSAGE_LENGTH,
        description="User question or statement"
    )
    assistant: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_HISTORY_MESSAGE_LENGTH,
        description="Assistant response"
    )

    @validator("user", "assistant", pre=True)
    def sanitize_strings(cls, v):
        if v is None:
            raise ValueError("Message field cannot be null")
        v_str = str(v).strip()
        if not v_str:
            raise ValueError("Message field cannot be blank or whitespace-only")
        return v_str


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_QUESTION_LENGTH,
        description="The user query regarding supply chain documents"
    )
    history: Optional[List[ChatMessage]] = Field(
        default=[],
        description="Optional conversation history for contextualization"
    )

    @validator("question", pre=True)
    def validate_question(cls, v):
        if v is None:
            raise ValueError("Question cannot be null")
        v_str = str(v).strip()
        if not v_str:
            raise ValueError("Question cannot be blank or whitespace-only")
        return v_str

    @validator("history")
    def validate_history_length(cls, v):
        if v and len(v) > settings.MAX_HISTORY_TURNS:
            # Enforce max history turns
            return v[-settings.MAX_HISTORY_TURNS:]
        return v


class CitationItem(BaseModel):
    source: str = Field(..., description="Source document PDF filename")
    page: Any = Field(..., description="Document page number")
    chunk: Any = Field(..., description="Document chunk identifier")
    score: float = Field(..., description="Relevance score of chunk")
    query: Optional[str] = Field(default="", description="Query used for retrieval")


class CitationValidation(BaseModel):
    valid: bool = Field(..., description="Whether cited sources are verified in retrieved context")
    total_sources: int = Field(..., description="Total retrieved source candidates count")
    matched_sources: List[str] = Field(default=[], description="List of matched document filenames")
    grounded_ratio: float = Field(..., description="Ratio of citations supported by context")


class LatencyInfo(BaseModel):
    contextualization_ms: Optional[float] = Field(default=0.0, description="Contextualization latency in ms")
    retrieval_ms: float = Field(..., description="Retrieval and vector search time in milliseconds")
    reranking_ms: Optional[float] = Field(default=0.0, description="Reranking time in ms")
    generation_ms: Optional[float] = Field(default=0.0, description="LLM generation time in ms")
    citation_validation_ms: Optional[float] = Field(default=0.0, description="Citation validation time in ms")
    api_ms: float = Field(..., description="API wrapper processing time in milliseconds")
    total_ms: float = Field(..., description="End-to-end total request latency in milliseconds")


class QueryResponse(BaseModel):
    question: str = Field(..., description="Original user question")
    contextual_queries: List[str] = Field(..., description="Targeted retrieval queries generated")
    answer: str = Field(..., description="Grounded answer text")
    sources: List[CitationItem] = Field(..., description="Source and page citations")
    citation_validation: CitationValidation = Field(..., description="Citation verification metadata")
    latency: LatencyInfo = Field(..., description="Detailed latency breakdown")
    generation_provider: Optional[str] = Field(default="openai", description="Active generation provider")
    model: Optional[str] = Field(default="gpt-4o-mini", description="Generation model name")


class HealthResponse(BaseModel):
    status: str = Field(..., description="System health status")
    version: str = Field(..., description="API version")
    chroma_status: str = Field(..., description="ChromaDB vector store connection status")
    total_chunks: int = Field(..., description="Number of indexed document chunks")
    embedding_model: str = Field(..., description="Active embedding model")
    generation_provider: Optional[str] = Field(default="openai", description="Active generation provider")
    generation_model: Optional[str] = Field(default="gpt-4o-mini", description="Active generation model")
