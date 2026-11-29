
from typing import TypedDict, List, Dict, Any


class AudioInput(TypedDict):
    filename: str
    content: bytes
    content_type: str


class CardioState(TypedDict, total=False):

    # Input received from API Gateway (Audio file)
    audio: AudioInput

    # Output from AudioAgent
    audio_findings: Dict[str, Any]

    # Input received from Retrieval Service
    retrieved_result:List[Dict[str, Any]]
    
    # Output from KnowledgeRAG-Agent
    retrieved_context: List[Dict[str, Any]]

    # Output from ReasoningLLM-Agent
    final_answer: Dict[str, Any]

    # Errors encountered during execution
    errors: List[str]
