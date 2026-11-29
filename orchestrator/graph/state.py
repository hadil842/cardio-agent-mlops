
from typing import TypedDict, List, Dict, Any


class CardioState(TypedDict, total=False):

    # Input received from Audio Engine Service
    audio_result: Dict[str, Any]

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
