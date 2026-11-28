import logging

from services.rag_service import retrieve_esc_context

logger = logging.getLogger(__name__)


async def knowledge_agent(state):

    findings = state.get("audio_findings", {})
    prediction = findings.get("prediction")

    if not prediction:
        raise ValueError("Missing audio prediction.")

    class_scores = findings.get("class_scores", {})

    query = f"""
    Heart sound classification result: {prediction}.

    Model class scores: {class_scores}.

    Find relevant information about:
    - Interpretation of this heart sound.
    - Possible clinical significance.
    - Relevant ESC cardiology recommendations.
    - Appropriate clinical evaluation.
    """

    context = await retrieve_esc_context(
        query=query,
        top_k=5,
        min_score=0.30,
    )

    logger.info("Retrieved %d ESC passages", len(context))

    return {
        "retrieved_context": context
    }