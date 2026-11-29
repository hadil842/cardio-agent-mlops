
import os
import json
import httpx

from langgraph.config import get_stream_writer

from schemas.output import CardioOutput


OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://llm-server:11434"
)

MODEL_NAME = os.getenv(
    "OLLAMA_MODEL", "cardiology-llm"
)


async def reasoning_agent(state):

    print("[ReasoningLLM-Agent] Starting reasoning...")

    findings = state.get("audio_findings", {})
    context = state.get("retrieved_context", [])

    if not context:
        return {
            "final_answer": CardioOutput(
                status="insufficient_evidence",
                assessment=(
                    "No sufficiently relevant medical evidence was "
                    "retrieved to support a cardiology assessment."
                ),
                audio_findings=(
                    f"Audio model prediction: "
                    f"{findings.get('prediction', 'unknown')}"
                ),
                recommendations=[
                    "Clinical evaluation by a qualified healthcare professional.",
                    "Use this result as screening information, not as a diagnosis.",
                ],
                evidence=[],
                limitations=[
                    "Supporting medical passages were unavailable.",
                ],
            ).model_dump(),
        }

    # Prepare medical evidence
    evidence_text = "\n\n".join(
        [
            f"Source: {item['source']}\n"
            f"Page: {item.get('page')}\n"
            f"Content: {item['text']}"
            for item in context
            if item.get("text")
        ]
    )

    if not evidence_text:
        evidence_text = "No supporting medical passages were retrieved."

    system_prompt = """
You are a medical reasoning assistant specialized in
cardiology and phonocardiogram (PCG) analysis.

Your task is to analyze the provided audio classification
findings using the retrieved medical evidence.

RULES:
1. Do not invent medical facts or evidence.
2. Distinguish model predictions from confirmed diagnoses.
3. Never claim that a heart condition is confirmed solely
   from a PCG classification.
4. If supporting evidence is insufficient, state this clearly.
5. Provide traceable sources when available.
6. Return only valid JSON matching the provided schema.
7. If no evidence is retrieved, use status
   "insufficient_evidence".
"""

    user_prompt = f"""
AUDIO FINDINGS:
{json.dumps(findings, ensure_ascii=False)}

RETRIEVED MEDICAL CONTEXT:
{evidence_text}

Produce a structured cardiology assessment.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    # Enable LangGraph custom streaming
    writer = get_stream_writer()

    writer({
        "type": "progress",
        "agent": "ReasoningLLM-Agent",
        "message": "Generating medical assessment..."
    })

    generated_text = ""

    # Ask Ollama to generate structured JSON
    try:
        async with httpx.AsyncClient(timeout=300) as client:

            async with client.stream(
                "POST",
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "format": CardioOutput.model_json_schema(),
                    "stream": True,
                    "options": {
                        "temperature": 0.1
                    }
                }
            ) as response:

                response.raise_for_status()

                async for line in response.aiter_lines():

                    if not line:
                        continue

                    chunk = json.loads(line)

                    token = (
                        chunk.get("message", {}).get("content", "")
                    )

                    if token:

                        generated_text += token

                        # Send token to SSE stream
                        writer({
                            "type": "token",
                            "content": token,
                            "agent": "ReasoningLLM-Agent"
                        })

                    if chunk.get("error"):
                        raise RuntimeError(chunk["error"])
    except (httpx.RequestError, httpx.HTTPStatusError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"[ReasoningLLM-Agent] Reasoning unavailable: {exc}")
        return {
            "final_answer": CardioOutput(
                status="insufficient_evidence",
                assessment=(
                    "The retrieved evidence could not be synthesized "
                    "because the reasoning service is unavailable."
                ),
                audio_findings=(
                    f"Audio model prediction: "
                    f"{findings.get('prediction', 'unknown')}"
                ),
                recommendations=[
                    "Clinical evaluation by a qualified healthcare professional.",
                    "Use this result as screening information, not as a diagnosis.",
                ],
                evidence=[],
                limitations=[
                    "The reasoning service was unavailable.",
                    "The audio classification is not a confirmed diagnosis.",
                ],
            ).model_dump(),
            "errors": [
                "Reasoning service is unavailable or returned an invalid response."
            ],
        }

    if not generated_text.strip():
        raise ValueError("The LLM returned an empty response")

    # Validate the generated JSON
    try:
        validated_output = CardioOutput.model_validate_json(
            generated_text
        )
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"[ReasoningLLM-Agent] Invalid structured output: {exc}")
        return {
            "final_answer": CardioOutput(
                status="insufficient_evidence",
                assessment=(
                    "The reasoning service returned an invalid structured "
                    "assessment, so no clinical conclusion was produced."
                ),
                audio_findings=(
                    f"Audio model prediction: "
                    f"{findings.get('prediction', 'unknown')}"
                ),
                recommendations=[
                    "Clinical evaluation by a qualified healthcare professional.",
                    "Use this result as screening information, not as a diagnosis.",
                ],
                evidence=[],
                limitations=[
                    "The reasoning response could not be validated.",
                    "The audio classification is not a confirmed diagnosis.",
                ],
            ).model_dump(),
            "errors": [
                "Reasoning service returned invalid structured output."
            ],
        }

    final_answer = validated_output.model_dump()

    print("[ReasoningLLM-Agent] Output validated successfully")

    return {
        "final_answer": final_answer
    }
