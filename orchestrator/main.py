
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from graph.workflow import graph


app = FastAPI(
    title="CardioAgent - Agent Orchestrator",
    description="LangGraph multi-agent cardiology workflow",
    version="1.0.0"
)


def prepare_state(payload: dict):

    # Accept either a nested Audio Engine result
    # or the direct Audio Engine response.
    audio_result = (
        payload.get("audio_result")
        or payload.get("audio_engine")
        or payload
    )

    return {
        "audio_result": audio_result,
        "audio_findings": {},
        "retrieved_result": [],
        "retrieved_context": [],
        "final_answer": {},
        "errors": []
    }


def sse_event(event_name: str, data: dict):

    return (
        f"event: {event_name}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


@app.get("/health")
async def health():

    return {
        "service": "agent-orchestrator",
        "status": "healthy"
    }


@app.post("/analyze")
async def analyze(payload: dict):

    try:

        initial_state = prepare_state(payload)
        print("Initial State:", initial_state)
        result = await graph.ainvoke(initial_state)

        return {
            "status": "success",
            "result": result.get("final_answer"),
            "audio_findings": result.get("audio_findings"),
            "evidence_count": len(
                result.get("retrieved_context", [])
            )
        }
    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


async def stream_workflow(initial_state: dict):

    result_sent = False

    try:

        async for mode, chunk in graph.astream(
            initial_state,
            stream_mode=["custom", "values"]
        ):

            # Agent progress and generated tokens
            if mode == "custom":

                event_type = chunk.get(
                    "type", "message"
                )

                yield sse_event(
                    event_type,
                    chunk
                )

            # Capture the completed workflow result
            elif mode == "values":

                final_answer = chunk.get("final_answer")

                if final_answer and not result_sent:

                    result_sent = True

                    yield sse_event(
                        "result",
                        final_answer
                    )

        yield sse_event(
            "done",
            {"status": "completed"}
        )

    except Exception as e:

        yield sse_event(
            "error",
            {
                "status": "failed",
                "message": str(e)
            }
        )


@app.post("/analyze/stream")
@app.post("/analyze_pcg/stream")
async def analyze_stream(payload: dict):

    initial_state = prepare_state(payload)

    return StreamingResponse(
        stream_workflow(initial_state),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
