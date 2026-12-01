
import json
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from graph.workflow import graph
from graph.state import CardioState


logger = logging.getLogger(__name__)


app = FastAPI(
    title="CardioAgent - Agent Orchestrator",
    description="LangGraph multi-agent cardiology workflow",
    version="1.0.0"
)


async def prepare_state(audio: UploadFile) -> CardioState:
    content = await audio.read()
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty",
        )
    return {
        "audio": {
            "filename": audio.filename or "",
            "content": content,
            "content_type": audio.content_type or "audio/wav",
        },
        "errors": [],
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
async def analyze(audio: UploadFile = File(...)):

    try:
        initial_state = await prepare_state(audio)
        result = await graph.ainvoke(initial_state)

        return {
            "status": "success",
            "result": result.get("final_answer"),
            "audio_findings": result.get("audio_findings"),
            "evidence_count": len(
                result.get("retrieved_context", [])
            )
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Agent analysis failed. Check service logs.",
        ) from exc


async def stream_workflow(initial_state: CardioState):

    result_sent = False
    workflow_failed = False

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

                if chunk.get("errors"):
                    workflow_failed = True

        if workflow_failed:
            yield sse_event(
                "done",
                {"status": "completed_with_errors"}
            )
        else:
            yield sse_event(
                "done",
                {"status": "completed"}
            )

    except Exception:
        logger.exception("Workflow streaming failed")

        yield sse_event(
            "error",
            {
                "status": "failed",
                "message": "Workflow execution failed. Check service logs."
            }
        )


@app.post("/analyze/stream")
@app.post("/analyze_pcg/stream")
async def analyze_stream(audio: UploadFile = File(...)):

    initial_state = await prepare_state(audio)

    return StreamingResponse(
        stream_workflow(initial_state),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
