# PCG Cardiac Audio Analysis

A simple web application that analyzes heart sound recordings (PCG) using several AI services.

Upload a `.wav` file from the web interface, and the system analyzes it through the API gateway, agent orchestrator, audio engine, knowledge retrieval service, and LLM.

## Requirements

- Docker
- Docker Compose
- Free disk space for Docker images and models

## Quick Start

From the project root, run:

```bash
docker compose up --build
```

Wait until the containers are running, then open:

**http://localhost:8000**

To stop the project:

```bash
docker compose down
```

## How to Use

1. Open **http://localhost:8000**.
2. Click **Sélectionner un fichier WAV**.
3. Choose a `.wav` heart sound recording.
4. Click **Analyser le fichier**.
5. Read the generated assessment and recommendations.

You can also click **Vérifier l'API** to check whether the gateway is available.

## Main Services

| Service | Address | Purpose |
|---|---|---|
| Web interface and API gateway | http://localhost:8000 | Uploads audio and displays results |
| Agent orchestrator | http://localhost:8002 | Coordinates the analysis workflow |
| Audio engine | http://localhost:8001 | Processes and analyzes heart sounds |
| Vector retrieval | http://localhost:8003 | Searches medical reference information |
| Qdrant database | http://localhost:6333 | Stores vectorized documents |
| Ollama / LLM | http://localhost:11434 | Generates the final cardiology response |
| MLflow UI | http://localhost:5000 | Shows audio model experiments and metrics |

## Health Checks

Open these URLs to check the services:

- Gateway: http://localhost:8000/health
- Orchestrator: http://localhost:8002/health
- Audio engine: http://localhost:8001/health
- Vector retrieval: http://localhost:8003/health

## Project Structure

```text
api_gateway/          Web interface and gateway API
audio_engine/         Heart sound preprocessing and inference
orchestrator/         Multi-agent workflow
vector_retrieval/     Medical document search
llm_server/           Local LLM configuration
llm_training/         LLM training data and notebook
tests/                Unit and integration tests
```

## Useful Docker Commands

Start in the background:

```bash
docker compose up --build -d
```

View container status:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs -f
```

View one service's logs:

```bash
docker compose logs -f orchestrator
```

## Run Tests

Install the Python dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Important Note

This project is a demonstration and research tool. Its analysis is not a medical diagnosis and must not replace advice from a qualified healthcare professional.
