#!/bin/sh
set -e

ollama serve &
OLLAMA_PID=$!

if ! ollama list | grep -q "^cardiology-llm"; then
    ollama create cardiology-llm -f /models/Modelfile
fi

wait "$OLLAMA_PID"