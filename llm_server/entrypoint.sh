#!/bin/sh
set -e

ollama serve &
OLLAMA_PID=$!

for attempt in $(seq 1 60); do
    if ollama list >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! ollama list | grep -q "^cardiology-llm"; then
    ollama create cardiology-llm -f /models/Modelfile
fi

wait "$OLLAMA_PID"