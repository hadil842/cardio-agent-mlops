#!/bin/sh
ollama serve &
sleep 5
ollama create qwen-agent -f /Modelfile
wait