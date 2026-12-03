#!/bin/bash

# REBUILT VisionOS Master Launch Script (v4.0 - Ultra Stable)
# Run from anywhere: paths are relative to this script's repository.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # runtime/
REPO_ROOT="$(dirname "$PROJECT_ROOT")"
APP_DIR="$REPO_ROOT/serving/quality_app"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "Stopping existing services..."
pkill -9 -f "native_ai_service|server.js|smart_conveyor" || true
sleep 2

echo "Starting AI Service (daemon mode)..."
cd "$PROJECT_ROOT"
# -u for unbuffered logs
nohup "$PYTHON_BIN" -u "$PROJECT_ROOT/native_ai_service.py" > "ai_service.log" 2>&1 &
AI_PID=$!
disown $AI_PID

echo "Starting Backend (daemon mode)..."
cd "$APP_DIR"
export NODE_OPTIONS="--no-warnings"
export NODE_ENV="production"
nohup npm run dev > "backend.log" 2>&1 &
BACKEND_PID=$!
disown $BACKEND_PID

echo "Starting Conveyor (daemon mode)..."
cd "$PROJECT_ROOT"
nohup "$PYTHON_BIN" -u "$PROJECT_ROOT/smart_conveyor.py" > "conveyor.log" 2>&1 &
CONVEYOR_PID=$!
disown $CONVEYOR_PID

echo "Initialization wait (15s)..."
for i in {1..15}; do echo -n "."; sleep 1; done
echo ""

if ps -p $AI_PID > /dev/null; then
   echo "[SUCCESS] VisionOS ACTIVE."
else
   echo "[ERROR] AI Service failed. Check ai_service.log"
   cat ai_service.log | tail -n 20
fi
