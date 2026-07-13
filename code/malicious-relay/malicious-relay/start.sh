#!/bin/bash
# Quick start script for malicious relay simulation platform

set -e

PROJECT_DIR="./malicious-relay"
cd "$PROJECT_DIR"

echo "🔬 Malicious Relay Simulation Platform - Quick Start"
echo "=================================================="
echo ""

# Check if dependencies are installed
if ! python -c "import fastapi" 2>/dev/null; then
    echo "📦 Installing dependencies..."
    pip install -r requirements.txt
    echo "✅ Dependencies installed"
    echo ""
fi

# Run tests
echo "🧪 Running tests..."
python -m pytest unit_test/ -v --tb=short
echo ""

# Start services
echo "🚀 Starting services..."
echo ""
echo "Choose an option:"
echo "  1) Start FastAPI backend only"
echo "  2) Start Streamlit dashboard only"
echo "  3) Start Textual TUI only"
echo "  4) Run a quick experiment"
echo "  5) Exit"
echo ""
read -p "Enter choice [1-5]: " choice

case $choice in
    1)
        echo "Starting FastAPI backend on http://localhost:8000"
        uvicorn backend.app:app --reload --port 8000
        ;;
    2)
        echo "Starting Streamlit dashboard..."
        streamlit run dashboard/app.py
        ;;
    3)
        echo "Starting Textual TUI..."
        python tui/app.py
        ;;
    4)
        echo "Running OpenClaw experiment..."
        echo "Starting backend in background..."
        uvicorn backend.app:app --port 8000 &
        BACKEND_PID=$!
        sleep 3

        echo "Triggering experiment..."
        curl -X POST http://localhost:8000/api/simulate/experiment \
          -H "Content-Type: application/json" \
          -d '{"experiment": "openclaw", "strategy": "full", "ablation": "A0"}' \
          | python -m json.tool

        echo ""
        echo "Stopping backend..."
        kill $BACKEND_PID
        echo "✅ Experiment complete. Check reports/runs/ for results."
        ;;
    5)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac
