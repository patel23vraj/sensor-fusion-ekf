#!/bin/bash

# Sensor Fusion EKF - Complete Setup and Run Script
# This script sets up the environment and runs the complete sensor fusion pipeline

set -e  # Exit on any error

echo "🚀 Sensor Fusion EKF - Setup and Run"
echo "======================================"

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

echo "📁 Working directory: $PROJECT_DIR"

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "🔧 Creating virtual environment..."
    python3 -m venv .venv
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    # Windows
    source .venv/Scripts/activate
else
    # macOS/Linux
    source .venv/bin/activate
fi

# Upgrade pip and install dependencies
echo "📦 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating output directories..."
mkdir -p data outputs/plots outputs/logs

# Run simulation and fusion
echo "🎯 Running sensor fusion simulation..."
echo "   Scenario: circular_turn"
echo "   Duration: 30 seconds"
echo "   Mode: 2D"
echo ""

python src/main.py \
    --mode simulate \
    --scenario circular_turn \
    --dim 2D \
    --duration 30 \
    --plot \
    --verbose

echo ""
echo "🧪 Running unit tests..."
python -m pytest src/tests -v

echo ""
echo "✅ RESULTS SUMMARY"
echo "=================="
echo "✓ Simulation completed successfully"
echo "✓ Sensor fusion completed successfully"
echo "✓ All tests passed"
echo ""
echo "📊 Output files:"
echo "   • Sensor data: data/"
echo "   • Fusion results: outputs/logs/"
echo "   • Plots: outputs/plots/"
echo ""
echo "🎉 Sensor Fusion EKF pipeline completed successfully!"
echo ""
echo "Next steps:"
echo "• View plots in outputs/plots/"
echo "• Check fusion results in outputs/logs/fusion_results.csv"
echo "• Modify parameters in src/params.py for different configurations"
echo "• Try different scenarios: constant_velocity, acceleration_burst"