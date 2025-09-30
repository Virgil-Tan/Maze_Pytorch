#!/bin/bash

echo "🚀 Installing PyTorch Maze Environment with GPU Support"
echo "======================================================"

# Check if NVIDIA GPU is available
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo "⚠️  NVIDIA GPU not detected, will install CPU version"
fi

echo ""
echo "📦 Installing dependencies..."

# Install PyTorch with CUDA support (for RTX 4090)
echo "🔥 Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install basic dependencies
echo "📦 Installing other dependencies..."
pip install numpy gymnasium matplotlib tqdm

echo ""
echo "🧪 Testing installation..."
python3 check_gpu.py

echo ""
echo "✅ Installation completed!"
echo ""
echo "🚀 To start GPU training, run:"
echo "   python3 train.py"
echo "   or"
echo "   ./run_gpu_training.sh"
