#!/bin/bash
# Setup script untuk install semua dependencies

echo "🔧 Installing BLIP-2 Training Dependencies..."
echo "=============================================="
echo

# Install PyTorch (CPU version - jika punya GPU, gunakan versi CUDA)
echo "📦 Installing PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install Transformers dan dependencies
echo "📦 Installing Transformers..."
pip install transformers accelerate

# Install data processing libraries
echo "📦 Installing data processing libraries..."
pip install pillow numpy

# Install evaluation libraries
echo "📦 Installing evaluation libraries..."
pip install scikit-learn matplotlib seaborn

# Install utilities
echo "📦 Installing utilities..."
pip install tqdm

echo
echo "✅ Installation completed!"
echo
echo "To verify installation, run:"
echo "  python quick_start.py"
