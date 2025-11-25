#!/bin/bash
# Setup script for Underwater AI Enhancement Project

echo "Setting up Underwater AI Enhancement Project..."

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Create necessary directories
mkdir -p data/paired/underwater
mkdir -p data/paired/gt
mkdir -p data/detection/images
mkdir -p data/metadata
mkdir -p outputs/checkpoints
mkdir -p outputs/logs
mkdir -p outputs/results
mkdir -p outputs/visualizations

echo "Setup complete! Activate environment with: source venv/bin/activate"