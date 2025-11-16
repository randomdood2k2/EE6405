#!/bin/bash
# Convenience script to run the Flask backend

# Activate conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ee6405

# Run the Flask app
python app.py

