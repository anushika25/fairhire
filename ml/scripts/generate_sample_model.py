"""
scripts/generate_sample_model.py
=================================
Generates a sample trained bias detection model for demo / testing.
Saves to: models/bias_detector_v1.pkl

Run
---
python scripts/generate_sample_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Re-use the full training data from the training script
from scripts.train_bias_model import TRAINING_DATA, main

if __name__ == "__main__":
    print("Generating sample bias detection model...")
    main()
    print("Done. Model saved to models/bias_detector_v1.pkl")