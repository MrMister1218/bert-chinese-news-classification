"""
Configuration for BERT Chinese News Classification.
"""
from pathlib import Path


class Config:
    # Project paths
    MODEL_PATH = Path(__file__).parent / "models" / "bert-base-chinese"
    OUTPUT_DIR = Path(__file__).parent / "outputs"
    DATA_DIR = Path(__file__).parent / "data"
    BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pt"

    # Model hyperparameters
    MAX_LENGTH = 64
    NUM_CLASSES = 10

    # Training hyperparameters
    BATCH_SIZE = 64
    LEARNING_RATE = 2e-5
    EPOCHS = 5
    WEIGHT_DECAY = 0.01

    # Early stopping
    PATIENCE = 2

    # Random seed for reproducibility
    SEED = 42
