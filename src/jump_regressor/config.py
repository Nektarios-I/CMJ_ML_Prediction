from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
# A private copy of the original data, if present, wins over the synthetic sample.
DATA_CANDIDATES = [
    ROOT_DIR / "data" / "private" / "features_round.csv",
    ROOT_DIR / "data" / "sample" / "synthetic_features.csv",
]
MODELS_DIR = ROOT_DIR / "outputs" / "models"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

TARGET_COLUMN = "y"
START_FEATURE_INDEX = 3
RANDOM_STATE = 42
TEST_SIZE = 0.25
