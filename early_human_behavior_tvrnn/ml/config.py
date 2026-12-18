from pathlib import Path


FPS = 5          # frames sampled per second
MAX_STEPS = 30   # 30 frames = 6 seconds
FEATURE_SIZE = 512

WINDOW = 5         # frames that share one set of weights
HIDDEN = 64        # hidden units, as in the paper

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "videos"
FEATURE_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "models"