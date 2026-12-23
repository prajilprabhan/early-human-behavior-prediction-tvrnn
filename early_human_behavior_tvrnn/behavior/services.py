from ml import config
from ml.features import extract, read_frames
from ml.inference import get_predictor


def predict_video(path, observe_seconds):
    """Predict from only the first `observe_seconds` of the video."""
    predictor = get_predictor()
    if predictor is None:
        raise ValueError("No trained model found. Run: python -m ml.train 100")
    frames = read_frames(path)
    if not frames:
        raise ValueError("This video could not be read.")
    frames = frames[:observe_seconds * config.FPS]     # keep only the early part
    return predictor.predict(extract(frames))