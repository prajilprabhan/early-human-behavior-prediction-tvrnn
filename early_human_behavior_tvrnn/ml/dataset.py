import hashlib
import re

from . import config

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def list_videos():
    """Return (path, label) pairs. The label is the folder name."""
    return [(path, path.parent.name)
            for path in sorted(config.VIDEO_DIR.glob("*/*"))
            if path.suffix.lower() in VIDEO_TYPES]


def split_of(path):
    """About 70% train, 10% val, 20% test, fixed by the file name."""
    name = re.sub(r"_c\d+$", "", path.stem)   # clips of one recording stay together
    key = f"{path.parent.name}/{name}"
    number = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10
    if number < 2:
        return "test"
    return "val" if number == 2 else "train"


def feature_path(video):
    return config.FEATURE_DIR / video.parent.name / (video.name + ".npy")