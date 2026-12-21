from collections import Counter

import numpy as np

from .dataset import feature_path, list_videos, split_of
from .features import extract, read_frames


def main():
    counts, new = Counter(), 0
    for video, label in list_videos():
        target = feature_path(video)
        if not target.exists():               # only process new videos
            frames = read_frames(video)
            if not frames:
                print("Cannot read:", video)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, extract(frames))
            new += 1
        counts[label, split_of(video)] += 1

    print("New videos processed:", new)
    for (label, split), n in sorted(counts.items()):
        print(f"{label:20s}{split:6s}{n}")


if __name__ == "__main__":
    main()