import cv2
from functools import lru_cache

import cv2
import numpy as np
import torch
from torchvision import models

from . import config


def read_frames(path, fps=config.FPS, max_steps=config.MAX_STEPS):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0   # frame rate of the video
    frames, index, next_time = [], 0, 0.0
    while len(frames) < max_steps:
        ok, frame = cap.read()
        if not ok:          # end of video
            break
        if index / src_fps >= next_time:   # time for the next sample?
            frames.append(frame)
            next_time += 1.0 / fps
        index += 1
    cap.release()
    return frames


# colour statistics of ImageNet, which ResNet was trained on
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

@lru_cache(maxsize=1)          # load the network only once
def get_backbone():
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()   # remove the 1000-class output layer
    return net.eval()


@torch.no_grad()               # no training here, so no gradients
def extract(frames):
    """List of frames -> array of shape (number of frames, 512)."""
    if not frames:
        return np.zeros((0, config.FEATURE_SIZE), dtype=np.float32)
    images = []
    for frame in frames:
        rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
        image = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        images.append(image.transpose(2, 0, 1))   # channels first
    batch = torch.from_numpy(np.stack(images))
    return get_backbone()(batch).numpy()