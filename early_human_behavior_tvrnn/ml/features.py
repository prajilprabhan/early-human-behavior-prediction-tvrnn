import cv2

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