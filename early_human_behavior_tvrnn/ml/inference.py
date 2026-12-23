import torch

from . import config
from .tvrnn import TimeVaryingRNN


class Predictor:
    def __init__(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = ckpt["classes"]
        self.fps = ckpt["fps"]
        self.max_steps = ckpt["max_steps"]
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.model = TimeVaryingRNN(ckpt["input_size"], len(self.classes), ckpt["hidden"],
                                    ckpt["window"], ckpt["max_steps"])
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, feats, threshold=0.6):
        """feats: array (frames, 512) of the part of the video seen so far."""
        x = (torch.as_tensor(feats)[:self.max_steps] - self.mean) / self.std
        probs = self.model(x[None].float())[0].softmax(-1)      # (frames, classes)
        labels = probs.argmax(1)
        final = probs[-1]
        best = int(final.argmax())

        # earliest frame from which the answer stays the same and confident
        early = None
        for t in range(len(probs) - 1, -1, -1):
            if int(labels[t]) != best or float(probs[t, best]) < threshold:
                break
            early = t

        top = final.argsort(descending=True)[:3].tolist()
        return {
            "label": self.classes[best],
            "confidence": round(float(final[best]) * 100, 1),
            "early_seconds": None if early is None else round((early + 1) / self.fps, 1),
            "observed_seconds": round(len(probs) / self.fps, 1),
            "top": [{"label": self.classes[i], "confidence": round(float(final[i]) * 100, 1)}
                    for i in top],
            "timeline": [{"seconds": round((t + 1) / self.fps, 1),
                          "label": self.classes[int(labels[t])],
                          "confidence": round(float(probs[t].max()) * 100, 1)}
                         for t in range(len(probs))],
        }


_cache = {}


def get_predictor():
    """Load the saved TV-RNN once; reload automatically after you retrain."""
    path = config.MODEL_DIR / "tvrnn.pt"
    if not path.exists():
        return None
    stamp = path.stat().st_mtime
    if "model" not in _cache or _cache["model"][0] != stamp:
        _cache["model"] = (stamp, Predictor(path))
    return _cache["model"][1]