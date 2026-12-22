import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .dataset import feature_path, list_videos, split_of
from .tvrnn import StandardRNN, TimeVaryingRNN

FILES = {"S1": "rnn_s1.pt", "S2": "rnn_s2.pt", "TV": "tvrnn.pt"}


def load_data():
    """Read the saved features of every video, grouped by split."""
    rows = {"train": [], "val": [], "test": []}
    for video, label in list_videos():
        path = feature_path(video)
        if path.exists():
            rows[split_of(video)].append((np.load(path), label))
    return rows


def to_tensors(rows, classes, mean, std):
    n = len(rows)
    x = np.zeros((n, config.MAX_STEPS, config.FEATURE_SIZE), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    for i, (feats, _) in enumerate(rows):
        feats = feats[:config.MAX_STEPS]
        x[i, :len(feats)] = (feats - mean) / std     # normalise
        lengths[i] = len(feats)
    y = np.array([classes.index(label) for _, label in rows])
    return torch.from_numpy(x), torch.from_numpy(y).long(), torch.from_numpy(lengths)


def loss_fn(logits, y, lengths, last_only):
    """last_only=True: only the last frame counts (RNN-S1).
    False: every real frame counts (RNN-S2 and TV-RNN)."""
    if last_only:
        return nn.functional.cross_entropy(logits[torch.arange(len(y)), lengths - 1], y)
    steps = nn.functional.cross_entropy(
        logits.transpose(1, 2), y[:, None].expand(-1, logits.size(1)), reduction="none")
    mask = torch.arange(logits.size(1))[None] < lengths[:, None]   # ignore padding
    return (steps * mask).sum() / mask.sum()


def grow_output(model, num_classes):
    """New behavior folder: add output units, keep the old ones."""
    def grow(fc):
        new = nn.Linear(fc.in_features, num_classes)
        with torch.no_grad():
            new.weight[:fc.out_features] = fc.weight
            new.bias[:fc.out_features] = fc.bias
        return new
    if hasattr(model, "fcs"):
        model.fcs = nn.ModuleList(grow(fc) for fc in model.fcs)
    else:
        model.fc = grow(model.fc)


def fit(model, parts, epochs, last_only, name, lr=1e-3, batch=32):
    loader = DataLoader(TensorDataset(*parts["train"]), batch_size=batch, shuffle=True)
    vx, vy, vl = parts["val"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = float("inf"), copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, lengths in loader:
            optimizer.zero_grad()
            loss_fn(model(x), y, lengths, last_only).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(vx)
            val_loss = loss_fn(logits, vy, vl, last_only).item()
            acc = (logits[torch.arange(len(vy)), vl - 1].argmax(1) == vy).float().mean().item()
        if val_loss < best:                       # keep the best epoch
            best, best_state = val_loss, copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or epoch == epochs:
            print(f"{name} epoch {epoch}/{epochs}  val_loss={val_loss:.3f}  val_acc={acc:.3f}")
    model.load_state_dict(best_state)
    return model


def build(kind, num_classes):
    if kind == "TV":
        return TimeVaryingRNN(config.FEATURE_SIZE, num_classes, config.HIDDEN,
                              config.WINDOW, config.MAX_STEPS)
    return StandardRNN(config.FEATURE_SIZE, num_classes, config.HIDDEN)


def main(epochs=100):
    torch.manual_seed(42)
    rows = load_data()
    for split, items in rows.items():
        if not items:
            raise SystemExit(f"No '{split}' videos. Add more videos and run prepare_data.")
    folders = sorted({label for items in rows.values() for _, label in items})

    saved = {k: torch.load(config.MODEL_DIR / f, weights_only=True)
             for k, f in FILES.items() if (config.MODEL_DIR / f).exists()}
    if len(saved) == 3:                           # continue from the saved model
        old = saved["TV"]
        classes = list(old["classes"]) + [c for c in folders if c not in old["classes"]]
        mean, std = old["mean"].numpy(), old["std"].numpy()
        print("Continuing from saved model. Classes:", classes)
    else:                                         # first training
        saved, classes = {}, folders
        train_feats = np.concatenate([f[:config.MAX_STEPS] for f, _ in rows["train"]])
        mean, std = train_feats.mean(0), train_feats.std(0) + 1e-6
        print("Training from scratch. Classes:", classes)

    parts = {s: to_tensors(items, classes, mean, std) for s, items in rows.items()}
    models = {}
    for kind in ("S1", "S2", "TV"):
        model = build(kind, len(saved[kind]["classes"]) if saved else len(classes))
        if saved:
            model.load_state_dict(saved[kind]["state"])
            grow_output(model, len(classes))
        elif kind == "TV":
            model.init_from(models["S1"])         # authors' strategy
        models[kind] = fit(model, parts, epochs, last_only=(kind == "S1"), name=kind,
                           lr=1e-4 if saved else 1e-3)

    config.MODEL_DIR.mkdir(exist_ok=True)
    for kind, model in models.items():
        torch.save({"classes": classes, "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std), "state": model.state_dict(),
                    "input_size": config.FEATURE_SIZE, "hidden": config.HIDDEN,
                    "window": config.WINDOW, "max_steps": config.MAX_STEPS,
                    "fps": config.FPS}, config.MODEL_DIR / FILES[kind])
    print("Saved models to", config.MODEL_DIR)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)