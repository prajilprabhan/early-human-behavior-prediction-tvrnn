import torch
from torch import nn


class StandardRNN(nn.Module):
    """Baseline: one set of weights for all time steps."""

    def __init__(self, input_size, num_classes, hidden=64):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):            # x: (videos, time, features)
        h, _ = self.rnn(x)
        return self.fc(h)            # (videos, time, classes)
