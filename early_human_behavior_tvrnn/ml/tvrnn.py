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


class TimeVaryingRNN(nn.Module):
    """A different RNN and output layer for each time window."""

    def __init__(self, input_size, num_classes, hidden=64, window=5, max_steps=30):
        super().__init__()
        self.window = window
        self.num_windows = -(-max_steps // window)   # round up: 30 / 5 = 6
        self.rnns = nn.ModuleList(
            nn.RNN(input_size, hidden, batch_first=True) for _ in range(self.num_windows))
        self.fcs = nn.ModuleList(
            nn.Linear(hidden, num_classes) for _ in range(self.num_windows))

    def init_from(self, standard):
        """Start every window with the weights of a trained standard RNN."""
        for rnn, fc in zip(self.rnns, self.fcs):
            rnn.load_state_dict(standard.rnn.state_dict())
            fc.load_state_dict(standard.fc.state_dict())

    def forward(self, x):
        h, outputs = None, []
        for k, start in enumerate(range(0, x.size(1), self.window)):
            out, h = self.rnns[k](x[:, start:start + self.window], h)  # h carries over
            outputs.append(self.fcs[k](out))
        return torch.cat(outputs, dim=1)