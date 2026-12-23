import torch
import torch.nn as nn


class TemporalBeamMLP(nn.Module):

    def __init__(
        self,
        history_length=20,
        num_beams=64,
        num_horizons=3,
        hidden_dim=128,
    ):
        super().__init__()

        self.history_length = history_length
        self.num_beams = num_beams
        self.num_horizons = num_horizons

        input_dim = history_length * num_beams

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                num_horizons * num_beams,
            ),
        )

    def forward(self, x):
        batch_size, history, subcarriers, beams = x.shape

        if history != self.history_length:
            raise ValueError("Unexpected history dimension.")

        if beams != self.num_beams:
            raise ValueError("Unexpected beam dimension.")

        x = x.permute(0, 2, 1, 3).contiguous()

        x = x.reshape(
            batch_size,
            subcarriers,
            history * beams,
        )

        output = self.network(x)

        output = output.reshape(
            batch_size,
            subcarriers,
            self.num_horizons,
            self.num_beams,
        )

        return output