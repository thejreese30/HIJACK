import torch
import torch.nn as nn


class Permute(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


class ByteNetResidualBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()

        self.before_dilated_conv = nn.Sequential(
            nn.LayerNorm(128),
            nn.GELU(),
            Permute(1, 2),
            nn.Conv1d(in_channels=128, out_channels=64, kernel_size=1),
            Permute(1, 2),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.dilated_conv = nn.Sequential(
            Permute(1, 2),
            nn.Conv1d(
                in_channels=64,
                out_channels=64,
                kernel_size=5,
                dilation=dilation,
                padding=(2 * dilation),
            ),
            Permute(1, 2),
        )

        self.after_dilated_conv = nn.Sequential(
            nn.LayerNorm(64),
            nn.GELU(),
            Permute(1, 2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=1),
            Permute(1, 2),
        )

    def forward(self, x, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        out = self.before_dilated_conv(x)
        out = out * mask
        out = self.dilated_conv(out)
        out = self.after_dilated_conv(out)
        out = x + out
        out = out * mask
        return out


def get_powers_of_2_up_to_n(n):
    powers = []
    power = 1
    while power <= n:
        powers.append(power)
        power *= 2
    return powers


def get_dilation_rate_schedule(max_dilation_rate=128, num_dilation_repetitions=2):
    return get_powers_of_2_up_to_n(max_dilation_rate) * num_dilation_repetitions


class CARPProteinEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim=8,
        max_dilation_rate=128,
        num_dilation_repetitions=2,
        encoder_dropout=0.0,
    ):
        super().__init__()

        self.NUM_AMINO_ACIDS = 22  # number of different token types
        self.embedding_dim = embedding_dim
        self.output_dim = 128
        self.encoder_dropout = encoder_dropout
        self.dilations = get_dilation_rate_schedule(
            max_dilation_rate, num_dilation_repetitions
        )

        self.embedding_layers = nn.Sequential(
            nn.Embedding(
                num_embeddings=self.NUM_AMINO_ACIDS,
                embedding_dim=self.embedding_dim,
                padding_idx=0,
            ),
            nn.Linear(in_features=self.embedding_dim, out_features=self.output_dim),
        )

        self.bytenet_blocks = nn.ModuleList(
            ByteNetResidualBlock(dilation) for dilation in self.dilations
        )

        self.after_bytenet_blocks = nn.Sequential(
            nn.LayerNorm(self.output_dim), nn.Dropout(self.encoder_dropout)
        )

    def forward(self, x, attention_mask):
        out = self.embedding_layers(x)

        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        out = out * mask

        for block in self.bytenet_blocks:
            out = block(out, attention_mask)

        out = self.after_bytenet_blocks(out)
        out = out * mask

        return out
