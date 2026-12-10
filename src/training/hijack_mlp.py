import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    def __init__(self, embedding_dim=32, output_dim=10, window_size=15, encoder_dropout=0.0):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.window_size = window_size
        self.padding = self.get_padding_on_each_side(self.window_size)
        self.encoder_dropout = encoder_dropout
        self.NUM_AMINO_ACIDS = 22 # number of different token types

        self.embedding_layer = nn.Embedding(
            num_embeddings=self.NUM_AMINO_ACIDS,
            embedding_dim=self.embedding_dim,
            padding_idx=0
        )

        self.mlp = nn.Sequential(
            nn.Linear(in_features=(window_size * embedding_dim), out_features=20),
            nn.ReLU(),
            nn.Linear(in_features=20, out_features=self.output_dim),
            nn.ReLU()
        )

        self.dropout = nn.Dropout(p=self.encoder_dropout)

    def forward(self, x, attention_mask):
        embeddings = self.embedding_layer(x)

        mask = attention_mask.unsqueeze(-1).to(embeddings.dtype)
        masked_embeddings = embeddings * mask

        padded_embeddings = F.pad(masked_embeddings, (0, 0, self.padding, self.padding, 0, 0))

        sliding_windows = padded_embeddings.unfold(dimension=1, size=self.window_size, step=1)

        out = sliding_windows.transpose(2, 3)

        out = out.flatten(start_dim=-2)

        out = self.mlp(out)

        out = self.dropout(out)
        out = out * mask

        return out

    @torch.no_grad()
    def get_padding_on_each_side(self, window_size):
        return round((window_size - 1) / 2)