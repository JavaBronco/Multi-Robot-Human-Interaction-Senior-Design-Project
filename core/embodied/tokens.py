"""Turns a domain's observation into input vectors for the shared model, at any model width.

A domain lists ``Token``s (what it sees and remembers). ``TokenEncoder`` gives each one a vector and
adds the dataset knowledge about its subject. The knowledge layers start at zero, as TrainerAI's do,
so adding a group leaves the model's answers unchanged until it is trained.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from zlib import crc32

import torch
from torch import nn

from core.embodied.knowledge import DatasetKnowledge

BUCKETS = 2048  # word hashes, so new objects or datasets need no new vocabulary


@dataclass(frozen=True)
class Token:
    kind: str
    subject: str = ""
    numbers: Mapping[str, float] = field(default_factory=dict)  # scaled to about -1..1


class TokenEncoder(nn.Module):
    def __init__(
        self, width: int, fields: Sequence[str], knowledge: DatasetKnowledge | None = None
    ):
        super().__init__()
        self.fields = {name: i for i, name in enumerate(fields)}
        self.knowledge = knowledge or DatasetKnowledge()
        self.words = nn.EmbeddingBag(BUCKETS, 32, mode="mean")
        self.kinds = nn.Embedding(BUCKETS, 32)
        self.project = nn.Sequential(
            nn.Linear(64 + 2 * len(self.fields), 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, width),
        )
        self.facts = nn.ModuleDict()
        for g in self.knowledge.groups:
            layer = nn.Linear(len(g.fields) + 1, width, bias=False)
            nn.init.zeros_(layer.weight)
            self.facts["group_" + g.name] = layer

    def forward(self, tokens: Sequence[Token]) -> torch.Tensor:
        """One vector per token, in order: (len(tokens), width)."""
        weight = self.kinds.weight
        if not tokens:
            return weight.new_zeros(0, self.project[-1].out_features)
        numbers = torch.zeros(len(tokens), 2 * len(self.fields))
        ids, starts = [], []
        for row, t in enumerate(tokens):
            starts.append(len(ids))
            ids += [crc32(w.encode()) % BUCKETS for w in t.subject.split()]
            for name, value in t.numbers.items():
                i = 2 * self.fields[name]  # an undeclared field is an error, not silently dropped
                numbers[row, i], numbers[row, i + 1] = float(value), 1.0
        on = {"device": weight.device}
        words = self.words(torch.tensor(ids, dtype=torch.long, **on), torch.tensor(starts, **on))
        kinds = self.kinds(torch.tensor([crc32(t.kind.encode()) % BUCKETS for t in tokens], **on))
        out = self.project(torch.cat([words, kinds, numbers.to(weight)], -1))
        for g in self.knowledge.groups:
            facts = [g.vector(t.subject) if t.kind == g.kind else [0.0] * (len(g.fields) + 1)
                     for t in tokens]  # fmt: skip
            out = out + self.facts["group_" + g.name](weight.new_tensor(facts))
        return out
