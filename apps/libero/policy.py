"""LIBERO on the TrainerAI core.

Shared with battles: the decoder, the prompt format, the decision token and "score every legal
option". Swapped: the observation section and the dataset knowledge. ``core`` is their
``openvla.modeling_battle.BattlePolicy``; it is used as it is, and none of its code is changed.

The core picks from a list, so here it decides *what to try next* (see observation.options). The
arm movements themselves are continuous and come from a separate arm controller.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from apps.libero.observation import FIELDS
from core.embodied.knowledge import DatasetKnowledge, knowledge_for
from core.embodied.tokens import Token, TokenEncoder

IMAGE_TOKENS = 16  # the camera's patches are averaged down to this many


class LiberoPolicy(nn.Module):
    def __init__(self, core: nn.Module, knowledge: DatasetKnowledge | None = None,
                 image_width: int | None = None, freeze_core: bool = True):  # fmt: skip
        super().__init__()
        width = core.language_model.config.hidden_size
        self.core = core
        if freeze_core:  # battles then play exactly as before
            core.requires_grad_(False)
        self.encoder = TokenEncoder(width, FIELDS, knowledge or knowledge_for("libero"))
        self.image = nn.Linear(image_width, width) if image_width else None
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)

    def forward(self, instruction: str, observation: Sequence[Token], options: Sequence[Token],
                patches: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """One score per option. `patches`: camera features (n, image_width)."""
        lm = self.core.language_model
        embed = lm.get_input_embeddings()
        ids = self.core.processor.tokenizer(f"In: {instruction}\nOut:")["input_ids"]
        words = embed(torch.tensor(ids, device=embed.weight.device))
        seen = [self.encoder(observation)]
        if patches is not None:
            if self.image is None:
                raise ValueError("built without image_width, so it cannot take camera features")
            pooled = nn.functional.adaptive_avg_pool1d(patches.T[None], IMAGE_TOKENS)[0].T
            seen.append(self.image(pooled.to(self.image.weight)))
        # as in their forward: start token, what is observed, the prompt, then the decision token
        decision = self.core.decision_token.to(words)
        x = torch.cat([words[:1], *(s.to(words) for s in seen), words[1:], decision])
        room = lm.config.max_position_embeddings
        if len(x) > room:
            raise ValueError(f"{len(x)} tokens do not fit the core's {room}")
        out = lm(inputs_embeds=x[None], use_cache=False, return_dict=True)
        hidden = out.last_hidden_state[0, -1]
        q, k = self.query(hidden.to(self.query.weight)), self.key(self.encoder(options))
        return k @ q / math.sqrt(len(q))
