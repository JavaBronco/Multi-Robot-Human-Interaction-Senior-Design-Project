"""poke-env players that connect the Pokémon simulator to the shared interfaces.

* ``PolicyPlayer``: any ``AgentPolicy`` plays. At every decision prompt it builds the snapshot,
  the battle-screen image and the action log, asks the policy for an action, and sends the
  matching Showdown order. Turn-based, so the policy can take as long as it needs.
* ``RecordingNPCAgent``: the Pokémon team's cartridge NPC AI plays unchanged, and each of its
  decisions is written as a ``DecisionRecord`` (the expert data for the joint model).

Both are created as subclasses bound to a policy / sink, because the simulator's ``BattleRunner``
instantiates players from a class registry.
"""

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from apps.pokemon_battle import N_ACTIONS
from apps.pokemon_battle.action_log import battle_observation
from apps.pokemon_battle.memory import worth_trying
from apps.pokemon_battle.render import BattleRenderer
from apps.pokemon_battle.sim_path import use_sim
from apps.pokemon_battle.snapshot import action_to_order, legal_mask, order_to_action, snapshot
from core.embodied.agent_policy import AgentPolicy, check_decision
from core.embodied.context import EpisodeContext
from core.embodied.records import RecordWriter, make_record

use_sim()
from agents.npc_agent import NPCAgent  # noqa: E402  (Poke-Battle-Sim)
from poke_env import Player  # noqa: E402


@dataclass
class DecisionStats:
    decisions: int = 0
    illegal_attempts: int = 0
    clamped: int = 0
    fallback: int = 0  # prompts with no mappable legal action (e.g. forced Struggle/recharge)
    latency_ms: list[float] = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)  # what each choice led to (memory's view)
    removed: int = 0  # options the memory left out


class PolicyPlayer(Player):
    """Lets an ``AgentPolicy`` battle. Bind one with ``PolicyPlayer.bound(policy, ...)``."""

    policy: AgentPolicy
    renderer: BattleRenderer | None
    stats: DecisionStats
    use_memory: bool = False

    @classmethod
    def bound(
        cls,
        policy: AgentPolicy,
        use_image: bool = True,
        image_size: int = 224,
        use_memory: bool = False,
    ):
        return type(
            f"PolicyPlayer_{policy.name}",
            (cls,),
            {
                "policy": policy,
                "renderer": BattleRenderer(image_size) if use_image else None,
                "stats": DecisionStats(),
                "use_memory": use_memory,
            },
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._history: dict[str, deque[str]] = {}
        self._context: dict[str, EpisodeContext] = {}

    def choose_move(self, battle):
        snap = snapshot(battle)
        if not snap["legal"]:
            self.stats.fallback += 1
            return self.choose_default_move()
        hist = self._history.setdefault(battle.battle_tag, deque(maxlen=3))
        image = self.renderer.render(snap) if self.renderer else None
        # The memory always watches, so runs with it off can be compared; it only acts when on.
        ctx = self._context.setdefault(battle.battle_tag, EpisodeContext("pokemon_battle"))
        seen = ctx.memory.totals.copy()
        filtered = worth_trying(ctx, snap)
        self.stats.outcomes += ctx.memory.totals - seen
        full, removed = snap, len(snap["legal"]) - len(filtered["legal"])
        if self.use_memory:
            snap = filtered
            self.stats.removed += removed
        obs = battle_observation(snap, image, tuple(hist))
        mask = legal_mask(snap)
        t0 = time.perf_counter()
        d = self.policy.act(obs, mask)
        self.stats.latency_ms.append(1000 * (time.perf_counter() - t0))
        check_decision(d, mask)
        self.stats.decisions += 1
        self.stats.illegal_attempts += d.illegal_attempt
        self.stats.clamped += d.clamped
        name = next(c.name for c in obs.actions if c.action == d.action)
        hist.append(f"turn {snap['turn']}: {name}")
        ctx.chose(full, name)
        return action_to_order(battle, d.action)


class RecordingNPCAgent(NPCAgent):
    """The cartridge NPC AI, unchanged, with every decision recorded."""

    sink: "BattleRecorder"

    @classmethod
    def bound(cls, sink: "BattleRecorder"):
        return type("RecordingNPCAgent", (cls,), {"sink": sink})

    def choose_move(self, battle):
        order = super().choose_move(battle)
        try:
            self.sink.observe(battle, order)
        except NotImplementedError:
            pass
        return order


class BattleRecorder:
    """Turns (battle, chosen order) into records; one per decision the NPC made itself."""

    def __init__(
        self,
        writer: RecordWriter | None,
        split: str,
        expert: str = "npc_ai",
        use_image: bool = True,
        image_size: int = 224,
    ) -> None:
        self.writer, self.split, self.expert = writer, split, expert
        self.renderer = BattleRenderer(image_size) if use_image else None
        self.trainer: dict[str, Any] | None = None  # set by the runner before each battle
        self.steps: dict[str, int] = {}
        self.count = 0
        self.skipped = {"item": 0, "unmapped": 0}

    def observe(self, battle, order) -> None:
        snap = snapshot(battle)
        if snap["npc_recommendation_kind"] == "item":
            self.skipped["item"] += 1  # bag items are outside the 10-action space
            return
        action = order_to_action(battle, order)
        if action is None or action not in snap["legal"]:
            self.skipped["unmapped"] += 1
            return
        step = self.steps.get(battle.battle_tag, 0)
        self.steps[battle.battle_tag] = step + 1
        image = self.renderer.render(snap) if self.renderer else None
        obs = battle_observation(snap, image)
        meta = {"turn": snap["turn"], "force_switch": snap["force_switch"], "snapshot": snap}
        if self.trainer:
            meta.update(
                trainer_id=self.trainer["id"], trainer_numeric_id=self.trainer["numeric_id"]
            )
        rec = make_record(
            obs,
            action,
            episode_id=battle.battle_tag,
            step=step,
            split=self.split,
            expert=self.expert,
            n_actions=N_ACTIONS,
            meta=meta,
        )
        if self.writer is not None:
            self.writer.write(rec, image)
        self.count += 1
