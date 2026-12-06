"""What the DexMachina and DexJoCo wrappers do with a non-finite reward, and how often it and a NaN env end happen."""

from collections.abc import Mapping
from enum import Enum
from typing import Any, cast

import torch

from flash_rl.envs.metric_names import (
    NAN_END_FRAC_METRIC,
    NONFINITE_REWARD_COUNT_METRIC,
    NONFINITE_REWARD_COUNT_TOTAL_METRIC,
    NONFINITE_REWARD_FRAC_METRIC,
)

NONFINITE_REWARD_KEY = "nonfinite_reward"
# Envs named in a raise-mode error; a diverged batch can have thousands.
MAX_NAMED_ENVS = 10


class NonfiniteReward(Enum):
    ZERO = "zero"
    RAISE = "raise"

    @classmethod
    def from_hydra(cls, hydra_kwargs: Mapping[str, Any]) -> "NonfiniteReward":
        options = [policy.value for policy in cls]
        if NONFINITE_REWARD_KEY not in hydra_kwargs:
            raise ValueError(
                f"env.{NONFINITE_REWARD_KEY} is not set. It decides what happens to a non-finite reward and has no "
                f"default, because either choice changes the training data. Set it to one of {options}; "
                "configs/env/dexmachina.yaml and dexjoco.yaml set it."
            )
        value = hydra_kwargs[NONFINITE_REWARD_KEY]
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"env.{NONFINITE_REWARD_KEY} is {value!r}, expected one of {options}. 'zero' replaces non-finite "
                "reward entries by 0 and counts them; 'raise' stops the run at the first non-finite reward, "
                "observation or final observation."
            ) from None


class NonfiniteCounters:
    """Counts kept on the device, so a step costs no sync; `take_metrics` reads them once per logging interval."""

    def __init__(self, device: str | torch.device, num_envs: int) -> None:
        self._num_envs = num_envs
        self._steps = 0
        self._nonfinite_rewards = torch.zeros((), dtype=torch.long, device=device)
        self._nan_ends = torch.zeros((), dtype=torch.long, device=device)
        self._nonfinite_rewards_total = torch.zeros((), dtype=torch.long, device=device)

    def add_nonfinite_rewards(self, count: torch.Tensor) -> None:
        self._nonfinite_rewards += count
        self._nonfinite_rewards_total += count

    def count_step(self, nan_ends: torch.Tensor) -> None:
        """Counts one env step and the envs whose episode this step ended as a NaN state."""
        self._steps += 1
        self._nan_ends += nan_ends.sum()

    def total(self) -> int:
        return int(self._nonfinite_rewards_total.item())

    def take_metrics(self) -> dict[str, float]:
        """The counts since the last call, as W&B metrics, and the running total; restarts the interval."""
        if self._steps == 0:
            raise ValueError("no env step was counted since the last logging interval, so there are no rates to report")
        counts = torch.stack((self._nonfinite_rewards, self._nan_ends, self._nonfinite_rewards_total))
        nonfinite_rewards, nan_ends, total = cast(list[int], counts.tolist())  # pyright: ignore[reportUnknownMemberType]  # one sync
        env_steps = self._steps * self._num_envs
        self._steps = 0
        self._nonfinite_rewards.zero_()
        self._nan_ends.zero_()
        return {
            NONFINITE_REWARD_COUNT_METRIC: float(nonfinite_rewards),
            NONFINITE_REWARD_FRAC_METRIC: nonfinite_rewards / env_steps,
            NONFINITE_REWARD_COUNT_TOTAL_METRIC: float(total),
            NAN_END_FRAC_METRIC: nan_ends / env_steps,
        }


def _named_env_ids(bad_rows: torch.Tensor) -> str:
    ids = cast(list[int], bad_rows.nonzero().flatten().tolist())  # pyright: ignore[reportUnknownMemberType]
    named = ", ".join(str(env_id) for env_id in ids[:MAX_NAMED_ENVS])
    return f"{named}, ... ({len(ids)} envs)" if len(ids) > MAX_NAMED_ENVS else named


def sanitize_reward(
    reward: torch.Tensor,
    obs: torch.Tensor,
    final_obs: torch.Tensor,
    policy: NonfiniteReward,
    counters: NonfiniteCounters,
) -> torch.Tensor:
    """The reward the training loop stores.

    ZERO replaces every non-finite entry (NaN and +-inf) by 0 and counts them; nothing else of the transition changes
    and nothing is synced. RAISE leaves the reward alone and raises if the reward, obs or final_obs has a non-finite
    row (one reduction, one sync).
    """
    if policy is NonfiniteReward.ZERO:
        is_bad = ~torch.isfinite(reward)
        counters.add_nonfinite_rewards(is_bad.sum())
        return torch.where(is_bad, 0.0, reward)
    rows_ok = torch.stack(
        (
            torch.isfinite(reward),
            torch.isfinite(obs).flatten(1).all(dim=1),
            torch.isfinite(final_obs).flatten(1).all(dim=1),
        )
    )
    if not rows_ok.all():  # one sync
        terms = {"reward": rows_ok[0], "obs": rows_ok[1], "final_obs": rows_ok[2]}
        details = "; ".join(f"{term}: envs {_named_env_ids(~ok)}" for term, ok in terms.items() if not ok.all())
        raise ValueError(
            f"a non-finite value reached the training loop ({details}). One non-finite row in a batch corrupts the "
            "critic's statistics for every row, and the update's nan_to_num would hide it. Fix the env so that a "
            f"diverged simulation ends as a finite terminal row, or set env.{NONFINITE_REWARD_KEY}=zero to replace "
            "non-finite rewards by 0 and count them (obs and final_obs are then not checked)."
        )
    return reward
