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


def refuse_nonfinite(terms: Mapping[str, torch.Tensor]) -> None:
    """Raises if any env's row of any of the (num_envs, ...) tensors has a non-finite value: one reduction, one sync."""
    rows_ok = torch.stack([torch.isfinite(term).reshape(term.shape[0], -1).all(dim=1) for term in terms.values()])
    if rows_ok.all():  # the one sync
        return
    details = "; ".join(
        f"{name}: envs {_named_env_ids(~ok)}" for name, ok in zip(terms, rows_ok, strict=True) if not ok.all()
    )
    raise ValueError(
        f"a non-finite value reached the training loop ({details}). One non-finite row in a batch corrupts the "
        "critic's statistics for every row, and the update's nan_to_num would hide it. Fix the env so that a "
        "diverged simulation ends as a finite terminal row. For a non-finite reward only, "
        f"env.{NONFINITE_REWARD_KEY}=zero replaces it by 0 and counts it; obs and final_obs are always refused."
    )


def _named_env_ids(bad_rows: torch.Tensor) -> str:
    ids = cast(list[int], bad_rows.nonzero().flatten().tolist())  # pyright: ignore[reportUnknownMemberType]
    named = ", ".join(str(env_id) for env_id in ids[:MAX_NAMED_ENVS])
    return f"{named}, ... ({len(ids)} envs)" if len(ids) > MAX_NAMED_ENVS else named


class NonfiniteRewardGuard:
    """What a wrapper does with the non-finite values of one env step, and the counts it keeps for the logger.

    The counts live on the device, so a step costs no sync in ZERO mode; `take_metrics` reads them once per logging
    interval.
    """

    def __init__(self, policy: NonfiniteReward, device: str | torch.device, num_envs: int) -> None:
        self.policy = policy
        self._num_envs = num_envs
        self._steps = 0
        self._nonfinite_rewards = torch.zeros((), dtype=torch.long, device=device)
        self._nan_ends = torch.zeros((), dtype=torch.long, device=device)
        self._nonfinite_rewards_total = torch.zeros((), dtype=torch.long, device=device)

    def step(
        self, reward: torch.Tensor, nan_ends: torch.Tensor, refused: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """The reward the training loop stores; counts the step and the envs whose episode ended as a NaN state.

        `refused` are the (num_envs, ...) tensors that raise on a non-finite value whatever the policy. ZERO replaces
        every non-finite reward entry (NaN and +-inf) by 0 and counts it; nothing else of the transition changes.
        RAISE also refuses the reward, in the same reduction.
        """
        self._steps += 1
        self._nan_ends += nan_ends.sum()
        if self.policy is NonfiniteReward.RAISE:
            refuse_nonfinite({"reward": reward, **refused})
            return reward
        if refused:
            refuse_nonfinite(refused)
        is_bad = ~torch.isfinite(reward)
        count = is_bad.sum()
        self._nonfinite_rewards += count
        self._nonfinite_rewards_total += count
        return torch.where(is_bad, 0.0, reward)

    def total(self) -> int:
        return int(self._nonfinite_rewards_total.item())

    def take_metrics(self) -> dict[str, float]:
        """The counts since the last call, as W&B metrics, and the running total; restarts the interval."""
        if self._steps == 0:
            raise ValueError(
                "the logger asked for the non-finite counts before any env step was taken since the last request, "
                "so there are no rates to report. Take the metrics only when logging after at least one step of "
                "the training env."
            )
        counts = torch.stack((self._nonfinite_rewards, self._nan_ends, self._nonfinite_rewards_total))
        nonfinite_rewards, nan_ends, total = cast(
            list[int],
            counts.tolist(),  # pyright: ignore[reportUnknownMemberType]
        )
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
