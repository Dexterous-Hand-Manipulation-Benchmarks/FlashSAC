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
                "reward entries by 0 and counts them; 'raise' stops the run at the first non-finite reward. DexJoCo "
                "stops on a non-finite observation in either mode."
            ) from None


def _refuse_nonfinite(terms: Mapping[str, torch.Tensor], policy: NonfiniteReward) -> None:
    """Raises if any env's row of any of the (num_envs, ...) tensors has a non-finite value: one reduction, one sync."""
    rows_ok = torch.stack([torch.isfinite(term).reshape(term.shape[0], -1).all(dim=1) for term in terms.values()])
    if rows_ok.all():  # the one sync
        return
    failed = {name: ok for name, ok in zip(terms, rows_ok, strict=True) if not ok.all()}
    details = "; ".join(f"{name}: envs {_named_env_ids(~ok)}" for name, ok in failed.items())
    hints: list[str] = []
    if "reward" in failed and policy is NonfiniteReward.RAISE:
        hints.append(f"env.{NONFINITE_REWARD_KEY}=zero replaces a non-finite reward by 0 and counts it")
    if failed.keys() & {"obs", "final_obs"}:
        hints.append(
            "a non-finite observation is never replaced: the env produced it, so look at the simulation state or "
            "the observation code that built it for those envs"
        )
    raise ValueError(
        f"a non-finite value reached the training loop ({details}). One non-finite row in a batch corrupts the "
        "critic's statistics for every row, and the update's nan_to_num would hide it. Fix the env so that a "
        f"diverged simulation ends as a finite terminal row. {'; '.join(hints)}."
    )


def _named_env_ids(bad_rows: torch.Tensor) -> str:
    ids = cast(list[int], bad_rows.nonzero().flatten().tolist())  # pyright: ignore[reportUnknownMemberType]
    named = ", ".join(str(env_id) for env_id in ids[:MAX_NAMED_ENVS])
    return f"{named}, ... ({len(ids)} envs)" if len(ids) > MAX_NAMED_ENVS else named


class NonfiniteRewardGuard:
    """What a wrapper does with the non-finite values of one env step, and the counts it keeps for the logger.

    The counts live on the device. A step costs one sync when it checks tensors (RAISE mode, or observations given)
    and none otherwise; `take_metrics` reads the counts once per logging interval.
    """

    def __init__(self, policy: NonfiniteReward, device: str | torch.device, num_envs: int) -> None:
        self.policy = policy
        self._num_envs = num_envs
        self._steps = 0
        self._nonfinite_rewards = torch.zeros((), dtype=torch.long, device=device)
        self._nan_ends = torch.zeros((), dtype=torch.long, device=device)
        self._nonfinite_rewards_total = torch.zeros((), dtype=torch.long, device=device)

    def step(
        self,
        reward: torch.Tensor,
        nan_ends: torch.Tensor,
        obs: torch.Tensor | None = None,
        final_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The reward the training loop stores; counts the step and the envs whose episode ended as a NaN state.

        `obs` and `final_obs` (num_envs, ...) are checked only if given, and raise on a non-finite value whatever the
        policy. ZERO replaces every non-finite reward entry (NaN and +-inf) by 0 and counts it; nothing else of the
        transition changes. RAISE also refuses the reward, in the same reduction.
        """
        self._steps += 1
        self._nan_ends += nan_ends.sum()
        observations = {
            name: tensor for name, tensor in (("obs", obs), ("final_obs", final_obs)) if tensor is not None
        }
        if self.policy is NonfiniteReward.RAISE:
            _refuse_nonfinite({"reward": reward, **observations}, self.policy)
            return reward
        if observations:
            _refuse_nonfinite(observations, self.policy)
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
        nonfinite_rewards, nan_ends, total = cast(list[int], counts.tolist())  # pyright: ignore[reportUnknownMemberType]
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
