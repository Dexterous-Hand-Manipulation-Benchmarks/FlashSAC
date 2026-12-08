from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import gymnasium as gym
import numpy as np
import torch

from flash_rl.envs.nonfinite_reward import NonfiniteReward, NonfiniteRewardGuard

if TYPE_CHECKING:
    from vecenv_contract import TorchVecEnv

VecEnvT = TypeVar("VecEnvT", bound="TorchVecEnv")


class ContractVecEnvWrapper(gym.Env[Any, Any], ABC, Generic[VecEnvT]):
    """Gymnasium wrapper around a torch vector env of the shared contract: flat Box spaces, and the non-finite reward
    policy applied to every step. Subclasses implement `_prepare_actions` and `_infos` and may override
    `_observations_to_check`."""

    def __init__(
        self,
        vec_env: VecEnvT,
        nonfinite_reward: NonfiniteReward,
        device: str,
        num_obs: int,
        num_actions: int,
        action_bound: float,
    ) -> None:
        super().__init__()
        self.vec_env = vec_env
        self.num_envs = vec_env.num_envs
        self.nonfinite_guard = NonfiniteRewardGuard(nonfinite_reward, device, self.num_envs)
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(num_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-action_bound, high=action_bound, shape=(num_actions,), dtype=np.float32)

    @abstractmethod
    def _prepare_actions(self, actions: Any) -> torch.Tensor:
        """The actions as the vec env takes them; the env's own rule for what it accepts."""

    def _observations_to_check(
        self, obs: torch.Tensor, vec_info: dict[str, Any]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The observations and final observations the non-finite guard refuses; none by default."""
        return None, None

    @abstractmethod
    def _infos(self, vec_info: dict[str, Any]) -> dict[str, Any]:
        """The infos FlashSAC's training loop reads, from the vec env's info."""

    def step(  # pyright: ignore[reportIncompatibleMethodOverride]  (vector env: tensors, not scalars)
        self, action: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, vec_info = self.vec_env.step(self._prepare_actions(action))
        checked_obs, checked_final_obs = self._observations_to_check(obs, vec_info)
        reward = self.nonfinite_guard.step(reward, vec_info["end_cause"].nan, checked_obs, checked_final_obs)
        return obs, reward, terminated, truncated, self._infos(vec_info)

    def close(self) -> None:
        self.vec_env.close()
