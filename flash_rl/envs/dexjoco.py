from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

import gymnasium as gym
import numpy as np
import torch

if TYPE_CHECKING:
    from dexjoco_bench.pool import DexJocoVecEnv
    from dexjoco_bench.spec import TaskSpec

# Names under which the wrapper reports the ended episodes, with the prefixes FlashSAC's logger keeps. They follow the
# train/ and env/ convention of DexMachina's metrics (named in flash_rl/envs/dexmachina.py, TRACKING_METRICS). Not
# success_rate or eval/success_5cm: the benchmark logger maps those to DexMachina's metrics.
SUCCESS_METRIC = "train/success"
EPISODE_LENGTH_METRIC = "train/ep_length"
NAN_RATE_METRIC = "train/nan_rate"
PROGRESS_METRIC_PREFIX = "env/"
# Keys of the pool's info["log"] that are not task progress, and the metric each is reported as.
EPISODE_LOG_METRICS = {"success": SUCCESS_METRIC, "episode_length": EPISODE_LENGTH_METRIC, "nan": NAN_RATE_METRIC}


@dataclass(frozen=True, slots=True)
class EpisodeMean:
    """The mean of one metric over the `episodes` episodes that ended in a step, so the logger can weight it."""

    metric: str
    mean: float
    episodes: int


class EvaluationPoolMissing:
    """Stands in for the evaluation and recording env until DexJoCo has its own evaluation pool."""

    def close(self) -> None:
        """Nothing was built, so train.py's closing of every env has nothing to do."""

    def __getattr__(self, name: str) -> NoReturn:
        raise NotImplementedError(
            f"DexJoCo evaluation needs its own evaluation pool, which is not built yet (used: {name!r}). Evaluating "
            "on the training pool would corrupt its n-step windows, the reward normaliser's state, the env-step "
            "count and the training scene seeds. There is no fix yet; a later change builds "
            "the pool, and train.py evaluates once before training starts, so DexJoCo runs stop here until then."
        )


@dataclass(frozen=True, slots=True)
class DexJocoEnvConfig:
    """FlashSAC's DexJoCo settings, read once from the Hydra env kwargs; the checks that need no task spec run here."""

    task: str
    hand: str
    worker_python: str
    gamma: float
    bootstrap_on_timeout: bool
    num_train_envs: int
    num_eval_envs: int
    seed: int

    @classmethod
    def from_hydra(cls, hydra_kwargs: Mapping[str, Any]) -> "DexJocoEnvConfig":
        config = cls(
            task=str(hydra_kwargs["task"]),
            hand=str(hydra_kwargs["hand"]),
            worker_python=str(hydra_kwargs["worker_python"]),
            gamma=float(hydra_kwargs["gamma"]),
            bootstrap_on_timeout=bool(hydra_kwargs["bootstrap_on_timeout"]),
            num_train_envs=int(hydra_kwargs["num_train_envs"]),
            num_eval_envs=int(hydra_kwargs["num_eval_envs"]),
            seed=int(hydra_kwargs["seed"]),
        )
        _check_n_step(int(hydra_kwargs["n_step"]), bool(hydra_kwargs["use_effective_gamma"]))
        if not config.bootstrap_on_timeout:
            raise ValueError(
                "agent.bootstrap_on_timeout is false, but DexJoCo ends its episodes at the horizon without a "
                "terminal state: train.py would then store every horizon end as terminal and the value target "
                "would drop the bootstrap term. Set agent.bootstrap_on_timeout=true."
            )
        return config


def _check_n_step(n_step: int, use_effective_gamma: bool) -> None:
    if n_step > 1 and not use_effective_gamma:
        raise ValueError(
            f"n_step is {n_step} but use_effective_gamma is false: an n-step window that ends early (success or "
            "horizon) would still be discounted with gamma^n_step. Set agent.use_effective_gamma=true or n_step=1."
        )


def check_task_spec(config: DexJocoEnvConfig, spec: "TaskSpec") -> None:
    """Raises unless the task's end semantics and discount are what FlashSAC's bootstrapping assumes."""
    from dexjoco_bench.spec import EndSemantics  # noqa: PLC0415  (optional dependency)

    if spec.end_semantics is not EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES:
        raise ValueError(
            f"the task {spec.task!r} reports its episode ends as {spec.end_semantics.name}, but FlashSAC's "
            "bootstrapping is only checked for SUCCESS_TERMINATES_HORIZON_TRUNCATES (success terminal, horizon "
            "truncated and bootstrapped from final_obs). Another rule would need its own bootstrap test first."
        )
    if config.gamma != spec.gamma:
        raise ValueError(
            f"the run's gamma is {config.gamma} but the task {spec.task!r} defines gamma {spec.gamma}; its success "
            f"reward and horizon are tuned for that discount and every method must use the same one. "
            f"Set gamma={spec.gamma} (env.gamma is linked to the top-level gamma)."
        )


class DexJocoFlashSACWrapper(gym.Env[Any, Any]):
    """Gymnasium wrapper around a DexJocoVecEnv: reduces the per-episode log to FlashSAC's metrics and refuses
    non-finite observations."""

    def __init__(self, pool: "DexJocoVecEnv", config: DexJocoEnvConfig) -> None:
        super().__init__()
        check_task_spec(config, pool.spec)
        self.pool = pool
        self.num_envs = pool.num_envs
        self.num_obs = pool.obs_dim
        self.num_actions = pool.action_dim
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return self.pool.reset(seed, options)

    def step(  # pyright: ignore[reportIncompatibleMethodOverride]  (vector env: tensors, not scalars)
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, pool_info = self.pool.step(action)
        final_obs = pool_info["final_obs"]
        if not torch.isfinite(torch.stack((obs, final_obs))).all():  # one reduction, one device sync
            name = "final_obs" if torch.isfinite(obs).all() else "next observation"
            raise ValueError(
                f"the pool returned a non-finite {name}. One non-finite row in a batch corrupts the critic's "
                "statistics for every row, and the update's nan_to_num would hide it. The worker should turn a "
                "diverged simulation into a finite terminal row; fix that in dexjoco_bench."
            )
        infos: dict[str, Any] = {"final_obs": final_obs, "episode_means": self._episode_means(pool_info)}
        return obs, reward, terminated, truncated, infos

    def _episode_means(self, pool_info: Mapping[str, Any]) -> tuple[EpisodeMean, ...]:
        """Per metric the mean over the episodes that ended in this step, weighted by how many have a value: an
        episode that ended before its first step has NaN progress (`no_progress`) but a success and a length."""
        means: list[EpisodeMean] = []
        for name, values in pool_info["log"].items():
            episodes = int((~values.isnan()).sum())
            if episodes > 0:
                metric = EPISODE_LOG_METRICS.get(name, f"{PROGRESS_METRIC_PREFIX}{name}")
                means.append(EpisodeMean(metric, values.nanmean().item(), episodes))
        return tuple(means)

    def close(self) -> None:
        self.pool.close()


def make_dexjoco_env(config: DexJocoEnvConfig, device: str) -> DexJocoFlashSACWrapper:
    from dexjoco_bench.pool import DexJocoVecEnv  # noqa: PLC0415  (optional dependency)
    from dexjoco_bench.simulation import UpstreamFactory  # noqa: PLC0415

    pool = DexJocoVecEnv(
        UpstreamFactory(config.task, config.hand), config.worker_python, config.num_train_envs, config.seed, device
    )
    try:
        return DexJocoFlashSACWrapper(pool, config)
    except ValueError:
        pool.close()
        raise
