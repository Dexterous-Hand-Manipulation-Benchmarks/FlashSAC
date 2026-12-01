import json
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from flash_rl.envs.dexmachina import RUN_CONFIG_FILENAME

if TYPE_CHECKING:
    from dexjoco_bench.eval_protocol import EvalScene
    from dexjoco_bench.evaluation import Policy
    from dexjoco_bench.pool import DexJocoVecEnv
    from dexjoco_bench.spec import TaskSpec
    from dexjoco_bench.version import CheckoutState

    from flash_rl.agents.base_agent import BaseAgent

# Names under which the wrapper reports the ended episodes, with the prefixes FlashSAC's logger keeps. They follow the
# train/ and env/ convention of DexMachina's metrics (named in flash_rl/envs/dexmachina.py, TRACKING_METRICS). Not
# success_rate or eval/success_5cm: the benchmark logger maps those to DexMachina's metrics.
SUCCESS_METRIC = "train/success"
EPISODE_LENGTH_METRIC = "train/ep_length"
NAN_RATE_METRIC = "train/nan_rate"
PROGRESS_METRIC_PREFIX = "env/"
# Evaluation metrics: the dexjoco ones are not mapped to DexMachina's metrics by the benchmark logger (success_rate,
# eval/success_5cm are); return and length use the shared names.
EVAL_SUCCESS_METRIC = "eval/dexjoco_success"
EVAL_SUCCESS_CI_LOW_METRIC = "eval/dexjoco_success_ci_low"
EVAL_SUCCESS_CI_HIGH_METRIC = "eval/dexjoco_success_ci_high"
EVAL_RETURN_METRIC = "eval/return"
EVAL_EPISODE_LENGTH_METRIC = "eval/ep_length"
EVAL_DIVERGED_METRIC = "eval/diverged"
# Appended to the evaluation metrics of the final evaluation, which has its own keys.
FINAL_METRIC_SUFFIX = "_final"
# Written next to config.yaml: the dexjoco_bench checkout (commits, simulator, changes), the same on both sides.
VERSIONS_FILENAME = "dexjoco_versions.json"
# Keys of the pool's info["log"] that are not task progress, and the metric each is reported as.
EPISODE_LOG_METRICS = {"success": SUCCESS_METRIC, "episode_length": EPISODE_LENGTH_METRIC, "nan": NAN_RATE_METRIC}


@dataclass(frozen=True, slots=True)
class EpisodeMean:
    """The mean of one metric over the `episodes` episodes that ended in a step, so the logger can weight it."""

    metric: str
    mean: float
    episodes: int


class RecordingUnsupported:
    """Stands in for the recording env: DexJoCo has no camera in the workers, so no video can be recorded."""

    def close(self) -> None:
        """Nothing was built, so train.py's closing of every env has nothing to do."""

    def __getattr__(self, name: str) -> NoReturn:
        raise NotImplementedError(
            f"DexJoCo cannot record videos (used: {name!r}): its workers render nothing. Recording is switched off "
            "with num_record_episodes=0, which configs/env/dexjoco.yaml sets; remove any override of it."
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
        if hydra_kwargs["num_eval_envs"] is None:
            raise ValueError(
                "num_eval_envs is null, but DexJoCo evaluates on a pool of its own and needs its worker count. Do not "
                "pass num_eval_envs=null (scripts/flashsac/train.sh does for other envs); configs/env/dexjoco.yaml "
                "sets it."
            )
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


def dexjoco_bench_states(worker_python: str) -> "CheckoutState":
    """The state of the dexjoco_bench checkout in this process; raises unless the workers' interpreter has the same."""
    from dexjoco_bench.version import CheckoutState, checkout_state  # noqa: PLC0415  (optional dependency)

    client = checkout_state()
    reported = subprocess.run(
        [worker_python, "-m", "dexjoco_bench.version"], capture_output=True, text=True, check=False
    )
    if reported.returncode != 0:
        raise RuntimeError(
            f"{worker_python} cannot report the state of dexjoco_bench ({reported.stderr.strip()}). "
            "env.worker_python must be the interpreter of the environment where dexjoco_bench is installed with its "
            "sim extra."
        )
    worker = CheckoutState.from_json(reported.stdout)
    if worker != client:
        raise RuntimeError(
            f"the client's dexjoco_bench checkout is {asdict(client)} but the workers' is {asdict(worker)}. The "
            "factory and the reward are pickled by module path and the messages must match, so both sides need the "
            "same commit and simulator. Use one checkout for both environments."
        )
    return client


def refuse_dirty_dexjoco(worker_python: str) -> None:
    """Raises when the dexjoco_bench code of the run does not follow from its commit, as for dexmachina."""
    problems = dexjoco_bench_states(worker_python).problems()
    if problems:
        raise RuntimeError(
            "the dexjoco_bench checkout is not what its commit says, so the commit does not say which env code this "
            "run trains on:\n  " + "\n  ".join(problems) + "\nCommit or stash the changes (git status shows them), "
            "run `uv run dexjoco-bench-setup` in the simulator environment, or pass --allow-dirty-dexjoco for a "
            "debugging run whose numbers are not reported."
        )


def save_run_files(cfg: DictConfig, config: DexJocoEnvConfig, directory: Path) -> None:
    """Writes the resolved config.yaml and the dexjoco_bench commits next to the run's checkpoints."""
    state = dexjoco_bench_states(config.worker_python)
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, directory / RUN_CONFIG_FILENAME, resolve=True)
    (directory / VERSIONS_FILENAME).write_text(json.dumps(asdict(state), indent=2))


def check_env_step_count(num_env_steps: int, num_train_envs: int) -> None:
    """Raises unless the run's env steps are whole interaction steps; the loop would silently run fewer."""
    if num_env_steps % num_train_envs != 0:
        raise ValueError(
            f"num_env_steps {num_env_steps} is not a multiple of num_train_envs {num_train_envs}, so the training "
            f"loop (int(num_env_steps / num_train_envs) interaction steps) would train "
            f"{num_env_steps % num_train_envs} "
            f"env steps fewer than asked. Set num_env_steps to a multiple of {num_train_envs}."
        )


def check_trained_env_steps(env: DexJocoFlashSACWrapper, num_interaction_steps: int) -> None:
    """Raises unless the training pool stepped exactly the loop's env steps; evaluation pools are separate."""
    expected = num_interaction_steps * env.num_envs
    if env.pool.total_env_steps != expected:
        raise ValueError(
            f"the training pool stepped {env.pool.total_env_steps} env steps but the training loop ran {expected}. "
            "Something else stepped the training env (evaluation must use its own pool), so the budget is not what "
            "it says."
        )


class DexJocoEvaluator:
    """Stands in for the evaluation env: builds an evaluation pool of its own for each evaluation, closed after it.

    Evaluating on the training pool would corrupt its n-step windows, the reward normaliser's state, the env-step
    count and the training scene seeds; a pool kept alive between evaluations would hold `num_eval_envs` simulators
    (about 1.45 GB each) through the whole run.
    """

    def __init__(self, config: DexJocoEnvConfig, device: str) -> None:
        self._config = config
        self._device = device

    @property
    def num_envs(self) -> int:
        return self._config.num_eval_envs

    def validation_scenes(self, count: int) -> "tuple[EvalScene, ...]":
        """The first `count` validation scenes: for the curves during training, which settings are chosen from."""
        from dexjoco_bench.eval_protocol import validation_scenes  # noqa: PLC0415  (optional dependency)

        return validation_scenes(self._config.task, count)

    def test_scenes(self) -> "tuple[EvalScene, ...]":
        """The protocol's test scenes, for the final evaluation only."""
        from dexjoco_bench.eval_protocol import eval_scenes  # noqa: PLC0415  (optional dependency)

        try:
            return eval_scenes(self._config.task)
        except FileNotFoundError as error:
            raise RuntimeError(
                f"the evaluation protocol file was not found ({error}). dexjoco_bench reads it from upstream's "
                "checkout next to its own source, so it has to be installed editable from its git checkout: "
                "`uv pip install -e <checkout>`."
            ) from error

    def build_pool(self) -> "DexJocoVecEnv":
        from dexjoco_bench.pool import DexJocoVecEnv  # noqa: PLC0415  (optional dependency)
        from dexjoco_bench.simulation import UpstreamFactory  # noqa: PLC0415

        config = self._config
        return DexJocoVecEnv(
            UpstreamFactory(config.task, config.hand),
            config.worker_python,
            config.num_eval_envs,
            config.seed,
            self._device,
        )

    def close(self) -> None:
        """Nothing is kept between evaluations."""


def deterministic_policy(agent: "BaseAgent[Any]", num_envs: int) -> "Policy":
    """The agent's evaluation policy: the mean action with the frozen normaliser, whatever the scene.

    The agent always sees `num_envs` rows, so `torch.compile` does not recompile as episodes end and fewer envs run;
    the rows without an episode are zeros. A row's action depends on its own observation only, so the running rows get
    the same actions as if they were asked alone.
    """

    def policy(observations: torch.Tensor, scenes: object) -> torch.Tensor:
        padded = torch.zeros(num_envs, observations.shape[1], dtype=observations.dtype, device=observations.device)
        padded[: len(observations)] = observations
        actions = agent.sample_actions(0, {"next_observation": padded}, training=False)
        return torch.as_tensor(actions, dtype=torch.float32, device=observations.device)[: len(observations)]

    return policy


def _evaluate(
    agent: "BaseAgent[Any]", evaluator: DexJocoEvaluator, scenes: "tuple[EvalScene, ...]", suffix: str
) -> dict[str, float]:
    from dexjoco_bench.evaluation import evaluate  # noqa: PLC0415  (optional dependency)

    pool = evaluator.build_pool()
    try:
        result = evaluate(pool, deterministic_policy(agent, evaluator.num_envs), scenes)
    finally:
        pool.close()
    ci_low, ci_high = result.success_interval
    episodes = result.episodes
    return {
        f"{EVAL_SUCCESS_METRIC}{suffix}": result.success_rate,
        f"{EVAL_SUCCESS_CI_LOW_METRIC}{suffix}": ci_low,
        f"{EVAL_SUCCESS_CI_HIGH_METRIC}{suffix}": ci_high,
        f"{EVAL_RETURN_METRIC}{suffix}": sum(episode.episode_return for episode in episodes) / len(episodes),
        f"{EVAL_EPISODE_LENGTH_METRIC}{suffix}": sum(episode.steps for episode in episodes) / len(episodes),
        f"{EVAL_DIVERGED_METRIC}{suffix}": float(result.diverged),
    }


def evaluate_dexjoco(agent: "BaseAgent[Any]", evaluator: DexJocoEvaluator, num_episodes: int) -> dict[str, float]:
    """The evaluation during training: `num_episodes` validation scenes on a fresh pool."""
    return _evaluate(agent, evaluator, evaluator.validation_scenes(num_episodes), "")


def evaluate_dexjoco_final(agent: "BaseAgent[Any]", evaluator: DexJocoEvaluator) -> dict[str, float]:
    """The final evaluation: every protocol test scene, under keys of its own so that no curve gets this point."""
    return _evaluate(agent, evaluator, evaluator.test_scenes(), FINAL_METRIC_SUFFIX)
