import os
import sys

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
# The env group override that selects the DexJoCo env; the config is not composed yet when Genesis is imported.
DEXJOCO_ENV_OVERRIDE = "env=dexjoco"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

# Imported first on purpose: training misbehaved without it (cause not pinned down). DexJoCo runs do not use Genesis.
if DEXJOCO_ENV_OVERRIDE not in sys.argv:
    import genesis as gs  # noqa: F401  # pyright: ignore[reportUnusedImport] (unused on purpose)

# isort: split


import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, cast

import hydra
import numpy as np
import torch
import tqdm
import wandb
from gymnasium.spaces import Space
from gymnasium.vector import VectorEnv
from omegaconf import DictConfig, OmegaConf

from flash_rl.agents import create_agent
from flash_rl.agents.base_agent import BaseAgent
from flash_rl.common import WandbTrainerLogger, create_logger
from flash_rl.common.torch_precision import enable_fast_matmul
from flash_rl.envs import create_envs
from flash_rl.envs.dexjoco import (
    DexJocoEnvConfig,
    DexJocoFlashSACWrapper,
    check_env_step_count,
    check_trained_env_steps,
    evaluate_dexjoco_final,
    refuse_dirty_dexjoco,
)
from flash_rl.envs.dexjoco import save_run_files as save_dexjoco_run_files
from flash_rl.envs.dexmachina import (
    GenesisFlashSACWrapper,
    check_curriculum_saw_the_trained_steps,
    check_env_step_budget,
    curriculum_epoch,
    evaluate_expression,
    mark_training_finished,
    refuse_dirty_dexmachina,
    refuse_resume_with_fixed_schedule,
    save_run_files,
    save_wandb_run_id,
)
from flash_rl.envs.metric_names import NONFINITE_REWARD_COUNT_TOTAL_METRIC, TRACKING_METRICS
from flash_rl.evaluation import evaluate, record_video
from flash_rl.types import NDArray, Tensor

try:  # unified W&B logging when run from the dexhand-bench umbrella repo
    from dexhand_bench.wandb_logger import UniversalLogger
except ModuleNotFoundError as e:
    if e.name != "dexhand_bench":  # installed but broken: fail instead of logging unstandardised metrics
        raise
    print("[INFO] dexhand_bench not installed: unified W&B metric logging disabled")
    UniversalLogger = None


def compose_config(config_path: str, config_name: str, overrides: list[str]) -> DictConfig:
    OmegaConf.register_new_resolver("eval", evaluate_expression, replace=True)

    hydra.initialize(version_base=None, config_path=config_path)
    cfg = hydra.compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)
    OmegaConf.set_readonly(cfg, True)
    return cfg


def seed_global_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # seeds the CUDA generators too


def warmup_actions(action_space: Space[NDArray], num_envs: int) -> NDArray:
    """One uniform action per env: a single `action_space.sample()` would give every env the same trajectory."""
    return np.array([action_space.sample() for _ in range(num_envs)])


def create_envs_and_agent(
    cfg: DictConfig,
) -> tuple[
    VectorEnv[NDArray, NDArray, NDArray],
    VectorEnv[NDArray, NDArray, NDArray],
    VectorEnv[NDArray, NDArray, NDArray],
    BaseAgent[Any],
]:
    seed_global_rngs(cfg.seed)
    train_env, eval_env, record_env = create_envs(**cfg.env)
    # Resets while the env is built still draw from the global RNGs, so the state after the build would
    # depend on what the build drew; seeding again makes the weights and exploration noise a function of the seed.
    seed_global_rngs(cfg.seed)
    # Gym spaces have their own RNG; the warm-up actions come from it.
    action_space = cast("Space[NDArray]", train_env.action_space)  # pyright: ignore[reportUnknownMemberType]
    observation_space = cast("Space[NDArray]", train_env.observation_space)  # pyright: ignore[reportUnknownMemberType]
    action_space.seed(cfg.seed)

    _, env_info = train_env.reset()
    agent = create_agent(
        observation_space=observation_space,
        action_space=action_space,
        env_info=env_info,
        cfg=cfg.agent,
    )
    return train_env, eval_env, record_env, agent


def run(args: argparse.Namespace) -> None:
    ###############################
    # configs
    ###############################
    cfg = compose_config(args.config_path, args.config_name, args.overrides)
    if int(cfg.num_interaction_steps) < 1:
        raise ValueError(
            f"num_interaction_steps (num_env_steps / num_train_envs) is {cfg.num_interaction_steps}: num_env_steps "
            f"({cfg.num_env_steps}) is below num_train_envs ({cfg.num_train_envs}), "
            "so the loop would not run a single step. "
            "Raise num_env_steps or lower num_train_envs."
        )
    if cfg.env.env_type == "dexmachina" and not args.allow_dirty_dexmachina:
        refuse_dirty_dexmachina()
    if cfg.env.env_type == "dexjoco" and not args.allow_dirty_dexjoco:
        refuse_dirty_dexjoco(cfg.env.worker_python)

    hand_name = getattr(cfg.env, "hand", "unknown_hand") if hasattr(cfg, "env") else "unknown_hand"
    clip_name = getattr(cfg.env, "clip", "unknown_clip") if hasattr(cfg, "env") else "unknown_clip"
    num_train = getattr(cfg, "num_train_envs", 1024)
    num_eval = getattr(cfg, "num_eval_envs", None) or getattr(cfg, "num_eval_episodes", None)
    seed = getattr(cfg, "seed", 0)

    if UniversalLogger is not None:
        UniversalLogger.install(
            algo="flash_sac",
            hand=str(hand_name),
            clip=str(clip_name),
            seed=int(seed),
            num_train_envs=int(num_train),
            num_eval_envs=int(num_eval) if num_eval is not None else None,
        )

    ###############################
    # configuration
    ###############################

    enable_fast_matmul()

    typed_train_env, typed_eval_env, typed_record_env, agent = create_envs_and_agent(cfg)
    # The factory's return type says NumPy, but the DexMachina and DexJoCo envs run on torch tensors.
    # Follow-up: type the factory's return, then drop these casts.
    train_env = cast(Any, typed_train_env)
    eval_env = cast(Any, typed_eval_env)
    record_env = cast(Any, typed_record_env)
    has_nonfinite_guard = isinstance(train_env, (GenesisFlashSACWrapper, DexJocoFlashSACWrapper))

    #############################
    # train
    #############################

    logger = create_logger(cfg)

    # load model if given
    script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    save_path_resolved = cfg.save_path.replace("TIMESTAMP", datetime.now().strftime("%m%d-%H%M%S"))
    save_path_base = script_dir + "/" + save_path_resolved
    if cfg.env.env_type == "dexmachina":
        check_env_step_budget(train_env, int(cfg.num_env_steps))
        refuse_resume_with_fixed_schedule(train_env, cfg.agent_load_path, cfg.buffer_load_path)
        save_run_files(cfg, train_env, Path(save_path_base))
        if isinstance(logger, WandbTrainerLogger):
            save_wandb_run_id(Path(save_path_base), logger.run.id)
    elif cfg.env.env_type == "dexjoco":
        check_env_step_count(int(cfg.num_env_steps), int(cfg.num_train_envs))
        dexjoco_config = DexJocoEnvConfig.from_hydra(
            cast(dict[str, Any], OmegaConf.to_container(cfg.env, resolve=True))
        )
        save_dexjoco_run_files(cfg, dexjoco_config, Path(save_path_base))
        if isinstance(logger, WandbTrainerLogger):
            save_wandb_run_id(Path(save_path_base), logger.run.id)
    if cfg.agent_load_path is not None:
        load_path = os.path.join(script_dir, cfg.agent_load_path)
        agent.load(load_path)
    if cfg.buffer_load_path is not None:
        load_path = os.path.join(script_dir, cfg.buffer_load_path)
        agent.load_replay_buffer(load_path)

    # initial evaluation
    eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
    video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
    logger.update_metric(**eval_info)
    logger.update_metric(**video_info)
    logger.log_metric(step=0)
    logger.reset()

    # start training
    observations, env_infos = train_env.reset()
    actions: Optional[Tensor] = None
    transition: Optional[dict[str, Tensor]] = None
    update_counter = 0
    update_info = {}

    current_epoch = -1

    base_env = getattr(train_env, "env", getattr(train_env, "base_env", train_env))

    # wandb.log needs a W&B run, which only WandbTrainerLogger starts
    curriculum_history_table = None
    if isinstance(logger, WandbTrainerLogger):
        # Initialize a persistent WandB table for transition milestones
        curriculum_history_table = wandb.Table(
            columns=[
                "Step",
                "Epoch",
                "kp",
                "kv",
                "fr",
                "kp_lower",
                "kv_lower",
                "fr_lower",
                "Task Rew",
                "Ep Len",
            ]
        )
    last_logged_gains: Optional[dict[str, float]] = None
    printed = False

    for interaction_step in tqdm.tqdm(range(1, int(cfg.num_interaction_steps + 1)), smoothing=0.1, mininterval=0.5):
        # 1. Update Dexmachina Curriculum
        if hasattr(base_env, "set_curriculum") and getattr(base_env, "use_curriculum", False) is True:
            epoch = curriculum_epoch(interaction_step, cfg.num_interaction_steps, cfg.env.max_epochs)
            if epoch > current_epoch:
                res = base_env.set_curriculum(epoch)
                if epoch <= 2:
                    print(f"[CURRICULUM ACTIVE] Advanced to Epoch {epoch} (reset_tracker={res})")
                current_epoch = epoch
        elif not printed:
            print("Tried to set curriculum, curriculum not implemented.")
            printed=True
        # using env steps simplifies the comparison with the performance reported in the paper.
        env_step = interaction_step * cfg.num_train_envs

        # collect data. use random actions until agent.can_start_training()
        if agent.can_start_training() and transition is not None:
            actions = agent.sample_actions(interaction_step, prev_transition=transition, training=True)
        else:
            actions = warmup_actions(train_env.action_space, cfg.num_train_envs)

        assert actions is not None
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, device=observations.device, dtype=torch.float32)

        next_observations, rewards, terminateds, truncateds, env_infos = train_env.step(actions)

        # Log online tracking and success rate metrics
        metric_payload = {}
        for k in TRACKING_METRICS:
            if k in env_infos:
                metric_payload[k] = env_infos[k]

        if metric_payload:
            logger.update_metric(**metric_payload)

        if "episode_info" in env_infos:
            logger.update_metric(**env_infos["episode_info"])

        for episode_mean in env_infos.get("episode_means", ()):
            logger.update_weighted_metric(episode_mean.metric, episode_mean.mean, episode_mean.episodes)

        episode_ended = terminateds | truncateds
        next_buffer_observations = torch.where(episode_ended[:, None], env_infos["final_obs"], next_observations)

        if getattr(cfg.agent, "bootstrap_on_timeout", True):
            safe_terminateds = terminateds.clone()
            safe_truncateds = truncateds.clone()
        else:
            # Treat truncations as hard terminations to prevent bootstrapping (legacy ablation)
            safe_terminateds = terminateds | truncateds
            safe_truncateds = torch.zeros_like(truncateds)

        transition = {
            "observation": observations,
            "action": actions,
            "reward": rewards,
            "terminated": safe_terminateds,
            "truncated": safe_truncateds,
            "next_observation": next_buffer_observations,
        }
        agent.process_transition(transition)
        transition["next_observation"] = next_observations
        observations = next_observations

        if agent.can_start_training():
            # update network
            # updates_per_interaction_step can be below 1.0
            update_counter += cfg.updates_per_interaction_step
            while update_counter >= 1:
                update_info = agent.update()
                logger.update_metric(**update_info)
                update_counter -= 1

            # evaluation
            if cfg.evaluation_per_interaction_step and interaction_step % cfg.evaluation_per_interaction_step == 0:
                eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
                logger.update_metric(**eval_info)
                if eval_env is train_env:
                    observations, env_infos = train_env.reset()

            # metrics
            if cfg.metrics_per_interaction_step and interaction_step % cfg.metrics_per_interaction_step == 0:
                metrics_info = agent.get_metrics()
                logger.update_metric(**metrics_info)

            # video recording
            if cfg.recording_per_interaction_step and interaction_step % cfg.recording_per_interaction_step == 0:
                video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
                logger.update_metric(**video_info)

            # logging
            if cfg.logging_per_interaction_step and interaction_step % cfg.logging_per_interaction_step == 0:
                curriculum_logs = {}

                if hasattr(base_env, "curriculum") and base_env.curriculum is not None:
                    curr = base_env.curriculum

                    # 1. Populate current gain parameters (Scalar plots)
                    curr_gains = curr.get_current_gains()
                    raw_gains: dict[str, float] = {}
                    for k, v in curr_gains.items():
                        val = float(v.mean().item() if hasattr(v, "mean") else v)
                        curriculum_logs[f"env/{k}"] = val
                        raw_gains[k] = val

                    # 2. Populate pre-registered curriculum progress metrics
                    curriculum_logs["env/curriculum_epoch"] = current_epoch
                    curr_step = getattr(
                        curr,
                        "curriculum_step",
                        getattr(curr, "decay_step", getattr(curr, "step", None)),
                    )
                    if curr_step is not None:
                        curriculum_logs["env/curriculum_step"] = float(curr_step)
                    if hasattr(curr, "env_steps"):
                        curriculum_logs["env/curriculum_env_steps"] = float(curr.env_steps)

                    # 3. Reward gradients
                    if hasattr(curr, "task_grad"):
                        curriculum_logs["env/grad/task"] = float(curr.task_grad)
                    elif hasattr(curr, "grads") and isinstance(curr.grads, dict):
                        grads = cast("dict[str, Any]", curr.grads)  # pyright: ignore[reportUnknownMemberType]
                        for g_name in ["task", "bc", "con", "imi"]:
                            if g_name in grads:
                                curriculum_logs[f"env/grad/{g_name}"] = float(grads[g_name])

                    # 4. Gating thresholds
                    rolling_task_rew = (
                        float(np.mean(cast("list[float]", curr.task_rew_deque)))
                        if hasattr(curr, "task_rew_deque") and len(curr.task_rew_deque) > 0
                        else 0.0
                    )
                    rolling_ep_len = (
                        float(np.mean(cast("list[float]", curr.ep_lens_deque)))
                        if hasattr(curr, "ep_lens_deque") and len(curr.ep_lens_deque) > 0
                        else 0.0
                    )

                    if hasattr(curr, "task_rew_deque") and len(curr.task_rew_deque) > 0:
                        curriculum_logs["env/curriculum_rolling_task_rew"] = rolling_task_rew
                    if hasattr(curr, "ep_lens_deque") and len(curr.ep_lens_deque) > 0:
                        curriculum_logs["env/curriculum_rolling_ep_len"] = rolling_ep_len

                    # 5. Check for Curriculum Update Event
                    if last_logged_gains is None:
                        last_logged_gains = raw_gains.copy()
                    elif raw_gains != last_logged_gains:
                        # Terminal Table Output
                        print("\n" + "=" * 62)
                        print(
                            f" [CURRICULUM UPDATE DETECTED] Epoch {current_epoch} | Step"
                            f" {interaction_step}"
                        )
                        print("=" * 62)
                        print(f"| {'Parameter':<18} | {'Previous':<18} | {'New Value':<18} |")
                        print(f"|{'-' * 20}|{'-' * 20}|{'-' * 20}|")
                        for k in raw_gains:
                            prev_v = f"{last_logged_gains.get(k, 0.0):.4f}"
                            new_v = f"{raw_gains[k]:.4f}"
                            print(f"| {k:<18} | {prev_v:<18} | {new_v:<18} |")
                        print("=" * 62 + "\n")

                        if curriculum_history_table is not None:
                            curriculum_history_table.add_data(  # pyright: ignore[reportUnknownMemberType]
                                interaction_step,
                                current_epoch,
                                raw_gains.get("kp", 0.0),
                                raw_gains.get("kv", 0.0),
                                raw_gains.get("fr", 0.0),
                                raw_gains.get("kp_lower", 0.0),
                                raw_gains.get("kv_lower", 0.0),
                                raw_gains.get("fr_lower", 0.0),
                                rolling_task_rew,
                                rolling_ep_len,
                            )
                            wandb.log({"curriculum/update_table": curriculum_history_table}, step=env_step)

                        last_logged_gains = raw_gains.copy()

                logger.update_metric(**curriculum_logs)
                if has_nonfinite_guard:
                    logger.update_metric(**train_env.nonfinite_guard.take_metrics())
                logger.log_metric(step=env_step)
                logger.reset()
            # checkpointing
            is_last_step = interaction_step == int(cfg.num_interaction_steps)
            if is_last_step or (
                cfg.save_checkpoint_per_interaction_step
                and interaction_step % cfg.save_checkpoint_per_interaction_step == 0
            ):
                save_path = os.path.join(save_path_base, f"step{interaction_step}")
                agent.save(save_path)

            # save buffer
            if cfg.save_buffer_per_interaction_step and interaction_step % cfg.save_buffer_per_interaction_step == 0:
                save_path = os.path.join(save_path_base, f"step{interaction_step}")
                agent.save_replay_buffer(save_path)

    if cfg.env.env_type == "dexmachina":
        check_curriculum_saw_the_trained_steps(train_env, int(cfg.num_interaction_steps))
    elif cfg.env.env_type == "dexjoco":
        check_trained_env_steps(train_env, int(cfg.num_interaction_steps))

    # final evaluation; DexJoCo's plays every test scene of its protocol, under keys of its own
    if cfg.env.env_type == "dexjoco":
        eval_info = evaluate_dexjoco_final(agent, eval_env)
    else:
        eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
    video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
    logger.update_metric(**eval_info)
    logger.update_metric(**video_info)
    # The loop ran at least once: num_interaction_steps >= 1 is checked at the start.
    logger.log_metric(step=env_step)  # pyright: ignore[reportPossiblyUnboundVariable]
    logger.reset()
    if has_nonfinite_guard:
        if isinstance(logger, WandbTrainerLogger):
            logger.run.summary[NONFINITE_REWARD_COUNT_TOTAL_METRIC] = train_env.nonfinite_guard.total()
        mark_training_finished(Path(save_path_base))

    train_env.close()
    eval_env.close()
    record_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_path", type=str, default="./configs")
    parser.add_argument("--config_name", type=str, default="flashSAC_base")
    parser.add_argument("--overrides", action="append", default=[])
    parser.add_argument(
        "--allow-dirty-dexmachina",
        action="store_true",
        help="train although dexmachina has uncommitted changes; for debugging, not for reported numbers",
    )
    parser.add_argument(
        "--allow-dirty-dexjoco",
        action="store_true",
        help="train although dexjoco_env has uncommitted changes or an unpatched simulator; not for reported numbers",
    )
    args = parser.parse_args()
    run(args)
