"""Writes an mp4 per checkpoint of a DexJoCo run: the deterministic policy on a few validation scenes.

Needs MuJoCo to render offscreen. On the GPU server only MUJOCO_GL=egl works (osmesa: libOSMesa is missing; glfw: no
display); scripts/flashsac/render_dexjoco.sh sets it and the uv environment.

Usage, from algorithms/FlashSAC:
    render_dexjoco.py <run directory | step directory> [--last N] [--scenes K] [--out DIR] [--device cuda:0]
"""

import argparse
import dataclasses
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

# isort: split
from eval_dexmachina import build_eval_agent, check_observation_normalizer, checkpoint_step, eval_env_kwargs
from flash_rl.envs.dexjoco import (
    ACTION_BOUND,
    DexJocoEnvConfig,
    DexJocoEvaluator,
    deterministic_policy,
)
from flash_rl.envs.dexjoco_video import RENDER_EVERY_N_STEPS, record_episodes, write_video
from flash_rl.envs.dexmachina import RUN_CONFIG_FILENAME

DEFAULT_LAST = 1
DEFAULT_SCENES = 3
VIDEO_DIRNAME = "videos"
STEP_DIRNAME = re.compile(r"step\d+")


def checkpoint_dirs(path: Path, last: int) -> tuple[Path, list[Path]]:
    """The run directory and its newest `last` checkpoints, oldest first; a step directory names itself."""
    if STEP_DIRNAME.fullmatch(path.name):
        return path.parent, [path]
    steps = sorted((child for child in path.iterdir() if STEP_DIRNAME.fullmatch(child.name)), key=checkpoint_step)
    if not steps:
        raise FileNotFoundError(
            f"{path} has no step<N> checkpoint directories. train.py writes them every "
            "save_checkpoint_per_interaction_step interaction steps (and at the last step); point at a run "
            "directory of a DexJoCo training or at one of its step directories."
        )
    return path, steps[-last:]


def render_run(
    path: Path, last: int, scene_count: int, out: Path | None, device: str, worker_python: str | None
) -> list[Path]:
    from dexjoco_env.pool import DexJocoVecEnv  # noqa: PLC0415  (optional dependency)
    from dexjoco_env.simulation import UpstreamFactory  # noqa: PLC0415

    run_dir, steps = checkpoint_dirs(path, last)
    run_config = cast(DictConfig, OmegaConf.load(run_dir / RUN_CONFIG_FILENAME))
    env_kwargs = cast(dict[str, Any], OmegaConf.to_container(run_config.env, resolve=True))
    env_config = DexJocoEnvConfig.from_hydra(eval_env_kwargs(env_kwargs))
    if worker_python is not None:
        env_config = dataclasses.replace(env_config, worker_python=worker_python)
    agent_config = run_config.agent
    if device.startswith("cpu"):
        agent_config = cast(DictConfig, OmegaConf.merge(agent_config, {"use_amp": False}))
    scenes = DexJocoEvaluator(env_config, device).validation_scenes(scene_count)
    out_dir = out if out is not None else run_dir / VIDEO_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = DexJocoVecEnv(
        UpstreamFactory(env_config.task, env_config.hand, render=True),
        env_config.worker_python,
        1,
        env_config.seed,
        device,
    )
    written: list[Path] = []
    try:
        agent = build_eval_agent(agent_config, pool.obs_dim, pool.action_dim, ACTION_BOUND, device)
        policy = deterministic_policy(agent, 1)
        for step_dir in steps:
            check_observation_normalizer(step_dir, bool(agent_config.normalize_observation))
            agent.load(str(step_dir))
            episodes = record_episodes(pool, policy, scenes)
            successes = sum(episode.result.success for episode in episodes)
            video = out_dir / f"{step_dir.name}_success{successes}of{len(episodes)}.mp4"
            fps = 1.0 / (pool.spec.control_dt * RENDER_EVERY_N_STEPS)
            frame_count = write_video(episodes, video, fps, step_dir.name)
            print(f"[SUCCESS] {video}: {frame_count} frames, {successes}/{len(episodes)} scenes solved")
            written.append(video)
    finally:
        pool.close()
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "path", type=Path, help="a DexJoCo run directory (renders its newest checkpoints) or one step<N>"
    )
    parser.add_argument(
        "--last", type=int, default=DEFAULT_LAST, help="render the newest N checkpoints of a run directory"
    )
    parser.add_argument("--scenes", type=int, default=DEFAULT_SCENES, help="validation scenes per video")
    parser.add_argument(
        "--out", type=Path, default=None, help=f"output directory (default: <run directory>/{VIDEO_DIRNAME})"
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--worker-python", default=None, help="interpreter of the simulator environment, if not the run's"
    )
    args = parser.parse_args(argv)
    render_run(args.path.resolve(), args.last, args.scenes, args.out, args.device, args.worker_python)


if __name__ == "__main__":
    main()
