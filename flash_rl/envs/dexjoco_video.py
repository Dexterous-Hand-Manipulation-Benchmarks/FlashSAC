"""Videos of a checkpoint playing validation scenes deterministically, to spot behaviour that scores without solving."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import imageio
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dexjoco_env.eval_protocol import EvalScene
    from dexjoco_env.evaluation import EpisodeResult, Policy
    from dexjoco_env.pool import DexJocoVecEnv

# A frame every second control step keeps the file small; the video then plays at real time with half the fps.
RENDER_EVERY_N_STEPS = 2
CAPTION_ORIGIN_PX = (8, 24)
CAPTION_FONT_SCALE = 0.6
CAPTION_THICKNESS = 2
CAPTION_COLOUR = (255, 255, 0)  # RGB
CAPTION_OUTLINE_COLOUR = (0, 0, 0)
CAPTION_OUTLINE_EXTRA_THICKNESS = 2


@dataclass(frozen=True, slots=True)
class RecordedEpisode:
    frames: tuple[NDArray[np.uint8], ...]  # the states at steps 0, n, 2n, ... (n = RENDER_EVERY_N_STEPS) before the end
    result: "EpisodeResult"


def record_episodes(
    pool: "DexJocoVecEnv", policy: "Policy", scenes: "Sequence[EvalScene]"
) -> tuple[RecordedEpisode, ...]:
    """Plays each scene once, rendering env 0 of `pool`, whose factory must build simulations that render."""
    from dexjoco_env.evaluation import evaluate  # noqa: PLC0415  (optional dependency)

    frames: dict[int, list[NDArray[np.uint8]]] = {index: [] for index in range(len(scenes))}
    steps = [0] * len(scenes)

    def render_state(worker_id: int, scene_index: int) -> None:
        if steps[scene_index] % RENDER_EVERY_N_STEPS == 0:
            frames[scene_index].append(pool.render(worker_id))
        steps[scene_index] += 1

    result = evaluate(pool, policy, scenes, before_step=render_state)
    return tuple(RecordedEpisode(tuple(frames[index]), episode) for index, episode in enumerate(result.episodes))


def caption(frame: NDArray[np.uint8], text: str) -> NDArray[np.uint8]:
    """A copy of the frame with the text in its top left corner, outlined to read on any background."""
    captioned = frame.copy()
    for colour, thickness in (
        (CAPTION_OUTLINE_COLOUR, CAPTION_THICKNESS + CAPTION_OUTLINE_EXTRA_THICKNESS),
        (CAPTION_COLOUR, CAPTION_THICKNESS),
    ):
        cv2.putText(  # pyright: ignore[reportUnknownMemberType]
            captioned, text, CAPTION_ORIGIN_PX, cv2.FONT_HERSHEY_SIMPLEX, CAPTION_FONT_SCALE, colour, thickness
        )
    return captioned


def write_video(episodes: Sequence[RecordedEpisode], path: Path, fps: float, label: str) -> int:
    """One mp4 with the episodes one after the other, each frame captioned with its scene, outcome and return.

    Returns the number of frames written.
    """
    frame_count = 0
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264")  # pyright: ignore[reportUnknownMemberType]
    try:
        for number, episode in enumerate(episodes, start=1):
            outcome = "SUCCESS" if episode.result.success else episode.result.end_cause.name
            text = f"{label} scene {number}/{len(episodes)} {outcome} return {episode.result.episode_return:.2f}"
            for frame in episode.frames:
                writer.append_data(caption(frame, text))  # pyright: ignore[reportUnknownMemberType]
                frame_count += 1
    finally:
        writer.close()
    return frame_count
