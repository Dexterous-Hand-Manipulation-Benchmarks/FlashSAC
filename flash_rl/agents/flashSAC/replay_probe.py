"""Replay probe: per age stratum of the replay buffer, how far the critic's prediction is from its TD target.

Diagnostic only. It must leave training as it is: it draws from its own generator, runs every network with the running
statistics of its BatchNorms (training=False, so nothing is updated; training computes the target from batch
statistics), and calls no compiled function, whose other input shape would make it recompile.
"""

from typing import Callable, Optional

import torch

from flash_rl.agents.flashSAC.network import FlashSACActor
from flash_rl.agents.flashSAC.update import _compute_categorical_td_target_eager, _select_min_q_log_probs_eager
from flash_rl.agents.utils.distribution import safe_tanh_log_det_jacobian
from flash_rl.agents.utils.network import Network
from flash_rl.buffers.torch_buffer import TorchUniformBuffer

# fresh: the rows of this many of the newest adds. mid and old: one in this many of the stored rows.
FRESH_ADDS = 16
STRATUM_DIVISOR = 10


def age_strata(write_idx: int, num_rows: int, max_length: int, num_envs: int) -> Optional[dict[str, tuple[int, int]]]:
    """(first row, number of rows) of each age stratum of the FIFO buffer; a stratum runs on from its first row modulo
    max_length. None while the buffer is too small for the three to be disjoint.

    write_idx is the row that the next add writes, num_rows the fill count, num_envs the rows of one add.
    """
    fresh = FRESH_ADDS * num_envs
    size = num_rows // STRATUM_DIVISOR
    mid_age = (num_rows - size) // 2  # ages count from 0, the oldest row; mid is centred on the median
    if size < 1 or mid_age + size > num_rows - fresh:
        return None
    oldest = (write_idx - num_rows) % max_length
    ages = {"fresh": (num_rows - fresh, fresh), "mid": (mid_age, size), "old": (0, size)}
    return {name: ((oldest + age) % max_length, count) for name, (age, count) in ages.items()}


def _uncompiled(net: Network) -> torch.nn.Module:
    return getattr(net.network, "_orig_mod", net.network)  # type: ignore[return-value]


def stratum_metrics(
    batch: dict[str, torch.Tensor],  # prepared like in FlashSACAgent.update
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    gamma: float,
    n_step: int,
    generator: torch.Generator,
) -> dict[str, float]:
    """Signed TD error, KL(projected target || prediction) and predicted Q, means over the rows and both critics.

    The target is the one of update_critic, except for the BatchNorm statistics (see above).
    """
    device = batch["reward"].device
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        # The class's method: the instance attribute of the same name may be compiled, also on the original module.
        mean, std = FlashSACActor.get_mean_and_std(
            _uncompiled(actor), batch["actor_next_observation"], False  # type: ignore[arg-type]
        )
        raw_action = mean + std * torch.randn(mean.shape, generator=generator).to(device)
        next_actions = torch.tanh(raw_action)
        log_prob = torch.distributions.Normal(mean, std).log_prob(raw_action)  # type: ignore[no-untyped-call]
        log_prob = (log_prob - safe_tanh_log_det_jacobian(raw_action)).sum(1)

        next_qs, next_infos = _uncompiled(target_critic)(batch["next_observation"], next_actions, False)
        critic_module = _uncompiled(critic)
        pred_qs, pred_infos = critic_module(batch["observation"], batch["action"], False)

        bin_values = critic_module.predictor.bin_values.flatten()  # type: ignore[union-attr, operator]
        target_probs = _compute_categorical_td_target_eager(
            target_log_probs=_select_min_q_log_probs_eager(next_qs, next_infos["log_prob"]),
            reward=batch["reward"],
            done=batch["terminated"],
            actor_entropy=_uncompiled(temperature)() * log_prob,
            gamma=batch["effective_gamma"] if "effective_gamma" in batch else (gamma**n_step),
            num_bins=len(bin_values),
            min_v=bin_values[0].item(),
            max_v=bin_values[-1].item(),
        )
        td = (target_probs * bin_values).sum(dim=-1) - pred_qs  # (2, B)
        # xlogy: 0 * log 0 = 0 for the bins the target leaves empty.
        kl = (torch.xlogy(target_probs, target_probs) - target_probs * pred_infos["log_prob"]).sum(dim=-1)

    return {"td": td.mean().item(), "kl": kl.mean().item(), "q": pred_qs.mean().item()}


class ReplayProbe:
    def __init__(self, rows: int, seed: int):
        self.rows = rows  # sampled per stratum, with replacement
        self.generator = torch.Generator().manual_seed(seed)

    def metrics(
        self,
        buffer: TorchUniformBuffer,
        prepare_batch: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
        actor: Network,
        critic: Network,
        target_critic: Network,
        temperature: Network,
        gamma: float,
        n_step: int,
    ) -> dict[str, float]:
        # The rows of one add are one per env. Empty only right after a buffer was loaded.
        if not buffer._n_step_transitions:
            return {}
        num_envs = len(buffer._n_step_transitions[-1]["observation"])
        strata = age_strata(buffer._current_idx, len(buffer), buffer._max_length, num_envs)
        if strata is None:
            return {}

        metrics: dict[str, float] = {}
        for stratum, (first, count) in strata.items():
            offsets = torch.randint(0, count, (self.rows,), generator=self.generator)
            idxs = (first + offsets) % buffer._max_length
            # With given indices, sample draws no random numbers and changes nothing in the buffer.
            batch = prepare_batch(buffer.sample(sample_idxs=idxs.numpy()))  # type: ignore[arg-type]
            values = stratum_metrics(
                batch, actor, critic, target_critic, temperature, gamma, n_step, self.generator
            )
            metrics.update({f"flash_sac/probe_{name}_{stratum}": value for name, value in values.items()})
        return metrics
