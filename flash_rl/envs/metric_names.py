"""The W&B names of the metrics the DexMachina and DexJoCo adapters report, in one place.

The prefixes are the namespaces FlashSAC's logger forwards (LOGGED_PREFIXES in flash_rl/common/logger.py).
"""

TRAIN_PREFIX = "train/"
EVAL_PREFIX = "eval/"
# dexmachina's and dexjoco's log keys are unprefixed (pos_dist, task_rew); the logger forwards only mapped and
# prefixed keys.
ENV_PREFIX = "env/"

# A per-env value in dexmachina's log is reported as its mean under the key itself and these suffixed statistics.
STD_SUFFIX = "_std"
MIN_SUFFIX = "_min"
MAX_SUFFIX = "_max"
NONFINITE_FRAC_SUFFIX = "_nonfinite_frac"

# DexMachina: names under which the wrapper reports TrackingErrors in its infos; train.py logs them for the training
# env, so they must not use the eval/ prefix of evaluate()'s own success rates.
SUCCESS_2CM_METRIC = f"{TRAIN_PREFIX}success_2cm"
SUCCESS_5CM_METRIC = f"{TRAIN_PREFIX}success_5cm"
POS_DIST_METRIC = f"{ENV_PREFIX}pos_dist"
ROT_DIST_METRIC = f"{ENV_PREFIX}rot_dist"
ARTI_DIST_METRIC = f"{ENV_PREFIX}arti_dist"
KEYPOINT_DIST_METRIC = f"{ENV_PREFIX}keypoint_dist"
TRACKING_METRICS = (
    SUCCESS_2CM_METRIC,
    SUCCESS_5CM_METRIC,
    POS_DIST_METRIC,
    ROT_DIST_METRIC,
    ARTI_DIST_METRIC,
    KEYPOINT_DIST_METRIC,
)

# Both adapters: what the non-finite reward guard (flash_rl/envs/nonfinite_reward.py) counted per logging interval,
# the running total, and the share of env steps (envs x steps) that ended an episode as a NaN state. DexJoCo's
# nan_rate below is a different quantity: the share of the ended episodes that ended as a NaN state.
NONFINITE_REWARD_COUNT_METRIC = f"{TRAIN_PREFIX}nonfinite_reward_count"
NONFINITE_REWARD_FRAC_METRIC = f"{TRAIN_PREFIX}nonfinite_reward_frac"
NONFINITE_REWARD_COUNT_TOTAL_METRIC = f"{TRAIN_PREFIX}nonfinite_reward_count_total"
NAN_END_FRAC_METRIC = f"{TRAIN_PREFIX}nan_end_frac"

# DexJoCo: names under which the wrapper reports the ended episodes. They follow DexMachina's train/ and env/
# convention. Not success_rate or eval/success_5cm: the benchmark logger maps those to DexMachina's metrics.
SUCCESS_METRIC = f"{TRAIN_PREFIX}success"
EPISODE_LENGTH_METRIC = f"{TRAIN_PREFIX}ep_length"
NAN_RATE_METRIC = f"{TRAIN_PREFIX}nan_rate"  # per ended episode; nan_end_frac above is per env step
RETURN_METRIC = f"{TRAIN_PREFIX}return"  # sum of the rewards the agent trains on, per ended episode
# Evaluation metrics: the dexjoco ones are not mapped to DexMachina's metrics by the benchmark logger (success_rate,
# eval/success_5cm are); return and length use the shared names.
EVAL_SUCCESS_METRIC = f"{EVAL_PREFIX}dexjoco_success"
EVAL_SUCCESS_CI_LOW_METRIC = f"{EVAL_PREFIX}dexjoco_success_ci_low"
EVAL_SUCCESS_CI_HIGH_METRIC = f"{EVAL_PREFIX}dexjoco_success_ci_high"
EVAL_RETURN_METRIC = f"{EVAL_PREFIX}return"
EVAL_EPISODE_LENGTH_METRIC = f"{EVAL_PREFIX}ep_length"
EVAL_DIVERGED_METRIC = f"{EVAL_PREFIX}diverged"
# Appended to the evaluation metrics of the final evaluation, which has its own keys.
FINAL_METRIC_SUFFIX = "_final"
