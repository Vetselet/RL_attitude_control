"""PPO training and checkpoint selection using fixed physical validation runs."""

import copy
import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

if __package__:
    from .ppo_seed_check import TEST_SEEDS, VALIDATION_SEEDS, evaluate_starts
else:
    from ppo_seed_check import TEST_SEEDS, VALIDATION_SEEDS, evaluate_starts


def linear_schedule(progress_remaining):
    """Decrease the learning rate from 3e-4 to 3e-5 over training."""
    progress = float(np.clip(progress_remaining, 0.0, 1.0))
    return 3e-5 + (3e-4 - 3e-5) * progress


class ValidationCheckpointCallback(BaseCallback):
    """Evaluate each candidate on the same initial conditions after PPO updates."""

    def __init__(self, eval_env, run_dir, seeds, eval_freq):
        super().__init__()
        self.eval_env = eval_env
        self.run_dir = Path(run_dir)
        self.seeds = tuple(seeds)
        self.eval_freq = eval_freq
        self.next_evaluation = eval_freq
        self.evaluation_steps = []
        self.evaluations = []
        self.best_rank = None
        self.best_summary = None

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # A rollout starts after the preceding PPO update has completed.
        if self.num_timesteps >= self.next_evaluation:
            self._evaluate_checkpoint()
            self.next_evaluation = (self.num_timesteps // self.eval_freq + 1) * self.eval_freq

    def _on_training_end(self):
        self._evaluate_checkpoint()

    def _evaluate_checkpoint(self):
        step = self.num_timesteps
        if self.evaluation_steps and step == self.evaluation_steps[-1]:
            return

        runs = evaluate_starts(self.eval_env, self.model, seeds=self.seeds)
        successful_runs = runs[runs["success"]]
        summary = {
            "best_step": step,
            "n_validation": len(runs),
            "violations": int(runs["violation"].sum()),
            "successes": len(successful_runs),
            "success_rate": float(runs["success"].mean()),
            "mean_steady_angle_deg": float(runs["steady_angle_deg"].mean()),
            "mean_settling_time_s": float(successful_runs["settling_time_s"].mean()),
            "mean_reward": float(runs["episode_return"].mean()),
        }
        # Lower is better for each key. Missing settling times cannot win a tie.
        rank = (
            summary["violations"],
            -summary["successes"],
            np.nan_to_num(summary["mean_steady_angle_deg"], nan=np.inf),
            np.nan_to_num(summary["mean_settling_time_s"], nan=np.inf),
        )
        is_best = self.best_rank is None or rank < self.best_rank
        if is_best:
            self.model.save(self.run_dir / "best_model.zip")
            self.best_rank = rank
            self.best_summary = summary

        self.evaluation_steps.append(step)
        self.evaluations.append(runs)
        self._save_evaluations()

        row = {"step": step, **{key: value for key, value in summary.items() if key != "best_step"}}
        row["is_best"] = is_best
        with (self.run_dir / "validation_results.csv").open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if len(self.evaluation_steps) == 1:
                writer.writeheader()
            writer.writerow(row)

    def _save_evaluations(self):
        columns = {
            "results": "episode_return",
            "ep_lengths": "steps",
            "violation": "violation",
            "success": "success",
            "steady_angle_deg": "steady_angle_deg",
            "settling_time_s": "settling_time_s",
        }
        arrays = {
            key: np.stack([runs[column].to_numpy() for runs in self.evaluations])
            for key, column in columns.items()
        }
        np.savez(
            self.run_dir / "evaluations.npz",
            timesteps=np.asarray(self.evaluation_steps),
            validation_seeds=np.asarray(self.seeds),
            **arrays,
        )


def train_ppo(
    env,
    hyperparams,
    run_dir,
    *,
    seed,
    total_timesteps,
    eval_freq=10240,
    validation_seeds=VALIDATION_SEEDS,
    plot_callback=None,
):
    """Train a new PPO model and save its best and final weights in an empty run directory.

    Evaluations occur at the first completed PPO update on or after each
    ``eval_freq`` interval, and once after the final update. All candidates
    use the same fixed validation seeds, independent of the training environment.
    """
    validation_seeds = tuple(validation_seeds)
    if not validation_seeds or len(set(validation_seeds)) != len(validation_seeds):
        raise ValueError("Validation seeds must form a non-empty set of unique seeds.")
    if set(validation_seeds) & set(TEST_SEEDS):
        raise ValueError("Validation and held-out test seeds must be distinct.")
    if seed in validation_seeds or seed in TEST_SEEDS:
        raise ValueError("Training seed must be distinct from validation and test seeds.")
    if total_timesteps <= 0 or eval_freq <= 0:
        raise ValueError("total_timesteps and eval_freq must be positive.")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise FileExistsError(f"Training directory is not empty: {run_dir}")
    # Reserve the run directory before creating a monitor or saving weights.
    (run_dir / "validation_results.csv").touch(exist_ok=False)

    eval_env = type(env)(config=copy.deepcopy(env.config), reward_config=copy.deepcopy(env.reward_config))
    monitored_env = Monitor(env, str(run_dir / "monitor.csv"))
    checkpoint_callback = ValidationCheckpointCallback(eval_env, run_dir, validation_seeds, eval_freq)
    callbacks = [checkpoint_callback]
    if plot_callback is not None:
        callbacks.append(plot_callback)

    try:
        model = PPO(env=monitored_env, seed=seed, **hyperparams)
        model.learn(total_timesteps=total_timesteps, callback=callbacks)
        model.save(run_dir / "final_model.zip")
        return checkpoint_callback.best_summary
    finally:
        monitored_env.close()
        eval_env.close()
