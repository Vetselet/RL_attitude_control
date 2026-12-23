"""Парные испытания PPO на одинаковых стартах и дообучение из одного архива."""

from copy import copy, deepcopy
from itertools import product

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


VALIDATION_SEEDS = tuple(range(10_000, 10_040))
TEST_SEEDS = tuple(range(20_000, 20_012))


def equilibrium_corrected_action(env, model, action):
    """Сместить команду PPO к моменту удержания цели до вызова защитного фильтра."""
    q_err, omega_rel = env._get_relative_elements()
    theta = 2 * np.arctan2(np.linalg.norm(q_err[1:]), abs(q_err[0]))
    gain = np.exp(-(theta / np.radians(5.0)) ** 2 - (np.linalg.norm(omega_rel) / 0.01) ** 2)
    if gain < np.finfo(float).eps:
        return np.clip(action, -1.0, 1.0)

    # Case 1 видит абсолютный кватернион. Учитываем обе записи одной ориентации.
    target = env.target_quat
    if np.dot(env.state[:4], target) < 0:
        target = -target
    reference = copy(env)
    reference.state = np.r_[target, env._orbital_rate_B(target)]
    reference.wheel_speeds = np.zeros(3)
    # Штатное наблюдение учитывает нормировку скорости и текущий флаг фильтра.
    a0, _ = model.predict(reference._get_obs(), deterministic=True)

    # Требуемая компенсация равна −J·dω/dt при нулевом управляющем моменте.
    # В динамике учитываем фактически накопленный момент маховиков.
    _, acceleration = env._derivatives(reference.state, env.wheel_speeds, np.zeros(3))
    hold = -(env.config["J_B"] @ acceleration) / env.config["max_u_torque"]
    return np.clip(action + gain * (hold - a0), -1.0, 1.0)


def run_episode(env, model, *, seed, scenario=None, corrected=False):
    """Прогнать один манёвр в переданной среде, включая начальное и конечное состояния."""
    obs, _ = env.reset(seed=seed)
    if scenario is not None:
        q = scenario["q_init"]
        env.state = np.r_[q, env._orbital_rate_B(q) + scenario["w_offset"]]
        obs = env._get_obs()

    dt = env.config["dt"]
    samples = []
    episode_return = energy = 0.0
    filter_steps = 0
    terminated = truncated = False
    for step in range(env.max_steps + 1):
        error, rate = env._get_relative_elements()
        sun_angle = env.sun_angle_deg(env.state[:4])
        wheel_speed = np.max(np.abs(env.wheel_speeds))
        samples.append((step * dt, np.linalg.norm(error[1:]), np.linalg.norm(rate),
                        sun_angle, wheel_speed, env._check_constraints()))
        if terminated or truncated or step == env.max_steps:
            break
        action, _ = model.predict(obs, deterministic=True)
        if corrected:
            action = equilibrium_corrected_action(env, model, action)
        obs, reward, terminated, truncated, info = env.step(action)
        applied = info.get("applied_action", action)
        energy += float(np.dot(applied, applied)) * dt
        episode_return += float(reward)
        filter_steps += int(info.get("filter_activated", False))

    times, q_norms, rates, sun, wheels, faults = map(np.asarray, zip(*samples))
    angles = 2 * np.degrees(np.arcsin(np.clip(q_norms, 0.0, 1.0)))
    violation = bool(faults.any())
    # Стабилизация требует непрерывного удержания обоих допусков до конца эпизода.
    outside = np.flatnonzero((angles > 5.0) | (rates > 0.003))
    first = int(outside[-1] + 1) if outside.size else 0
    window_steps = int(np.ceil(5.0 / dt))
    success = (not violation and not terminated and step == env.max_steps
               and first + window_steps <= step)
    metrics = {
        "steps": step,
        "episode_return": episode_return,
        "violation": violation,
        "success": success,
        "settling_time_s": times[first] if success else np.nan,
        "initial_angle_deg": angles[0],
        "steady_angle_deg": angles[-window_steps:].mean(),
        "steady_rate_rad_s": rates[-window_steps:].mean(),
        "peak_rate_rad_s": rates.max(),
        "min_sun_deg": sun.min(),
        "peak_wheel_rpm": wheels.max() * 60 / (2 * np.pi),
        "action_energy": energy,
        "filter_steps": filter_steps,
    }
    return metrics, {"times": times, "q_err_norm": q_norms, "w_err_norm": rates}


def evaluate_starts(env, model, *, seeds, scenarios=None, corrected=False):
    """Оценить одну стратегию на воспроизводимых стартах в отдельной копии среды."""
    test_env = deepcopy(env)
    rows = []
    for seed in seeds:
        metrics, _ = run_episode(test_env, model, seed=seed, corrected=corrected)
        rows.append({"start": f"reset_{seed}", "suite": "random", **metrics})
    for name, scenario in (scenarios or {}).items():
        metrics, _ = run_episode(test_env, model, seed=42, scenario=scenario, corrected=corrected)
        rows.append({"start": name, "suite": "scenario", **metrics})
    if not rows:
        raise ValueError("Для проверки нужен хотя бы один старт.")
    runs = pd.DataFrame(rows)
    runs.insert(0, "controller", "PPO + поправка" if corrected else "PPO")
    return runs


def summarize_runs(runs, group_by):
    """Доли и ошибки считаются по эпизодам, время — по успешным стабилизациям."""
    return runs.groupby(group_by, sort=False, as_index=False).agg(
        episodes=("success", "size"),
        violations=("violation", "sum"),
        successes=("success", "sum"),
        success_rate=("success", "mean"),
        median_angle_deg=("steady_angle_deg", "median"),
        max_angle_deg=("steady_angle_deg", "max"),
        median_settling_s=("settling_time_s", "median"),
    )


def compare_starts(val_env, best_model, scenarios=None, *, seeds=TEST_SEEDS):
    """Сравнить две команды для одних весов, стартов и сценариев."""
    seeds = tuple(seeds)
    runs = pd.concat([
        evaluate_starts(val_env, best_model, seeds=seeds, scenarios=scenarios, corrected=mode)
        for mode in (False, True)
    ], ignore_index=True)
    return summarize_runs(runs, ["suite", "controller"]), runs


def compare_training_seeds(
    val_env,
    model_path,
    train_seeds=(42, 43, 44, 45),
    learning_rates=(3e-4, 3e-5),
    extra_steps=8192,
    scenarios=None,
    *,
    seeds=TEST_SEEDS,
):
    """Для каждой пары seed и постоянного шага заново загрузить общие исходные веса."""
    seeds = tuple(seeds)
    results = []
    for seed, rate in product(train_seeds, learning_rates):
        model = PPO.load(model_path, env=deepcopy(val_env), seed=seed, learning_rate=rate)
        try:
            model.learn(total_timesteps=extra_steps)
            _, runs = compare_starts(val_env, model, scenarios, seeds=seeds)
            results.append(runs.assign(train_seed=seed, learning_rate=rate,
                                       train_steps=model.num_timesteps))
        finally:
            model.get_env().close()
    runs = pd.concat(results, ignore_index=True)
    return summarize_runs(runs, ["train_seed", "learning_rate", "suite", "controller"]), runs
