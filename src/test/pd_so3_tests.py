"""Проверка классического PD из SpacecraftOrbitalEnv. Порядок компонент [w, x, y, z].

После теста 5 в ноутбуке выполните

    from pd_so3_tests import test_pd_so3
    results = test_pd_so3(SpacecraftOrbitalEnv, nominal_config(SPACECRAFT_CONFIG))
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


ANGLE_TOL_DEG = 1.0
RATE_TOL_RAD_S = 1e-3
HOLD_TIME_S = 5.0


def axis_angle_quat(axis, angle_deg):
    """Положительный угол задаётся по правилу правой руки. Ось задана в ОСК."""
    v = np.asarray(axis, dtype=float)
    length = np.linalg.norm(v)
    if v.shape != (3,) or not np.isfinite(length) or length == 0 or not np.isfinite(angle_deg):
        raise ValueError("Нужны ненулевая ось из трёх координат и конечный угол.")
    half = np.deg2rad(angle_deg) / 2
    # Для точного разворота на 180° специально проверяем ветвь q0 == 0.
    w = 0.0 if angle_deg % 360 == 180 else np.cos(half)
    return np.r_[w, np.sin(half) * v / length]


def default_targets():
    """Пять абсолютных целевых ориентаций корпуса относительно ОСК."""
    return {
        "30° · (1, 1, 1)":   axis_angle_quat([1, 1, 1], 30),
        "45° · Z":           axis_angle_quat([0, 0, 1], 45),
        "−90° · Y":          axis_angle_quat([0, 1, 0], -90),
        "120° · (1, −2, −1)": axis_angle_quat([1, -2, -1], 120),
        "180° · X":          axis_angle_quat([1, 0, 0], 180),
    }


def _rotation(q):
    # В SciPy скалярная компонента по умолчанию последняя.
    return Rotation.from_quat(np.roll(np.asarray(q, dtype=float), -1, axis=-1))


def run_pd_case(env_cls, config, target_quat, *, q_start=(1, 0, 0, 0), omega_rel0=(0, 0, 0)):
    """Один полный манёвр. Возвращает метрики и историю, включая t=0.

    Класс среды и параметры физики берутся из ноутбука. Случайный старт
    отключён. Передайте nominal_config(SPACECRAFT_CONFIG) для точной инерции.
    """
    cfg = dict(config, target_quat=target_quat, init_min_angle_deg=0.,
               init_max_angle_deg=0., init_max_omega=0.)
    env = env_cls(config=cfg)  # Одновременно обновляются цель и её сопряжение.
    env.reset(seed=42)
    n = cfg["orbit_velocity_m_s"] / cfg["orbit_radius_m"]
    orbit_rate = np.array([0., n, 0.])
    start = _rotation(q_start)
    omega_rel0 = np.asarray(omega_rel0, dtype=float)
    if omega_rel0.shape != (3,) or not np.isfinite(omega_rel0).all():
        raise ValueError("omega_rel0 должна содержать три конечных числа в рад/с.")
    omega0 = start.inv().apply(orbit_rate) + omega_rel0
    env.state[:] = np.r_[np.roll(start.as_quat(), 1), omega0]
    env.wheel_speeds.fill(0.)

    steps = cfg["max_episode_steps"]
    t = np.arange(steps + 1) * cfg["dt"]
    states = np.empty((steps + 1, 7))
    wheels = np.empty((steps + 1, 3))
    u = np.empty((steps, 3))
    states[0], wheels[0] = env.state, env.wheel_speeds

    # Базовая среда допускает продолжение расчёта после засветки.
    # Так можно раздельно оценить сходимость и безопасность траектории.
    for k in range(steps):
        action = env.classical_control_torque()
        u[k] = np.asarray(action, dtype=float) * cfg["max_u_torque"]
        _, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated), f"Среда остановилась на шаге {k + 1}"
        states[k + 1], wheels[k + 1] = env.state, env.wheel_speeds

    assert all(np.isfinite(a).all() for a in (states, wheels, u)), "В телеметрии есть NaN или Inf."
    q = states[:, :4]
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1., atol=1e-9, rtol=0.)

    # Независимая проверка на SO(3) без вызова _attitude_error регулятора.
    actual = _rotation(q)
    target = _rotation(target_quat)
    angle = np.rad2deg((target.inv() * actual).magnitude())
    omega_rel = states[:, 4:] - actual.inv().apply(orbit_rate)
    rate = np.linalg.norm(omega_rel, axis=1)
    sensor_R = actual.apply(cfg["sensor_axis_B"])
    sun_R = np.asarray(cfg["sun_vector_N"], dtype=float)
    cos_sun = (sensor_R @ sun_R) / (np.linalg.norm(sensor_R, axis=1) * np.linalg.norm(sun_R))
    sun = np.rad2deg(np.arccos(np.clip(cos_sun, -1., 1.)))
    assert np.isfinite(sun).all(), "Проверьте направления на Солнце и оси датчика."

    # Первый отсчёт после последнего выхода из любого допуска.
    outside = np.flatnonzero((angle > ANGLE_TOL_DEG) | (rate > RATE_TOL_RAD_S))
    first = int(outside[-1] + 1) if outside.size else 0
    converged = first < len(t) and t[-1] - t[first] >= HOLD_TIME_S - 1e-10
    sun_ok = sun.min() >= cfg["exclusion_cone_angle_deg"] - 1e-10
    wheel_ok = np.max(np.abs(wheels)) <= cfg["max_wheel_speed_rad_s"]
    torque_ok = np.max(np.abs(u)) <= cfg["max_u_torque"] + 1e-10
    row = {
        "Успех": bool(converged and sun_ok and wheel_ok and torque_ok),
        "Сходимость": bool(converged), "T, с": float(t[first]) if converged else np.nan,
        "Ошибка в конце, °": float(angle[-1]), "Скорость в конце, рад/с": float(rate[-1]),
        "Мин. Солнце, °": float(sun.min()), "Пик, об/мин": float(np.max(np.abs(wheels)) * 30 / np.pi),
        "Засветка": not sun_ok, "Превышение оборотов": not wheel_ok, "Превышение момента": not torque_ok,
    }
    history = dict(t=t, q=q, omega_rel=omega_rel, angle=angle, rate=rate, sun=sun,
                   rpm=wheels * 30 / np.pi, u=u, target_quat=np.array(target_quat, dtype=float))
    return row, history


def test_pd_corner_cases(env_cls, config):
    """Пограничные случаи для геометрии ноутбука с датчиком вдоль X и Солнцем вдоль Y."""
    checks = []

    def maneuver(goal, **kwargs):
        row, h = run_pd_case(env_cls, config, goal, **kwargs)
        assert row["Успех"], f"Цель {goal}, параметры старта {kwargs}, результат {row}"
        return h

    goal = axis_angle_quat([1, -2, -1], 120)
    rest = maneuver(goal, q_start=goal)
    assert rest["angle"].max() < 1e-5 and rest["rate"].max() < 1e-7, "Уход из цели"
    checks.append("КА уже в наклонной целевой ориентации")

    small = maneuver(axis_angle_quat([1, 1, 1], .001))
    assert small["angle"][-1] < small["angle"][0] / 100, "Малая ошибка не уменьшается"
    assert small["angle"].max() < .002, "Лишний разворот при малой ошибке"
    checks.append("Малый угол 0,001°")

    # Две нетривиальные ориентации и начальная скорость по трём осям.
    start = dict(q_start=axis_angle_quat([1, 1, 1], 30), omega_rel0=(.001, -.001, .001))
    pos = maneuver(goal, **start)
    neg = maneuver(-goal, **start)
    diff = (_rotation(pos["q"]).inv() * _rotation(neg["q"])).magnitude()
    np.testing.assert_allclose(diff, 0., atol=1e-9, rtol=0.)
    np.testing.assert_allclose(pos["u"], neg["u"], atol=1e-9, rtol=0.)
    checks.append("Цели q и −q дают одинаковые повороты и команды при ненулевой начальной скорости")

    left = maneuver(axis_angle_quat([1, 0, 0], 179.99))
    right = maneuver(axis_angle_quat([1, 0, 0], 180.01))
    assert left["u"][0, 0] > 0 > right["u"][0, 0], "Проверьте выбор короткого поворота"
    checks.append("Углы 179,99° и 180,01° дают противоположные первые команды по X")

    for label, bad in [
        ("Нулевой кватернион", [0., 0., 0., 0.]),
        ("Неверная размерность", [1., 0., 0.]),
        ("Компонента NaN", [1., np.nan, 0., 0.]),
        ("Цель прямо на Солнце", axis_angle_quat([0, 0, 1], 90)),
    ]:
        with np.testing.assert_raises(ValueError):
            env_cls(config=dict(config, target_quat=bad))
        checks.append(f"{label} отклоняется при создании среды")

    # При X_B вдоль датчика и Солнце вдоль Y_R угол до Солнца равен 90° − поворот по Z.
    boundary = 90. - config["exclusion_cone_angle_deg"]
    env_cls(config=dict(config, target_quat=axis_angle_quat([0, 0, 1], boundary)))
    with np.testing.assert_raises(ValueError):
        env_cls(config=dict(config, target_quat=axis_angle_quat([0, 0, 1], boundary + .01)))
    checks.append("Цель на границе конуса допустима, а на 0,01° внутри отклоняется")
    return checks


def plot_pd_so3(summary, histories):
    """Две шкалы имеют линейный участок внутри допуска и логарифмический выше."""
    palette = ["#087C74", "#3165C4", "#CE611C", "#7947AA", "#B62F57"]
    ink, gray = "#172F46", "#546579"
    fig = plt.figure(figsize=(13, max(7, 2.5 + .85 * len(summary))), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=.07, right=.97, top=.81, bottom=.11,
                          width_ratios=(2.1, 1), hspace=.36, wspace=.14)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    bars = fig.add_subplot(gs[:, 1])
    fig.text(.07, .936, "Разворот к заданной ориентации  ·  классический PD-регулятор",
             fontsize=18, weight="bold", color=ink)
    fig.text(.07, .885, "Зелёная область обозначает допуск. Точка отмечает момент, с которого "
             "оба условия выполняются до конца расчёта.", color=gray, fontsize=11)

    end = next(iter(histories.values()))["t"][-1]
    limits = [ANGLE_TOL_DEG, 1000 * RATE_TOL_RAD_S]
    titles = ["Угол до цели, °", "Относительная угловая скорость, мрад/с"]
    for ax, title, tol in zip(axes, titles, limits):
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=ink, pad=9)
        ax.set_yscale("symlog", linthresh=tol, linscale=.65)
        ax.axhspan(0, tol, color="#E2F3EB", zorder=0)
        ax.axhline(tol, ls="--", lw=1.1, color="#477764")
        ax.set_xlim(0, end)
        ax.grid(axis="both", color="#C4CFD8", alpha=.47, lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=gray, pad=6)
    axes[1].set_xlabel("Время, с", color=gray, labelpad=6)
    bars.set_title("Время стабилизации", loc="left", fontsize=12, weight="bold", color=ink, pad=9)
    bars.set(xlim=(0, end), ylim=(-.55, len(summary) - .38))
    bars.axis("off")

    for i, (name, h) in enumerate(histories.items()):
        color = palette[i % len(palette)]
        ts = summary.loc[name, "T, с"]
        for ax, values in zip(axes, (h["angle"], 1000 * h["rate"])):
            ax.plot(h["t"], values, color=color, lw=2.1)
            if np.isfinite(ts):
                ax.scatter(ts, np.interp(ts, h["t"], values), s=56, c=color,
                           edgecolor="white", lw=1.1, zorder=5)
        y = len(summary) - 1 - i
        bars.text(0, y + .22, name, fontsize=11.5, color=ink, weight="bold")
        label = f"{ts:.1f} с".replace(".", ",") if np.isfinite(ts) else "нет"
        bars.text(end, y + .22, label, fontsize=11.5, ha="right", color=color, weight="bold")
        bars.barh(y, end, height=.15, color="#EAF0F5")
        if np.isfinite(ts):
            bars.barh(y, ts, height=.15, color=color)
    for ax in axes:
        top = max(220, ax.get_ylim()[1])
        ticks = [x for x in [0, 1, 3, 10, 30, 100, 200, 500, 1000] if x <= top]
        ax.set_yticks(ticks, labels=[str(x) for x in ticks])
        ax.set_ylim(0, top)
    bars.text(0, -.49, f"Длительность расчёта  {end:g} с", fontsize=10, color=gray)
    return fig


def test_pd_so3(env_cls, config, targets=None, *, check_corners=True, plot=True):
    """Проверить разные цели из одного старта. targets — словарь имя → [w,x,y,z].

    Возвращает таблицу, телеметрию по целям и список проверок. По умолчанию
    запускаются пять манёвров и пограничные случаи для геометрии ноутбука.
    """
    targets = default_targets() if targets is None else targets
    if not targets:
        raise ValueError("Задайте хотя бы одну ориентацию.")

    rows, histories = {}, {}
    for name, goal in targets.items():
        for other in rows:
            delta = (_rotation(targets[other]).inv() * _rotation(goal)).magnitude()
            assert delta > 1e-10, f"Одинаковые ориентации на SO(3) у целей «{other}» и «{name}»"
        rows[name], histories[name] = run_pd_case(env_cls, config, goal)

    summary = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Цель")
    cols = ["Успех", "T, с", "Ошибка в конце, °", "Скорость в конце, рад/с", "Мин. Солнце, °", "Пик, об/мин"]
    try:
        from IPython.display import display
    except ImportError:
        display = print
    with pd.option_context("display.float_format", lambda x: f"{x:.4g}",
                           "display.width", 140, "display.max_columns", None):
        display(summary[cols])
    if plot:
        plot_pd_so3(summary, histories)
        plt.show()

    failed = summary.loc[~summary["Успех"]]
    assert failed.empty, "Манёвры, не прошедшие проверку\n" + failed.to_string()
    checks = test_pd_corner_cases(env_cls, config) if check_corners else []
    print(f"Успешные манёвры — {len(rows)} из {len(targets)}.")
    if checks:
        print(f"Проверки пограничных случаев пройдены — {len(checks)}.")
    return {"summary": summary, "histories": histories, "corners": checks}
