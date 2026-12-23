"""3D-анимация ориентации космического аппарата в орбитальных осях.

Сразу после теста 5, до теста 5А, выполните

    from sun_stress_3d import animate_pd_test5
    pd_gif = animate_pd_test5(env_sc_test5, q_init, omega_init, actions_hist)

После таблицы тестовых сценариев RL можно сохранить все четыре GIF одним вызовом

    from sun_stress_3d import animate_rl_scenarios
    gifs = animate_rl_scenarios(val_env, best_model, test_scenarios)

Для отдельного сценария укажите его номер из test_scenarios

    from sun_stress_3d import animate_rl_scenario
    gif_path = animate_rl_scenario(val_env, best_model, test_scenarios, scenario=2)

Прежний вызов animate_sun_stress для сценария 4 также работает.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager


def animate_rl_scenarios(
    val_env,
    best_model,
    test_scenarios,
    scenarios=(1, 2, 3, 4),
    *,
    output_dir=".",
    seed=42,
    step=2,
    speed=2.0,
    fast_after=36.0,
    show=True,
    action_correction=None,
):
    """Создаёт по одной GIF для каждого выбранного сценария RL.

    По умолчанию обрабатывает все четыре сценария, включая «Стресс-кувырок к Солнцу».
    Чтобы выбрать часть сценариев, передайте, например, scenarios=(2, 4).
    Номер соответствует префиксу ключа в test_scenarios, поэтому порядок
    элементов словаря не важен.

    Возвращает словарь путей. Например, gifs[4] — путь к анимации стресс-кувырка.
    Каждый прогон выполняется на отдельной копии среды с одним и тем же seed.
    Параметры показа описаны в animate_rl_scenario.
    """
    directory = Path(output_dir).expanduser()
    if isinstance(scenarios, (int, np.integer)):
        scenarios = (scenarios,)
    numbers = tuple(dict.fromkeys(scenarios))
    if not numbers:
        raise ValueError("Укажите хотя бы один номер сценария RL.")
    for number in numbers:
        _scenario_key(test_scenarios, number)

    paths = {}
    for number in numbers:
        paths[number] = animate_rl_scenario(
            val_env, best_model, test_scenarios, scenario=number,
            filename=directory / f"rl_scenario_{number}.gif",
            seed=seed, step=step, speed=speed, fast_after=fast_after, show=show,
            action_correction=action_correction,
        )
    return paths


def animate_rl_scenario(
    val_env,
    best_model,
    test_scenarios,
    scenario=1,
    *,
    filename=None,
    seed=42,
    step=2,
    speed=2.0,
    fast_after=36.0,
    show=True,
    action_correction=None,
) -> Path:
    """Воспроизводит один сценарий с уже загруженной моделью и возвращает путь к GIF.

    Передайте val_env, best_model и test_scenarios из ячейки с тестами RL.
    scenario — номер сценария, например 2 для разворота на 180°.
    filename — путь к файлу. По умолчанию имя содержит номер сценария.
    seed задаёт инициализацию среды. Команды модели выбираются детерминированно.
    action_correction(env, model, action) корректирует команду перед шагом среды.
    step меняет частоту выборки кадров, сохраняя исходный шаг интегрирования.
    speed задаёт ускорение показа. После fast_after секунд оно утраивается.
    Для масштаба 1:1 задайте speed=1, fast_after=None. При show=False
    GIF сохраняется без вывода в ячейке. Повторный запуск заменяет файл.
    """
    path = _gif_path(f"rl_scenario_{scenario}.gif" if filename is None else filename)
    h = rl_scenario_history(val_env, best_model, test_scenarios, scenario, seed=seed,
                            action_correction=action_correction)
    print(h["title"])
    return _save_animation(h, path, step, speed, fast_after, show)


def animate_pd_test5(
    env_sc_test5,
    q_init,
    omega_init,
    actions_hist,
    *,
    filename="pd_test5_3d.gif",
    step=2,
    speed=2.0,
    fast_after=24.0,
    show=True,
) -> Path:
    """Воспроизводит манёвр классического PD-регулятора из теста 5.

    Передайте переменные из ячейки теста без изменений.
    env_sc_test5 — среда с параметрами аппарата и целевой ориентацией.
    q_init — начальный кватернион [q0, q1, q2, q3].
    omega_init — начальная абсолютная угловая скорость в ССК, рад/с.
    actions_hist — массив моментов формы (число шагов, 3) в Н·м.

    Полные кватернионы восстанавливаются по записанным командам на копии
    среды с нулевыми начальными оборотами маховиков, как в тесте 5.
    Функция сохраняет GIF и возвращает путь. При show=True выводит её в Jupyter.
    step задаёт шаг выборки кадров, speed — ускорение показа. После fast_after
    секунд ускорение утраивается. Для масштаба 1:1 задайте speed=1, fast_after=None.
    """
    path = _gif_path(filename)
    history = pd_test5_history(env_sc_test5, q_init, omega_init, actions_hist)
    return _save_animation(history, path, step, speed, fast_after, show)


def animate_sun_stress(
    val_env,
    best_model,
    test_scenarios,
    *,
    filename="sun_stress_3d.gif",
    seed=42,
    step=2,
    speed=2.0,
    fast_after=24.0,
    show=True,
) -> Path:
    """Запускает четвёртый сценарий, сохраняет GIF и возвращает путь к файлу.

    Обязательные аргументы берутся из ячейки с тестовыми сценариями.
    val_env — среда проверки. Манёвр воспроизводится в её отдельной копии.
    best_model — обученная модель с методом predict.
    test_scenarios — словарь сценариев с начальными q_init и w_offset.

    filename задаёт путь к GIF. При повторном запуске файл заменяется.
    seed задаёт начальное состояние генератора случайных чисел среды.
    step задаёт шаг выборки кадров и не меняет интегрирование.
    speed задаёт ускорение показа. После fast_after секунд оно утраивается.
    Для показа в реальном времени задайте speed=1, fast_after=None.
    При show=False файл сохраняется без вывода в Jupyter.
    """
    path = _gif_path(filename)
    history = sun_stress_history(val_env, best_model, test_scenarios, seed=seed)
    return _save_animation(history, path, step, speed, fast_after, show)


def _gif_path(filename):
    path = Path(filename).expanduser()
    if path.suffix.lower() != ".gif":
        raise ValueError("Укажите имя файла с расширением .gif")
    return path


def _save_animation(history, path, step, speed, fast_after, show):
    path.parent.mkdir(parents=True, exist_ok=True)
    draw_sun_stress(history, filename=path, step=step, speed=speed, fast_after=fast_after)

    if show:
        from IPython.display import Image as NotebookImage, display

        display(NotebookImage(filename=str(path), format="gif"))
    return path


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Для нормировки нужен ненулевой вектор с конечными компонентами.")
    return vector / norm


def _axes_in_orbit(q):
    """Столбцы матрицы — оси корпуса в ОСК для q = [q0, q1, q2, q3]."""
    q = _unit(q)
    q0, qv = q[0], q[1:]
    # Формула Родрига из ноутбука сразу для трёх единичных векторов.
    basis = np.eye(3)
    rotated = basis + 2.0 * np.cross(qv, np.cross(qv, basis) + q0 * basis)
    return rotated.T


def pd_test5_history(env_sc_test5, q_init, omega_init, actions_hist):
    """Восстанавливает ориентацию при t=0 и после каждого шага теста 5."""
    q = np.asarray(q_init, dtype=float)
    omega = np.asarray(omega_init, dtype=float)
    torques = np.asarray(actions_hist)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-8):
        raise ValueError("q_init должен быть единичным кватернионом из теста 5.")
    if omega.shape != (3,) or not np.isfinite(omega).all():
        raise ValueError("Передайте три компоненты omega_init в рад/с.")
    if torques.ndim != 2 or torques.shape[1] != 3 or len(torques) == 0 or not np.isfinite(torques).all():
        raise ValueError("Ожидается непустой массив actions_hist формы (N, 3) в Н·м.")

    env = deepcopy(env_sc_test5)
    # Сохраняем фактическую инерцию этого испытания. Случайный reset не нужен.
    env.current_step = 0
    env.state = np.r_[q, omega]
    env.wheel_speeds.fill(0.0)
    # В тесте сохранены физические моменты. Метод step принимает команды в [-1, 1].
    u_max = env.config["max_u_torque"]
    if not np.isfinite(u_max) or u_max <= 0:
        raise ValueError("max_u_torque должен быть положительным числом.")
    commands = torques / u_max
    if np.max(np.abs(commands)) > 1.0 + 1e-6:
        raise ValueError("Проверьте единицы actions_hist. Ожидаются моменты теста 5 в Н·м.")

    history = _record_history(env, len(commands), lambda k, obs: commands[k])
    history["controller"] = "PD"
    return history


def sun_stress_history(val_env, best_model, test_scenarios, *, seed=42):
    """Прежний интерфейс сценария 4 с тем же заголовком анимации."""
    name = _scenario_key(test_scenarios, 4)
    return _rl_history(val_env, best_model, test_scenarios[name], seed)


def _scenario_key(test_scenarios, number):
    if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or number < 1:
        raise ValueError("Укажите целый положительный номер сценария.")
    keys = [key for key in test_scenarios if str(key).strip().startswith(f"{number}.")]
    if len(keys) != 1:
        raise KeyError(f"В test_scenarios нужен ровно один ключ с префиксом «{number}.».")
    return keys[0]


def rl_scenario_history(val_env, best_model, test_scenarios, scenario=1, *, seed=42,
                        action_correction=None):
    """Сохраняет начальное состояние и результат каждого шага вплоть до конца эпизода."""
    name = _scenario_key(test_scenarios, scenario)
    history = _rl_history(val_env, best_model, test_scenarios[name], seed, action_correction)
    history["scenario"] = int(scenario)
    history["title"] = f"RL · Сценарий {name}"
    return history


def _rl_history(val_env, best_model, params, seed, action_correction=None):
    env = deepcopy(val_env)
    env.reset(seed=seed)
    q = np.array(params["q_init"], dtype=float)
    offset = np.asarray(params["w_offset"], dtype=float)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-8):
        raise ValueError("Для сценария нужен единичный кватернион q_init.")
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Для сценария нужны три компоненты w_offset в рад/с.")
    env.state = np.r_[q, env._orbital_rate_B(q) + offset]

    def policy_action(k, obs):
        action, _ = best_model.predict(obs, deterministic=True)
        if action_correction is not None:
            action = action_correction(env, best_model, action)
        return action

    return _record_history(env, env.max_steps, policy_action)


def _record_history(env, steps, get_action):
    """Собирает одни и те же физические величины для PD и PPO."""
    obs = env._get_obs()
    cfg = env.config

    sun = _unit(cfg["sun_vector_N"])  # В этой модели компоненты заданы в ОСК.
    sensor = _unit(cfg["sensor_axis_B"])
    goal = _axes_in_orbit(env.target_quat)
    data = []
    active = done = False
    for k in range(steps + 1):
        q = env.state[:4].copy()
        err, omega_rel = env._get_relative_elements()
        angle_error = np.degrees(2 * np.arctan2(np.linalg.norm(err[1:]), abs(err[0])))
        data.append((k * cfg["dt"], q, _axes_in_orbit(q), env.sun_angle_deg(q), angle_error,
                     np.linalg.norm(omega_rel), active))
        if done or k == steps:
            break
        obs, _, terminated, truncated, info = env.step(get_action(k, obs))
        active = bool(info.get("filter_activated", False))
        done = terminated or truncated

    t, qs, body, theta, error, rate, flags = map(np.asarray, zip(*data))
    sight = body @ sensor
    # Проверяем рисунок независимо от вычисления углов в среде.
    cos_sun = np.sum(sight * sun, axis=1)
    np.testing.assert_allclose(np.degrees(np.arccos(np.clip(cos_sun, -1, 1))), theta, atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(body), 1., atol=1e-10)
    cos_error = (np.trace(goal.T @ body, axis1=1, axis2=2) - 1.) / 2.
    np.testing.assert_allclose(np.degrees(np.arccos(np.clip(cos_error, -1, 1))), error, atol=3e-6)
    return dict(t=t, q=qs, B=body, D=goal, sun=sun, sensor=sensor, sight=sight,
                angle=theta, error=error, omega_rel=rate, shield=flags,
                limit=float(cfg["exclusion_cone_angle_deg"]))


def draw_sun_stress(h, filename="sun_stress_3d.gif", step=2, speed=2., fast_after=24.):
    """Ортографическая проекция 3D-сцены. Время в кадре берётся из симуляции.

    step задаёт шаг выборки кадров, speed — ускорение показа. С момента
    fast_after ускорение утраивается. Для показа 1:1 задайте speed=1, fast_after=None.
    """
    W, H, S = 1280, 800, 2   # S — сглаживание при отрисовке
    t, theta, error = h["t"], h["angle"], h["error"]
    if len(t) < 2 or not isinstance(step, (int, np.integer)) or step < 1 or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Проверьте длину траектории, шаг показа и скорость воспроизведения.")
    if fast_after is not None and (not np.isfinite(fast_after) or fast_after < 0):
        raise ValueError("fast_after должен быть неотрицательным числом секунд или None.")
    sun, goal, limit = h["sun"], h["D"], h["limit"]
    near = int(theta.argmin())
    is_pd = h.get("controller") == "PD"
    scenario = h.get("scenario")
    wide_view = scenario in (2, 3)
    has_filter = bool(np.any(h["shield"]))
    inside = theta < limit - 1e-10
    transitions = np.flatnonzero(inside[1:] != inside[:-1]) + 1
    intervals = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
    sun_y = np.allclose(sun, [0., 1., 0.])
    sensor_x = np.allclose(h["sensor"], [1., 0., 0.])
    bg, text, dim, grid = "#0A1323", "#F0F6FF", "#9FAFC5", "#253850"
    R, B, D = "#B7C7DE", "#45D9FF", "#68E5A3"
    gold, danger = "#FFCC55", "#FF6979"

    # Камера неподвижна на протяжении всего манёвра. Для больших разворотов
    # выбираем ракурс, в котором оси реже перекрывают друг друга в проекции.
    angles_deg, origin, scale = (38., 47.), (413., 483.), 303.
    if is_pd:
        angles_deg, origin, scale = (42., 13.), (415., 448.), 274.
    elif wide_view:
        angles_deg = (-30., 39.) if scenario == 2 else (148., 43.)
        origin, scale = (402., 453.), 263.
    az, elev = np.radians(angles_deg)
    a = np.array([np.cos(az), np.sin(az)])
    M = np.eye(3)
    M[:2, :2] += (np.sin(elev)-1) * np.outer(a, a)
    M[:2, 2] = -np.cos(elev) * a
    M[2, :2], M[2, 2] = np.cos(elev)*a, np.sin(elev)
    center = np.array(origin)
    def proj(xyz):
        return center + (np.asarray(xyz) @ M[:2].T) * [scale, -scale]

    def point(p):
        return tuple(np.rint(S * np.asarray(p)).astype(int))
    def path(p):
        return list(map(tuple, np.rint(S * np.array(p)).astype(int)))
    def line(p, color, width=1):
        pen.line(path(p), fill=color, width=round(width*S), joint="curve")
    def polygon(p, color, edge=None, width=1):
        pen.polygon(path(p), fill=color, outline=edge, width=round(width*S))
    def circle(p, radius, color, edge=None, width=1):
        p = np.asarray(p)
        pen.ellipse([point(p-radius), point(p+radius)], fill=color, outline=edge, width=round(width*S))

    font_paths = [font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=w))
                  for w in ("normal", "bold")]
    @lru_cache(None)
    def font(n, bold):
        return ImageFont.truetype(font_paths[int(bold)], n*S)
    def label(p, value, size=17, color=text, bold=False, anchor="lm", halo=0):
        pen.text(point(p), value, font=font(size, bold), anchor=anchor, fill=color,
                 stroke_width=int(halo*S), stroke_fill=bg)
    def num(x):
        return f"{x:.1f}".replace(".", ",")
    def degrees(x):
        # Возле границы 29,99° и 30,02° при округлении до десятых выглядят одинаково.
        digits = 2 if is_pd or scenario is not None else 1
        if digits == 2 and min(abs(x), abs(x-limit)) < 0.005:
            digits = 3
        return f"{x:.{digits}f}°".replace(".", ",")
    def axis_label(p, name, frame, color):
        label(p, name, 22, color, True, "mm", 2)
        label(np.asarray(p)+[13, 7], frame, 13, color, True, "mm", 1.5)
    def arrow(p, q, color, width=3, dashed=False):
        p, q = np.asarray(p), np.asarray(q)
        d = q - p
        length = np.linalg.norm(d)
        if length < 2:
            return
        d = d / length
        r = np.array([-d[1], d[0]])
        tip = min(12+width, length/3)
        if dashed:
            for z in np.arange(0., length-tip, 15.):
                line([p+z*d, p+min(z+9., length-tip+1)*d], color, width)
        else:
            line([p, q-(tip-2)*d], color, width)
        polygon([q, q-tip*d+.40*tip*r, q-tip*d-.40*tip*r], color)

    def perpendicular(v):
        n = np.cross(v, np.eye(3)[np.argmin(np.abs(v))])
        return n / np.linalg.norm(n)
    def arc(u, v, radius):
        phi = np.arccos(np.clip(u @ v, -1, 1))
        n = v-(v @ u)*u
        n = n/np.linalg.norm(n) if np.linalg.norm(n) > 1e-10 else perpendicular(u)
        angles = np.linspace(0, phi, 64)[:, None]
        return proj(radius * (np.cos(angles)*u + np.sin(angles)*n))

    # Неподвижная часть сцены. Красный конус строится в 3D вокруг направления на Солнце.
    base = Image.new("RGB", (W*S, H*S), bg)
    pen = ImageDraw.Draw(base, "RGBA")
    title = "Тест 5. Классический PD-регулятор" if is_pd else h.get("title", "Стресс-кувырок к Солнцу")
    title_size = 33
    while title_size > 16 and font(title_size, True).getlength(title) > 965*S:
        title_size -= 1
    label((40, 43), title, title_size, text, True)
    for x, name, color in [(42, "ОСК   R", R), (208, "ССК   B", B), (376, "Целевая СК   D", D)]:
        arrow([x, 92], [x+48, 92], color, 3, color==D)
        label((x+60, 92), name, 17, color, True)
    line([(38, 121), (1242, 121)], grid)
    line([(800, 147), (800, 752)], grid)
    angles = np.linspace(0, 2*np.pi, 181)
    ring_xy = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    polygon(proj(ring_xy*1.14), (26, 53, 78, 64))
    for r in (.57, 1.14):
        line(proj(r*ring_xy), "#223950", 1)
    for v in ring_xy[:90:15]:
        line(proj([-1.14*v, 1.14*v]), "#1E3147", 1)
    for v in ring_xy[::5]:
        line(proj([1.107*v, 1.14*v]), "#385068", 1.4)

    e1 = perpendicular(sun)
    e2 = np.cross(sun, e1)
    ring = np.cos(angles)[:, None]*e1 + np.sin(angles)[:, None]*e2
    alpha = np.radians(limit)
    # Каждый луч на поверхности отстоит от оси конуса ровно на limit градусов.
    rim = .96*(np.cos(alpha)*sun + np.sin(alpha)*ring)
    np.testing.assert_allclose((rim @ sun)/np.linalg.norm(rim, axis=1), np.cos(alpha), atol=1e-10)
    mouth = proj(rim)
    # Боковая поверхность, передняя и задняя стенки, кромка.
    for p, q in zip(mouth[:-1], mouth[1:]):
        polygon([center, p, q], (246, 64, 87, 29))
    polygon(mouth, (252, 66, 96, 38))
    for p in mouth[::15]:
        line([center, p], (255, 117, 129, 100), 1)
    for r in (.33, .66):
        line(proj(r*rim), (255, 118, 135, 95), 1)
    line(mouth, danger, 2)
    axis = proj(sun)-center
    bearing = np.arctan2((mouth-center) @ [-axis[1], axis[0]], (mouth-center) @ axis)
    for idx in (bearing.argmin(), bearing.argmax()):
        line([center, mouth[idx]], danger, 1.7)
    if sun_y and not is_pd and not wide_view:
        rim_p = mouth[mouth[:, 0].argmax()]
        line([rim_p, [551, 166], [588, 166]], danger, 1.5)
        circle(rim_p, 3, danger)
    label((600, 166), "Запретный конус", 18, danger, True)
    label((600, 193), f"Полуугол {limit:g}°", 17, text)

    # Три системы с общим началом. Разные длины помогают увидеть совпадающие оси.
    orbital_axes = [(1.34, [17, 5]), (1.0, [23, 0]), (1.43, [-19, 13])]
    goal_axes = [(.94, [7, 26]), (.91, [31, 12]), (1.14, [6, 25])]
    body_axes = [(1.31, [22, 0]), (1.19, [-24, -12]), (.84, [-22, -19])]
    if is_pd:
        orbital_axes = [(1.46, [19, 12]), (1.0, [24, 4]), (1.40, [-21, 14])]
        goal_axes = [(.83, [19, 26]), (.91, [-29, 7]), (1.13, [9, 24])]
        body_axes = [(1.07, [22, -7]), (1.19, [-23, -10]), (1., [38, 7])]
    elif wide_view:
        orbital_axes = [(1.45, [20, 2]), (1.0, [24, 4]), (1.41, [-29, -10] if scenario==2 else [11, 24])]
        goal_axes = [(.88, [8, 24]), (.89, [-30, 8]), (1.16, [8, -24] if scenario==2 else [-24, 10])]
        body_axes = [(1.11, [23, -9]), (1.065, [-25, -10]), (.94, [-23, 16])]
    for i, (length, offset) in enumerate(orbital_axes):
        end = proj(length*np.eye(3)[i])
        arrow(center, end, R, 2.5)
        if not ((is_pd or wide_view) and sun_y and i == 1):
            axis_label(end+offset, "XYZ"[i], "R", R)
    def target_axes():
        # При совмещении осей между зелёными штрихами видна голубая линия.
        for i, (length, offset) in enumerate(goal_axes):
            end = proj(length*goal[:, i])
            arrow(center, end, D, 3, True)
            axis_label(end+offset, "XYZ"[i], "D", D)

    light = proj(1.165*sun)
    arrow(center, proj(1.075*sun), gold, 3.5)
    for radius, opacity in [(31, 12), (25, 30), (19, 55)]:
        circle(light, radius, (255, 184, 42, opacity))
    for phase in np.arange(12)*np.pi/6:
        v = np.array([np.cos(phase), np.sin(phase)])
        line([light+v*17, light+v*21], gold, 2)
    circle(light, 13, gold)
    circle(light+[-3, -3], 8, "#FFE996")
    if wide_view and sun_y:
        line([light+[-24, -4], [345, 160], [277, 160]], gold, 1.5)
        label((205, 160), "Солнце", 20, gold, True, "rm", 2)
        label((226, 160), "+", 21, R, True, "mm")
        axis_label([247, 160], "Y", "R", R)
    elif is_pd:
        if sun_y:
            line([light+[-16, -18], [238, 164], [207, 164]], gold, 1.5)
            label((134, 164), "Солнце", 20, gold, True, "rm", 2)
            label((155, 164), "+", 21, R, True, "mm")
            axis_label([176, 164], "Y", "R", R)
        else:
            label(light+[-32, -2], "Солнце", 20, gold, True, "rm", 2)
    else:
        label(light+[33, -1], "Солнце", 20, gold, True, halo=2)

    # Спутник показан условно. Все его грани и панели вращаются вместе с осями B.
    def spacecraft(C):
        def local(v):
            return proj(np.asarray(v) @ C.T)
        for side in (-1, 1):
            line(local([[0, 0, 0], [0, side*.19, 0]]), "#8A9DB4", 6)
            def panel(x, y):
                return [x, side*y, 0]
            panel_face = [panel(-.079, .152), panel(.079, .152), panel(.079, .35), panel(-.079, .35)]
            polygon(local(panel_face), "#23529C", "#A9CBFF", 1.5)
            for x in (-.04, 0., .04):
                line(local([panel(x, .155), panel(x, .35)]), "#8AADE4", .7)
            for y in (.202, .252, .302):
                line(local([panel(-.077, y), panel(.077, y)]), "#779FDE", .7)
        view = M[2] @ C
        for i, color in enumerate(("#A8BAD2", "#71869F", "#DAE5F2")):
            face = np.zeros((4, 3))
            face[:, i] = .105 if view[i] > 0 else -.105
            face[:, [(i+1)%3, (i+2)%3]] = .105*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
            polygon(local(face), color, "#354963", 1.3)
        if view[2] > 0:
            polygon(local([[-.06,-.045,.106],[.06,-.045,.106],[.06,.045,.106],[-.06,.045,.106]]),
                    "#8499B2", "#586D87", 1)
        if view @ h["sensor"] > 0:
            lens = local(.14*h["sensor"])
            circle(lens, 10, "#11233A", "#EBF6FE", 1.8)
            circle(lens, 5.7, "#137CA5", B, 1.5)
            circle(lens+[-2, -2], 2, "#CAFAFF")

    # Графики остаются в физических единицах, включая момент досрочного завершения.
    def chart(values, ytop, ybottom, high, low, ticks, show_limit=False):
        x0, x1 = 884., 1233.
        def yy(v):
            return ybottom-(v-low)/(high-low)*(ybottom-ytop)
        points = np.column_stack([x0+(x1-x0)*t/t[-1], yy(values)])
        if show_limit:
            pen.rectangle([point((x0, yy(limit))), point((x1, ybottom))], fill="#412032")
        for tick in ticks:
            is_limit = show_limit and np.isclose(tick, limit)
            line([(x0, yy(tick)), (x1, yy(tick))], danger if is_limit else grid, 1.4 if is_limit else 1)
            label((x0-12, yy(tick)), f"{tick:g}°".replace(".", ","), 14, danger if is_limit else dim, anchor="rm")
        for val in np.linspace(0, t[-1], 5):
            x = x0+(x1-x0)*val/t[-1]
            label((x, ybottom+19), f"{val:g}".replace(".", ","), 14, dim, anchor="mm")
        line(points, "#506783", 2.2)
        return points, ytop, ybottom

    label((843, 164), "Угол между датчиком и Солнцем", 21, text, True)
    label((1070, 203), "Запас до границы", 16, dim)
    top = max(50, 10*np.ceil((theta.max()+4)/10))
    low = max(0., 10*np.floor((min(limit, theta.min())-6)/10))
    spacing = 30 if top-low > 90 else 20
    ticks = [limit]+[i for i in np.arange(top, low, -spacing) if abs(i-limit) > .12*(top-low)]
    sky_chart = chart(theta, 278, 411, top, low, ticks, True)
    if has_filter:
        # Флаг в отсчёте k соответствует команде, применённой на [t[k-1], t[k]].
        xs = sky_chart[0][:, 0]
        label((872, 258), "Фильтр", 13, gold, anchor="rm")
        line([(xs[0], 258), (xs[-1], 258)], grid, 4)
        changes = np.flatnonzero(np.diff(np.r_[False, h["shield"][1:], False]))
        for start, stop in changes.reshape(-1, 2):
            line([(xs[start], 258), (xs[stop], 258)], gold, 5)
    label((843, 470), f"Минимум {degrees(theta[near])} при t = {num(t[near])} с",
          17, danger if inside[near] else dim)
    line([(843, 496), (1240, 496)], grid)
    label((843, 536), "Ошибка ориентации", 21, text, True)
    ymax = max(10., 10*np.ceil((error.max()+1.)/10))
    if scenario is not None:
        # Показываем малые отклонения от цели без увеличения поворота самой модели.
        ymax = max(1., np.ceil(error.max())) if error.max() < 10 else 10*np.ceil(error.max()/10)
    err_chart = chart(error, 584, 704, ymax, 0., [0., ymax/2, ymax])
    label((1058, 765), "Время манёвра, с", 15, dim, anchor="mm")

    # При больших поворотах подписи движущихся осей проходят рядом с подписями
    # неподвижных. Сначала пробуем продолжение стрелки, затем позиции сбоку.
    fixed_labels = [light]
    for axes, basis in [(orbital_axes, np.eye(3)), (goal_axes, goal)]:
        for j, (length, offset) in enumerate(axes):
            if axes is orbital_axes and j == 1 and sun_y:
                continue
            fixed_labels.append(proj(length*basis[:, j]) + offset)

    def body_label_position(end, offset, occupied, angle_pos):
        diff = end - center
        d = diff / max(1., np.linalg.norm(diff))
        normal = np.array([-d[1], d[0]])
        forward = 30*d - [6., 3.]
        first = forward if scenario == 2 else offset
        for shift in (first, offset, forward, 24*normal+15*d, -24*normal+15*d, 43*d):
            p = end + shift
            if not (32 < p[0] < 764 and 147 < p[1] < 720):
                continue
            if p[1] < 218 and (p[0] > 574 or p[1] < 178):
                continue
            if np.all(np.abs(p-angle_pos) < [61, 25]):
                continue
            if not np.any(np.all(np.abs(np.asarray(occupied)-p) < [39, 28], axis=1)):
                return p
        return end + first

    def draw_frame(i, playback):
        nonlocal pen
        canvas = base.copy()
        pen = ImageDraw.Draw(canvas, "RGBA")
        C, sight = h["B"][i], h["sight"][i]
        margin = theta[i]-limit
        color = danger if inside[i] else B
        label((1240, 46), f"t = {num(t[i])} с", 32, text, True, "rm")
        label((1240, 92), f"Воспроизведение ×{playback:g}", 16, dim, anchor="rm")
        track = arc(sun, sight, .64)
        arc_offset = [8, -23] if wide_view else ([46, -10] if is_pd else [10, -15])
        angle_pos = track[len(track)//2] + arc_offset
        moving_labels = []
        occupied = fixed_labels.copy()
        for j, (length, offset) in enumerate(body_axes):
            end = proj(length*C[:, j])
            col = color if j==0 and sensor_x else B
            arrow(center, end, col, 4.6 if j==0 else 3.5)
            if wide_view:
                pos = body_label_position(end, offset, occupied, angle_pos)
                occupied.append(pos)
                moving_labels.append((pos, "XYZ"[j], "B", col))
            else:
                axis_label(end+offset, "XYZ"[j], "B", col)
        if not sensor_x:
            arrow(center, proj(1.30*sight), color, 4.5)
        target_axes()
        line(track, "#FFE49A" if margin >= 0 else danger, 2.6)
        for p in track[[0, -1]]:
            circle(p, 3.5, gold)
        for args in moving_labels:
            axis_label(*args)
        label(angle_pos, degrees(theta[i]), 17, "#FFE49A", True, "mm", 2)
        spacecraft(C)
        if sensor_x:
            axis_label([51, 754], "X", "B", color)
        if inside[i]:
            label((83, 754), "Ось звёздного датчика внутри запретного конуса", 18, danger, True, halo=1)
        elif is_pd:
            label((83, 754), "Ось звёздного датчика вне запретного конуса", 18, text, halo=1)
        else:
            label((83, 754), "Ось звёздного датчика должна оставаться вне красного конуса.", 17, text, halo=1)
        label((840, 220), degrees(theta[i]), 43 if is_pd or scenario is not None else 49, color, True)
        label((1070, 235), ("+" if margin >= 0 else "−")+degrees(abs(margin)), 26, color, True)
        err_text = f"{error[i]:.2f}°".replace(".", ",") if scenario is not None else num(error[i])+"°"
        label((1239, 536), err_text, 27 if scenario is not None else 30, D, True, "rm")
        for (points, top, bottom), ink in [(sky_chart, B), (err_chart, D)]:
            x, y = points[i]
            line([(x, top), (x, bottom)], "#7C93AB", 1)
            if i:
                line(points[:i+1], ink, 3)
            if points is sky_chart[0]:
                # После выхода из конуса уже пройденный опасный участок остаётся красным.
                for start, stop in intervals:
                    if start < i:
                        line(points[start:min(i+1, stop)], danger, 3)
                ink = color
            circle([x, y], 6, ink, bg, 2)
        if has_filter:
            active = h["shield"][i]
            label((875, 92), "Фильтр активен" if active else "Фильтр неактивен",
                  17, gold if active else dim, True, "rm")
            circle([sky_chart[0][i, 0], 258], 5, gold if active else dim, bg, 1)
        return canvas.resize((W,H), Image.Resampling.LANCZOS)

    # Прореживаем только кадры GIF. Расчёт, минимум и линии графиков используют все шаги.
    split = len(t)-1 if fast_after is None else min(len(t)-1, int(np.searchsorted(t, fast_after)))
    events = np.flatnonzero(np.diff(h["shield"].astype(int)))+1
    frames_idx = np.unique(np.r_[np.arange(0, split, step), np.arange(split, len(t), 3*step),
                                  events, transitions-1, transitions, near, len(t)-1]).astype(int)
    speed_at = lambda i: speed if i < split or split == len(t)-1 else 3*speed
    frames, durations = [], []
    # Общая палитра и прозрачные неизменившиеся пиксели уменьшают размер GIF.
    palette = draw_frame(near, speed_at(near)).quantize(colors=255)
    for k, i in enumerate(frames_idx):
        img = draw_frame(i, speed_at(i))
        frames.append(img.quantize(palette=palette, dither=Image.Dither.NONE))
        if k+1 < len(frames_idx):
            seconds = (t[frames_idx[k+1]]-t[i])/speed_at(i)
            durations.append(max(20, 10*round(100*seconds)))
        else:
            durations.append(1200)
    frames[0].save(filename, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, disposal=1, optimize=True)
    print(f"Минимальный угол {theta[near]:.2f}° при t = {t[near]:.1f} с. "
          f"Запас до границы {theta[near]-limit:+.2f}°.")
    return Path(filename)
