# RL_attitude_control

## Запуск с uv

Выполняйте команды из папки проекта. При первом запуске `uv` подготовит Python
3.10, создаст `.venv` и установит зависимости.

### Открытие в браузере

```sh
uv run jupyter notebook "src/RL Attitude Control example.ipynb"
```

Если Jupyter предложит выбрать ядро, выберите **Python 3 (ipykernel)**.

### Выполнение всех ячеек из терминала

```sh
uv run jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 \
  --output "RL Attitude Control executed.ipynb" "src/RL Attitude Control example.ipynb"
```

По умолчанию ноутбук проверяет архивные веса и сравнивает PPO с поправкой
и без неё. Для обучения задайте `CASES_TO_TRAIN` в настройках реестра.
Включите `RUN_FINE_TUNING` для дообучения из общего архива или
`RUN_INDEPENDENT_TRAINING` для обучения с нуля на пяти seed для каждого
из трёх кейсов. Результаты серий сохраняются в `ppo_spacecraft_logs/`
в каталоге выбранной целевой ориентации.

### Запуск в VS Code

Запустите `uv sync` и выберите интерпретатор
`.venv/bin/python` через **Select Kernel → Python Environments**. Затем можно
выполнить все ячейки кнопкой **Run All**.
