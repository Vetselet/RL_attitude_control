# RL_attitude_control

## Запуск с uv

Выполняйте команды из папки проекта. При первом запуске `uv` подготовит Python
3.10, создаст `.venv` и установит зависимости.

### Открытие в браузере

```sh
uv run jupyter notebook "RL Attitude Control example.ipynb"
```

Если Jupyter предложит выбрать ядро, выберите **Python 3 (ipykernel)**.

### Выполнение всех ячеек из терминала

```sh
uv run jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 \
  --output "RL Attitude Control executed.ipynb" "RL Attitude Control example.ipynb"
```

Команда также запускает обучение PPO. Результаты ячеек появятся
в `RL Attitude Control executed.ipynb`, а веса и логи обучения — в
`ppo_spacecraft_logs/`.

### Запуск в VS Code

Запустите `uv sync` и выберите интерпретатор
`.venv/bin/python` через **Select Kernel → Python Environments**. Затем можно
выполнить все ячейки кнопкой **Run All**.
