# mini_robo — 10-DOF колесоніг на Feetech STS3215 у MuJoCo + `mjlab`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZabolotnaAnastasya/mini_robot/blob/main/notebooks/train_mini_robo_mjlab.ipynb)

![mini_robo 10-DOF wheeled humanoid](assets/mini_robo/preview.png)

Навчальний домашній робот: **2 ноги з колесами замість ступнів + 2 руки** (10 DOF на серво-кубиках **Feetech STS3215 / STS3032**), спроєктований під 3D-друк, ESP32 та навчання RL у **`mjlab`** (Google Colab GPU → перегляд на Mac M4).

## Структура проєкту
- `assets/mini_robo/robot.xml` — 10-DOF MJCF-модель з точними габаритами, масами та характеристиками **Feetech STS3215 / STS3032**.
- `assets/mini_robo/scene.xml` — тестова сцена з підлогою.
- `assets/mini_robo/meshes/` — папка для `.stl` деталей із Fusion 360 (див. `meshes/README.md`).
- `src/mini_robo_mjlab/` — пакет зовнішніх тасків для **`mjlab`**:
  - `Mjlab-Balance-Flat-MiniRobo` — Етап 0: балансування на місці + гасіння поштовхів.
  - `Mjlab-Velocity-Flat-MiniRobo` — Етап 1: баланс + їзда вперед/назад та повороти.
- `notebooks/train_mini_robo_mjlab.ipynb` — готовий ноутбук для **Google Colab GPU** (навчання + відео + експорт `*_policy.npz`).
- `scripts/view_robot.py` — 3D-огляд робота й перевірка моментів сервоприводів на Mac M4.
- `scripts/play_policy.py` — запуск експортованої RL-політики (`.npz`) локально на Mac M4 без PyTorch і CUDA.

## Команди на Mac M4

```bash
# 1. Перевірка фізики, центрів мас, самоколізій і моментів серв
.venv/bin/python scripts/view_robot.py --check

# 2. Інтерактивний 3D-перегляд робота (на macOS через mjpython)
.venv/bin/mjpython scripts/view_robot.py

# 3. Тест балансування ще ДО навчання в Colab (вбудований простий PD-демо)
.venv/bin/mjpython scripts/play_policy.py --demo

# 4. Запустити навчену в Colab RL-політику локально на Mac M4
#    У 3D-вікні: стрілки ↑↓←→ (або I/K/J/L) — їзда й повороти, X — стоп
.venv/bin/python scripts/play_policy.py --policy mini_robo_balance_policy.npz
.venv/bin/python scripts/play_policy.py --policy mini_robo_velocity_policy.npz --vx 0.25 --yaw 0.4

# 5. Перерендерити прев'ю-картинку для README після змін моделі
.venv/bin/python scripts/render_preview.py
```
