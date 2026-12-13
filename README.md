# FogVideo

Прототип видеосервера с туманными и облачными узлами и событийный симулятор.

- `fogvideo/proc.py` — детекция движения (MOG2), ROI, детекторы HOG и YOLOX (ONNX).
- `fogvideo/profile_ops.py` — покадровые замеры операций для сцен S1–S3.
- `fogvideo/sim.py` — событийный симулятор (узлы, канал, стратегии, отказы).
- `fogvideo/experiments.py` — эксперименты, результат в `data/results.json`.
- `fogvideo/rt.py` — реальный прогон: туманный узел, облачный узел, сборщик (ZeroMQ + SQLite).
- `fogvideo/figs.py` — графики.

Данные: `data/vtest.avi` (OpenCV samples), модели YOLOX: https://github.com/Megvii-BaseDetection/YOLOX/releases (yolox_nano.onnx, yolox_s.onnx).

Зависимости: `pip install -r requirements.txt`. Перед запуском положить vtest.avi и модели YOLOX в каталог data/.

    cd fogvideo
    python3 profile_ops.py
    python3 experiments.py
    python3 rt.py prop 8 40
    python3 figs.py
