# PINN для прогнозирования скорости проходки (ROP)

Программная реализация физически-информированной нейросетевой модели
(SE-ResNet + MSE Тилла + модель Соареса + GradNorm-взвешивание потерь)
для диссертации «Исследование и разработка физически-информированной
нейросетевой модели прогнозирования параметров процесса бурения».

## Структура проекта

```
pinn_drilling/
├── data/
│   ├── raw/                  # исходные данные (Volve, DataDrill)
│   ├── processed/            # обработанные данные (canonical CSV)
│   └── README.md             # описание формата и источников данных
├── src/
│   ├── data_loader.py        # загрузка, очистка, признаки, сплит, DataLoader
│   ├── physics.py            # MSE Тилла, модель Соареса, физические лоссы
│   ├── model.py              # SE-ResNet, PINN, GradNormWeighting
│   ├── train.py              # обучение (ранняя остановка, чекпоинты, resume)
│   ├── evaluate.py           # метрики, физическая согласованность, шум, графики
│   ├── baselines.py          # Соарес-only, Ridge, RF, Gradient Boosting
│   └── utils.py              # seed, логирование, метрики, history
├── scripts/
│   ├── make_synthetic_data.py    # синтетический датасет для проверки пайплайна
│   ├── prepare_real_data.py      # конвертация реального CSV в канонический вид
│   ├── run_experiments.py        # оркестратор всех экспериментов главы 4
│   └── column_map.yaml           # карта заголовков Volve/DataDrill
├── notebooks/                # разведочный анализ, обучение, анализ результатов
├── configs/config.yaml       # все гиперпараметры и пути
└── results/                  # models/ figures/ logs/ — артефакты прогонов
```

## Установка (один раз)

```powershell
cd pinn_drilling
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

CPU-режим по умолчанию: полный цикл экспериментов на 20 тыс. строк
выполняется ориентировочно за 1–3 часа на обычном ноутбуке.

## Полный цикл экспериментов

```powershell
python scripts/run_experiments.py --stage all
```

Этапы выполняются последовательно с маркерами завершения — можно
останавливать процесс и запускать заново: выполненные этапы пропускаются
(аргумент `--force` повторяет этап принудительно). Отдельный этап:

```powershell
python scripts/run_experiments.py --stage main
```

Ручное обучение одного прогона (с возможностью `--resume` после прерывания):

```powershell
python src/train.py --config configs/config.yaml --run-name pinn_gradnorm
python src/train.py --config configs/config.yaml --run-name pinn_gradnorm --resume
```

## Что считается и как читать результаты

| Артефакт | Что показывает |
|----------|----------------|
| `results/logs/summary.csv` | сводная таблица: RMSE, MAE, MAPE, R², P_MSE, ΔSoares по всем моделям. Ключевое сравнение: `pinn_gradnorm` (полная модель) vs `seresnet_dataonly` (та же сеть без физики) — разница = вклад физических ограничений; vs `pinn_fixed` — вклад GradNorm; vs `random_forest`/`grad_boosting`/`ridge` — сравнение с классикой; vs `soares_only` — сравнение с чистой физикой. |
| `results/logs/noise_robustness.csv`, `figures/noise_robustness.png` | деградация RMSE при шуме в признаках 5–20%: PINN должна деградировать медленнее data-only моделей (гипотеза устойчивости). |
| `results/logs/scarcity.csv`, `figures/scarcity.png` | RMSE при 100/50/10/5% обучающих данных: преимущество PINN растёт по мере дефицита данных (центральная гипотеза диссертации). |
| `results/figures/<run>/learning_curves.png` | сходимость композитного лосса и его компонент (log-шкала). |
| `results/figures/<run>/lambda_history.png` | динамика весов λ₁, λ₂, λ₃ GradNorm — иллюстрация адаптивного баланса «данные/физика» (рисунок для главы 4). |
| `results/figures/<run>/predictions.png` | прогноз vs факт на тесте во временном порядке. |
| `results/models/<run>/test_metrics.json` | метрики конкретного прогона, включая физическую согласованность: `P_MSE` — доля прогнозов, не нарушающих энергетическое ограничение MSE ≥ CCS; `DeltaSoares` — среднее отклонение от модели Соареса (м/ч). |

Метрики считаются на тестовом блоке (последние 15% временного ряда),
который не участвует ни в обучении, ни в ранней остановке — утечки данных
исключены (нормализация и калибровка Соареса — только по train).

## Замена синтетики на реальные данные

1. Скачайте Volve/DataDrill (см. `data/README.md`).
2. `python scripts/prepare_real_data.py --input data/raw/<файл>.csv --source volve --output volve.csv`
3. В `configs/config.yaml` поменяйте `data.processed_file`.
4. Перезапустите `run_experiments.py --stage all --force`.

Требования к эпохам/батчам при больших данных — те же, но на CPU держите
`hidden_dim ≤ 64`, `num_blocks ≤ 4`; при десятках миллионов строк сделайте
предварительное усреднение по интервалам глубины.

## Воспроизводимость

Seed задаётся в `configs/config.yaml` (`seed: 42`); для каждого прогона в
`results/models/<run>/config_used.json` сохраняется точная конфигурация.

## Где что лежит (для проверки диплома)

- **Текст диплома:** `docs/diploma/Диплом_введение_главы_1-4_заключение_черновик.docx` — собранный документ. Исходники глав: `docs/diploma/src/part_*.md`; сборка — `docs/diploma/src/build_docx.py` (ссылки по порядку упоминания), библиография — `docs/diploma/src/bibliography.py`.
- **Планы и структура:** `docs/diploma_outline_v2.md`, `docs/diploma_plan_v2.md`.
- **Предрегистрация синтетического эксперимента:** `results/preregistration/v8_synthetic_conditions.md`.
- **Сводки результатов:** `results/RESULTS_SUMMARY.md`, `results/logs/RESULTS_STATUS.md` (все итерации, в том числе отброшенные).
- **Сырые таблицы экспериментов:** `results/logs/*_raw.csv` (одна строка на модель, seed и холдаут); `results/logs/v1/` — протокол экстраполяции по более раннему разбиению (не используется в выводах).
- **Скрипты экспериментов:** `scripts/v2`–`v14` (`compare_models.py`, `physics_boost_study.py`, `v4_blend.py`, … `v14_full_hybrid.py`); проверка фактов текста: `scripts/diploma_checks.py`.
- **Данные:** `data/raw/` (Volve, F-9 A), `data/processed/volve.csv`. Внешние наборы USROP и MSEEL в репозиторий не включены (лицензии, размер); восстанавливаются скриптами `scripts/prepare_usrop.py` и `scripts/prepare_mseel.py`.
