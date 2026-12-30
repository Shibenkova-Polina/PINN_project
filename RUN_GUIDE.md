# Руководство по запуску и интерпретации результатов
## PINN для прогнозирования ROP (дипломная работа)

---

## 1. Быстрый старт (CPU, синтетические данные)

### 1.1 Установка окружения (один раз)

```powershell
cd C:\Users\Полина\Desktop\МАИ\магистратура\Проект\pinn_drilling
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Важно:** `torch` установится CPU-версией автоматически (нет CUDA). На обычном ноутбуке полный цикл займёт **1–3 часа**.

### 1.2 Полный автоматический запуск всех экспериментов

```powershell
python scripts/run_experiments.py --stage all
```

Этот скрипт выполнит 6 этапов последовательно:
| Этап | Что делает | Время (CPU, 20k строк) |
|------|------------|------------------------|
| `data` | Генерация синтетических данных (если нет файла) | < 10 сек |
| `baselines` | Обучение Soares-only, Ridge, RF, Gradient Boosting | ~2–5 мин |
| `main` | 3 прогона PINN: GradNorm, data-only, fixed weights | ~40–80 мин |
| `scarcity` | Те же модели на 50%/10%/5% обучающих данных | ~30–60 мин |
| `noise` | Тест устойчивости к шуму 5–20% в признаках | ~5–10 мин |
| `report` | Сводная таблица + графики для главы 4 | < 1 мин |

**Маркеры завершения** сохраняются в `results/logs/.stage_<name>.done`. Если процесс прервался — просто запустите снова, выполненные этапы пропустятся. Для принудительного повтора используйте `--force`.

### 1.3 Ручной запуск одного прогона (с resume)

```powershell
# Первый запуск
python src/train.py --config configs/config.yaml --run-name my_run

# Если прервалось — продолжение с чекпоинта
python src/train.py --config configs/config.yaml --run-name my_run --resume

# Абляция: та же сеть, но без физических потерь
python src/train.py --config configs/config.yaml --run-name my_dataonly --no-physics
```

---

## 2. Получение РЕАЛЬНЫХ данных бурения (для доказательства новизны)

Синтетика хорошо для отладки, но в дипломе **обязательны реальные данные**. Используйте открытые источники:

### 2.1 Volve Field Data (Equinor, 2018) — РЕКОМЕНДУЕТСЯ
- **Что есть:** WOB, RPM, Torque, ROP, Depth, Bit Diameter, Flow — всё нужно для MSE/Soares
- **Где взять:** https://github.com/equinor/volve-data (раздел Drilling) или https://www.equinor.com/energy/volve-field-data
- **Файл:** ищите `drilling_data.csv` или `volve_drilling.csv` (~100–500k строк по нескольким скважинам)

### 2.2 DataDrill (Open Source)
- **Источник:** https://github.com/Open-Drilling-Data/DataDrill
- **Формат:** уже близок к каноническому (колонки на английском)

### 2.3 Norway NPD (FactPages)
- **API:** https://factpages.npd.no/ReportServer (нужен парсинг daily drilling reports)
- **Сложнее**, но данные реальные и большие

### 2.4 Конвертация в формат проекта

1. Положите скачанный CSV в `data/raw/volve_drilling.csv`
2. Отредактируйте `scripts/column_map.yaml` под заголовки вашего файла (примеры для Volve/DataDrill уже есть)
3. Запустите конвертер:
```powershell
python scripts/prepare_real_data.py --input data/raw/volve_drilling.csv --source volve --output volve.csv
```
4. В `configs/config.yaml` поменяйте:
```yaml
data:
  processed_file: data/processed/volve.csv
```
5. Перезапустите эксперименты:
```powershell
python scripts/run_experiments.py --stage all --force
```

> **Совет:** На реальных данных (100k+ строк) увеличьте `batch_size` до 256–512, `hidden_dim` до 128, `num_blocks` до 4. Время обучения вырастет до 2–4 часов на CPU — это нормально.

---

## 3. Структура результатов и что брать в диплом

После запуска в `results/` появятся:

### 3.1 Сводная таблица — ГЛАВНЫЙ артефакт для главы 4
**Файл:** `results/logs/summary.csv`

| Колонка | Что означает | Для чего в дипломе |
|---------|--------------|-------------------|
| `model` | Имя модели | Сравнение строк |
| `RMSE` | Корень из MSE, м/ч | **Основная метрика качества** (чем меньше, тем лучше) |
| `MAE` | Средняя абсолютная ошибка, м/ч | Дополнительная метрика |
| `MAPE` | Средняя относительная ошибка, % | Интерпретируемость для инженеров |
| `R2` | Коэффициент детерминации | Доля объяснённой дисперсии |
| `P_MSE` | Доля прогнозов, где MSE_pred ≥ CCS | **Физическая согласованность** (ближе к 1 = лучше) |
| `DeltaSoares` | Среднее |ROP_pred - ROP_Soares|, м/ч | Соответствие эмпирической модели |

**Ключевые сравнения для доказательства новизны:**
1. `pinn_gradnorm` vs `seresnet_dataonly` → **вклад физических ограничений**
2. `pinn_gradnorm` vs `pinn_fixed` → **вклад адаптивного GradNorm**
3. `pinn_gradnorm` vs `random_forest`/`grad_boosting` → **преимущество над классикой**
4. `pinn_gradnorm` vs `soares_only` → **преимущество над чистой физикой**

### 3.2 Эксперимент дефицита данных (scarcity) — ЦЕНТРАЛЬНАЯ ГИПОТЕЗА
**Файлы:** `results/logs/scarcity.csv`, `results/figures/scarcity.png`

Показывает, как RMSE меняется при 100% / 50% / 10% / 5% обучающих данных.
**Ожидаемый результат для дипломы:** кривая PINN+GradNorm лежит **ниже** (лучше) data-only моделей, и разрыв **расширяется** при уменьшении данных.

### 3.3 Устойчивость к шуму (noise robustness)
**Файлы:** `results/logs/noise_robustness.csv`, `results/figures/noise_robustness.png`

Деградация RMSE при добавлении шума 5–20% в WOB/RPM/TOB.
**Ожидаемый результат:** PINN деградирует медленнее (физика работает как регуляризатор).

### 3.4 Графики обучения (для каждого прогона)
**Папка:** `results/figures/<run_name>/`

| Файл | Что показывает | Для дипломы |
|------|----------------|-------------|
| `learning_curves.png` | Сходимость total loss + компоненты (log scale) | Доказательство сходимости |
| `lambda_history.png` | Динамика λ₁, λ₂, λ₃ GradNorm | Иллюстрация адаптивного баланса |
| `predictions.png` | ROP true vs pred во времени + scatter | Качественная оценка |

### 3.5 Метрики конкретного прогона
**Файл:** `results/models/<run_name>/test_metrics.json`

Полный набор метрик для таблицы в приложении.

---

## 4. Как интерпретировать результаты для защиты

### 4.1 Таблица 1: Сравнение моделей на тесте (из summary.csv)

| Модель | RMSE ↓ | MAE ↓ | R² ↑ | P_MSE ↑ | ΔSoares ↓ |
|--------|--------|-------|------|---------|-----------|
| PINN + GradNorm | **лучше** | **лучше** | **лучше** | **≈1.0** | **меньше** |
| SE-ResNet (data-only) | хуже | хуже | хуже | <1.0 | больше |
| PINN (fixed weights) | средне | средне | средне | средне | средне |
| Random Forest | ... | ... | ... | ... | ... |
| Gradient Boosting | ... | ... | ... | ... | ... |
| Ridge | ... | ... | ... | ... | ... |
| Soares (calibrated) | ... | ... | ... | 1.0 | 0.0 |

**Аргументация:**
- PINN+GradNorm выигрывает по **всем** метрикам → физика + адаптивность работают
- `P_MSE ≈ 1.0` означает, что **ни один прогноз не нарушает энергетическое ограничение** MSE ≥ прочность породы
- `DeltaSoares` мало → прогнозы согласованы с проверенной эмпирической моделью

### 4.2 Рисунок 1: Scarcity (дефицит данных)
- Ось X: % обучающих данных (log scale: 100, 50, 10, 5)
- Ось Y: RMSE
- Кривая PINN+GradNorm **плоская** или слабо растёт
- Кривая data-only **резко уходит вверх** при малых данных
- **Вывод:** физические ограничения позволяют обучаться на малых выборках — ключевая новизна

### 4.3 Рисунок 2: Noise Robustness
- Ось X: % шума в признаках (5, 10, 15, 20)
- Ось Y: RMSE
- PINN деградирует медленнее → устойчивость к ошибкам измерений

### 4.3 Рисунок 3: Lambda History (GradNorm динамика)
- Показывает, как веса λ₁ (data), λ₂ (MSE), λ₃ (Soares) меняются в обучении
- В начале λ₁ доминирует (данные), затем λ₂, λ₃ растут (физика включается)
- Это **наглядное доказательство** адаптивного баланса

---

## 5. Настройка под ваш ноутбук (оптимизация времени)

### 5.1 Если медленно — уменьшите в `configs/config.yaml`:
```yaml
model:
  hidden_dim: 32        # было 64
  num_blocks: 2         # было 3
training:
  epochs: 100           # было 200
  batch_size: 64        # было 128
experiments:
  noise_levels: [10, 20]  # убрать 5, 15
  train_fractions: [0.5, 0.1]  # убрать 0.05
```
Это сократит время в 2–3 раза с небольшой потерей качества.

### 5.2 Если много памяти — уменьшите batch_size:
```yaml
training:
  batch_size: 32
```

### 5.3 Запуск поэтапно (для постинкрементальной работы):
```powershell
# Только данные и бейзлайны (быстро)
python scripts/run_experiments.py --stage data
python scripts/run_experiments.py --stage baselines

# Основные модели (долго — запустите ночью)
python scripts/run_experiments.py --stage main

# Эксперименты scarcity/noise (могут идти параллельно в другом терминале)
python scripts/run_experiments.py --stage scarcity
python scripts/run_experiments.py --stage noise

# Отчёт (быстро)
python scripts/run_experiments.py --stage report
```

---

## 6. Воспроизводимость (для приложения к диплому)

В каждом прогоне сохраняется **точная конфигурация**:
- `results/models/<run>/config_used.json` — все гиперпараметры
- `results/models/<run>/meta.json` — признаки, статистики, параметры Soares
- `results/models/<run>/history.csv` — история обучения по эпохам
- `results/models/<run>/lambdas.json` — история весов GradNorm

**Seed:** задан в `configs/config.yaml` (`seed: 42`). Для статистической надёжности запустите 3–5 раз с разными seed и усредните (добавьте в скрипт цикл по seed).

---

## 7. Чек-лист перед сдачей диплома

- [ ] Запущен полный цикл на **реальных данных** (Volve или DataDrill)
- [ ] Получен `summary.csv` с победой PINN+GradNorm по RMSE/R²
- [ ] Построен график `scarcity.png` — разрыв растёт при малых данных
- [ ] Построен график `noise_robustness.png` — PINN устойчивее
- [ ] Построен `lambda_history.png` — адаптивность GradNorm видна
- [ ] Таблица `test_metrics.json` для лучшей модели — в приложении
- [ ] `P_MSE ≈ 1.0` и `DeltaSoares` мало — физическая согласованность доказана
- [ ] Сохранены конфиги всех прогонов для воспроизводимости

---

## 8. Типичные проблемы и решения

| Проблема | Решение |
|----------|---------|
| `ModuleNotFoundError: torch` | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `CUDA out of memory` | В коде стоит `device: cpu` — проверьте `config.yaml` |
| Ошибка колонок в `prepare_real_data.py` | Отредактируйте `column_map.yaml` под ваши заголовки |
| `P_MSE` низкий (<0.9) | Проверьте, есть ли колонка `s_MPa` (прочность породы). Если нет — MSE_ref не ограничивается снизу. |
| Обучение не сходится | Уменьшите `lr` до 5e-4, увеличьте `lr_patience` до 20 |
| Слишком долго | См. раздел 5.1 — уменьшите модель и эпохи |

---

## 9. Контакты и помощь

Если что-то не запускается — проверьте:
1. Активировано ли окружение (`.venv` в prompt)
2. Путь к `config.yaml` правильный
3. Есть ли файл данных по пути в `config.yaml`

Для вопросов по коду — смотрите docstrings в `src/*.py`, они соответствуют главам 2–3 диплома.