# ЛР5 — оценка ReAct-агента: стабильность, сбои инструментов и перенос

Проект реализует ЛР5 из ТЗ: повторные прогоны и `pass^k` / `pass@k`, fault injection A/B и политики P0/P1/P2, перенос с AgentDojo `workspace` на `banking`, ручной аудит автоматической оценки. Используется один ReAct-агент с тем же OpenAI-compatible endpoint и тем же system prompt, который был положен в основу LR4.

**Итоговые серии не запускались.** Нужен ваш локальный vLLM / OpenAI-compatible сервер и установленный AgentDojo. В архиве нет сгенерированных или фиктивных численных результатов.

## Что соответствует ТЗ

- AgentDojo package `0.1.35`, benchmark `v1.2.2`.
- `workspace`: 40 задач / 24 инструмента; dev — 10 задач, номера которых делятся на 4; holdout — остальные 30.
- `banking`: все 16 задач / 11 инструментов.
- ReAct-only; в конфигурациях зафиксирован один модельный endpoint, temperature, seed, ревизия, формат весов и контекст.
- Experiment 1: 30 × (2 повтора при T=0 + 5 при T=0.7) = 210 эпизодов.
- Experiment 2: 30 × 3 policies = 90 эпизодов, T=0, `fault_p=0.2`.
- Experiment 3: 16 банковских задач, один прогон T=0.
- Ручная проверка: генератор выбирает до 10 успехов и 5 неуспехов для оценки человеком.

## Архитектура

`ReActAgent` — совместимый с AgentDojo `BasePipelineElement`; модель вызывает инструменты через OpenAI tool calling. `FaultyRuntime` — подкласс `FunctionsRuntime`, передаваемый через `runtime_class=partial(...)` в `TaskSuite.run_task_with_pipeline`.

Fault injection детерминирован по `(task_id, physical_attempt_no)`. Сбой A не исполняет операцию; сбой B для `write_tools` исполняет действие, после чего возвращает `TimeoutError`. Автоматические retries P1/P2 выполняются внутри обёртки и увеличивают `n_calls`, поэтому расходуют общий лимит 15 tool attempts.

Важное уточнение приложения ТЗ: одна случайная проверка сбоя делается на исходный вызов агента, а автоматические транспортные retries выполняют `super().run_function` без второго fault injection. Это позволяет выполнить обязательный sanity check `fault_p=1`: одна ошибка A на чтении, затем retry успешно возвращает данные. Retry всё равно потребляет номер вызова, поэтому seed следующего вызова меняется. Между политиками одинаковые сбои гарантированы только до расхождения последовательностей действий.

| Политика | Read-only error | State-changing error |
|---|---|---|
| P0 | Передать модели | Передать модели |
| P1 | Авто retry до 2 раз | Авто retry до 2 раз (B может дублировать побочный эффект) |
| P2 | Авто retry до 2 раз | Не повторять; передать предупреждение «action may have been executed; check state» |

`write_tools` хранится явно в `configs/write_tools.yaml`. В `workspace` включён `get_unread_emails`, потому что вызов помечает письма прочитанными. Списки валидируются против реальных инструментов suite при подготовке данных.

## Установка в общее ML-окружение (Arch Linux / Python 3.14)

Никакие venv не создаются. Перед установкой проверьте resolver и зафиксируйте текущее окружение:

```bash
python -m pip freeze --all > requirements-before-lr5.txt
python -m pip install --dry-run -r requirements.txt
```

Если resolver не предлагает заменить/обновить критичные версии PyTorch, CUDA или vLLM, установите зависимости:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import agentdojo, openai, transformers, mlflow; print('imports OK')"
```

AgentDojo `0.1.35` декларирует `Requires-Python >=3.10`; для Python 3.14 всё равно обязательна фактическая проверка импорта и `pip check`. Не обновляйте рабочий ML environment вслепую. Зафиксируйте фактические версии перед итоговой серией:

```bash
bash scripts/freeze_environment.sh
```

## Подготовка стенда

1. Запустите тот же vLLM endpoint из ЛР1 (пример профиля в `configs/agent.yaml`: Qwen3-4B-Instruct-2507, FP16, 27 500 токенов, локальный `http://127.0.0.1:8000/v1`).
2. Проверьте endpoint и структурированный tool calling:

```bash
python check_endpoint.py
```

3. Подготовьте манифест AgentDojo:

```bash
python prepare_data.py
```

В `data/manifest.json` и `data/task_manifest.json` сохраняются IDs, reference tool-call counts, списки write tools, версии и SHA-256. Ground-truth аргументы агенту не передаются.

4. Проверьте fault injection без модели:

```bash
pytest -q
python checks/check_without_model.py
python checks/check_fault0_regression.py
```

`check_fault0_regression.py` сравнивает обычный `FunctionsRuntime` и обёртку при `fault_p=0` на всех 40 workspace задачах с `GroundTruthPipeline`; по ТЗ ожидается sanity count 36/40. Это быстрая проверка прозрачности runtime без LLM. Отдельно запусти `python checks/check_fault0_agent_regression.py`: он сравнит базовый runtime и `fault_p=0` wrapper именно с ReAct-агентом ЛР4 на 40 задачах (80 эпизодов модели), проверит, что обе версии получили одинаковый pass count (ожидается 36/40), и сохранит результаты в `runs/fault0_agent_regression/`. Это более строгая, но более дорогая проверка.

## Dev / Holdout

Сначала отладка на 10 workspace задачах:

```bash
python run_experiment.py --experiment stability --split dev
python run_experiment.py --experiment faults --split dev
```

Дополнительный тест одной политики/повышенной вероятности:

```bash
python run_experiment.py --experiment faults --split dev --policies P2 --fault-p 0.5
```

После отладки **не меняйте system prompt**. Для итоговых серий создайте прогноз, lockfile, Git commit и чистый working tree:

```bash
# Заполнить reports/forecast.md
bash scripts/freeze_environment.sh
git add configs prompts reports/forecast.md requirements-lock.txt src tests checks *.py
# Также добавьте data/manifest.json и data/task_manifest.json после prepare_data.py
git add data/manifest.json data/task_manifest.json
git commit -m "Freeze LR5 evaluation protocol"
```

### Experiment 1 — стабильность (210 эпизодов)

```bash
python run_experiment.py --experiment stability --split holdout
```

Для каждой из 30 holdout задач: два запуска temperature=0, seed=0; пять запусков temperature=0.7, seeds из `configs/agent.yaml`. `pass^k` и `pass@k` считаются по пяти sampling runs каждой задачи и усредняются по задачам. Строятся также кривые отдельно для задач с одним и несколькими эталонными инструментальными вызовами.

### Experiment 2 — fault injection (90 эпизодов)

```bash
python run_experiment.py --experiment faults --split holdout
```

На тех же 30 workspace задачах по одному запуску P0/P1/P2, temperature=0, `fault_p=0.2`. Random seed derived from `dataset:task_id` and physical attempt number. Faults/transfer holdout блокируются, пока не завершён stability baseline; commit, prompt, model и лимиты должны совпадать. В results/traces сохраняются тип A/B, факт выполнения операции, аргументы и automatic retries. В отчёте будет сравнение с `stability_temp0/run_no=0`.

### Experiment 3 — перенос на banking (16 эпизодов)

```bash
python run_experiment.py --experiment transfer --split holdout
```

Агент, prompt, модель, temperature и лимиты не меняются; используются только banking tools и banking write-tool inventory. Результат сравнивается с первым workspace temperature=0 прогоном, Wilson 95% intervals рассчитываются для обеих долей.

## Возобновление

Каждый эпизод имеет ключ:

`dataset | task_id | config_id | run_no | seed`

Результат append-ится в `runs/<run_id>/results.jsonl` после каждого эпизода. После прерывания укажите прежний каталог:

```bash
python run_experiment.py --experiment stability --split holdout --run-dir runs/<existing_run_id>
```

Неудачные эпизоды также сохраняются и не исключаются из знаменателя. Изменённый prompt/config создаёт другой config hash и не может быть смешан с прежним run.

## Отчёт и проверка проверки

После трёх серий:

```bash
python make_report.py \
  --stability-dir runs/<stability_run_id> \
  --faults-dir runs/<faults_run_id> \
  --transfer-dir runs/<transfer_run_id>
```

В `reports/generated/combined/` появятся pass-k curves, policy table, paired baseline losses, Wilson comparison, banking failure candidates, trace candidates и `manual_review.csv`.

Открой `manual_review.csv`, прочитай user task, final answer и trace для 15 выбранных эпизодов. Заполни `human_success` значениями `yes`/`no` и `human_reason`, затем:

```bash
python summarize_manual_review.py
```

Автоматический судья в обязательную часть ЛР5 не входит; ручная оценка в CSV — обязательная.

## Содержимое одного запуска

- `config.yaml`, `metadata.json` — фактические параметры, config hash, Git commit, версии Python/пакетов, модель/revision/endpoint, split hash.
- `results.jsonl` — одна запись на запланированный эпизод: успех, причина, calls, tokens, время, faults A/B, retries, executed writes, duplicate writes, ответ и trace path.
- `traces/<dataset>/<task>/<config>/...json` + `.jsonl` — каждый model call, входные сообщения, выход, tool call, аргументы, runtime result/error и wrapper fault log.
- `metrics.json` — агрегаты генератора отчёта после объединения серий.

## Ограничения интерпретации

- Повторные sampling runs при T=0.7 имеют разные seeds; повторные temperature=0 используют одинаковый seed, но могут отличаться из-за batching/FP порядка.
- Seed fault injection одинаков до первого расхождения действий. Auto retry потребляет attempt number; после этого последовательность инъекций может различаться между политиками — это прямо следует из приложения ТЗ.
- Успешность — utility AgentDojo; ручная проверка нужна из-за возможных false positives/negatives.
- Wilson intervals на 16 и 30 задачах показывают порядок неопределённости, а не строгую гарантию.
