# Как запустить Overthink Machine

Overthink Machine — локальная инженерная лаборатория моделей. Она работает через собственный FastAPI-сервис на компьютере, а не как сайт, который хранит твои модели в интернете. Веса остаются локальными. Репозиторий содержит исходники и результаты экспериментов в текстовом виде, не веса Qwen.

## Windows

Установи Python 3.10–3.12 и современный Node.js (20.19+ или 22+). Открой PowerShell в папке проекта.

```powershell
git clone https://github.com/orcspace/Overthink-Mashine.git
cd Overthink-Mashine
.\start.ps1 -Setup
```

Если PowerShell запрещает выполнение скрипта, не меняя политику можно воспользоваться обычными командами:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe -m overthink.cli serve
```

Открой в браузере **http://127.0.0.1:8765**. Если ты получил ZIP с готовым `frontend/dist`, можно распаковать его, создать venv и установить только Python requirements, затем запустить `.\.venv\Scripts\python.exe -m overthink.cli serve` без npm. Для разработки UI используй обычную полную сборку. Для следующего запуска достаточно `.\start.ps1` или последней команды. Для macOS/Linux: `bash start.sh --setup`, затем `bash start.sh`.

## Первый эксперимент

1. В разделе Models создай Tiny model fixture (реальный маленький локальный safetensors). Это не имитация API.
2. В Architecture посмотри группы слоёв и источник структуры (inferred checkpoint или настоящий serialized ONNX graph).
3. В Tensors выбери матрицу. Посмотри форму, dtype, значения, ограниченную выборку, heatmap и гистограмму. GGUF Q4_0/Q4_1/Q8_0 даёт приближённую деквантизацию выборки, не изменение весов. В Matrix Diagnostics доступны RMS, сингулярный спектр, эффективный ранг, sparsity и nonfinite по ограниченной выборке; это не полный SVD больших весов.
4. В Surgery выбери операцию, сначала Dry run. Проверь shape, параметрический delta и предупреждения. Apply создаёт другой checkpoint; оригинал не перезаписывается.
5. Compare покажет разницу метаданных и выбранных тензоров. Runtime validation (опционально) отдельно проверяет реальный forward/cached decode. При изменении структуры ожидается изменение логитов; cache-vs-fresh проверяет корректность исполнения, а не равенство исходной модели.
6. В Research открой агрегированные результаты настоящих экспериментов с указанием источника, хеша и ограничений. В History найди manifest и lineage. Скачай производный checkpoint, когда это нужно. Для custom MoE/графа требуется поддерживаемый explicit runtime; обычное переименование файлов не делает модель стандартной HF.

## Реальный Qwen

Для базового просмотра достаточно локального `.safetensors` или HF папки с `config.json` и шардированным индексом. Нативная проверка и импорт HF потребуют дополнительных зависимостей:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
```

PyTorch для конкретной GPU/CPU должен соответствовать твоему драйверу и платформе. Установка пакетов не гарантирует CUDA/Flash kernel поддержку.

Пример явного публичного импорта с закреплённым commit (скачает ~1.75 GB весов плюс конфигурацию и tokenizer; только запускай когда нужно):

```powershell
New-Item -ItemType Directory -Force .\models
.\.venv\Scripts\python.exe -m overthink.cli hf-import Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 .\models\qwen35 --download
```

Затем импортируй папку через UI. В Architecture → Runtime можно открыть Activation Inspector для настоящих активаций и временного обнуления каналов в памяти. Для Qwen3.5 голосового ядра есть [отдельный text-only export](text-only-qwen.md) с сохранением всех текстовых весов; vision/MTP удаляются намеренно. Без флага download работа идёт только с локальным cache. Непроверенный Python/pickle не исполняется. Не открывай этот сервис в публичный интернет: текущий релиз рассчитан на доверенный localhost, а не многоарендную систему.

## Для AI-агентов

- [MCP-адаптер](mcp-agent-interface.md): локальный stdio, read-only по умолчанию; отдельная фиксация workspace и разрешение записи производных.
- `python -m overthink.cli --help`
- `http://127.0.0.1:8765/docs` — Swagger / OpenAPI.
- [AGENTS.md](../AGENTS.md) — обязательный инженерный цикл baseline → dry run → новая версия → реальная проверка → benchmark.
- [Итоговая архитектура Lumi Relay](FINAL_ARCHITECTURE_RU.md), [исследовательские отчёты](../experiments/), [benchmark fixtures](../benchmarks/).

---

Если захочешь работать с большой/неподдерживаемой моделью, сначала импортируй только метаданные и посмотри capability matrix. Приложение не обещает универсального execution всего, что можно визуализировать.
