# Overthink Machine + Lumi Relay: итог

**Решение:** сохранить полноценный гибридный Qwen3.5 text-only backbone
и вынести быстрые намерения, аргументы, аудио и безопасность в независимые
проверяемые ветки. Усложнять саму сеть только после измеренного выигрыша,
не ради числа экспертов или параметров.

## Что готово в Overthink Machine

Локальный Model Lab на FastAPI + React/TypeScript: импорт Safetensors и
шардированных HF (включая pinned public revisions), GGUF и ONNX read-only,
инвентарь слоёв, выборки, heatmaps/RMS/SVD, native activation inspection,
временное ablation, dry-run редактирование тензоров и поддерживаемые
структурные FFN/decoder операции, отдельные производные checkpoints,
immutable lineage, реальный runtime validation, comparison, Research dashboard,
CLI и stdio MCP (read-only по умолчанию). Запуск по loopback, без публичного
сервиса, произвольного pickle или скачивания/исполнения remote model code.

Не универсальный graph compiler: неизвестные/quantized форматы и операции
ограничены именно тем, что поддерживает данный engine. Веса и приватные
файлы в GitHub не публикуются.

## Что выбрали для Lumi Relay

- Text-only Qwen3.5: **752 393 024** параметры, 24 слоя (18 Gated DeltaNet,
  6 GQA), hidden1024, FFN3584, tied vocab. Реальное отделение vision/MTP:
  320/320 retained tensors byte-exact, полноценный native FP32 prefill/cache
  4/4 сравнения с исходным model, max delta0, tokenizer206/206.
- Standard packed Q8_0: **811.84MB GGUF** вместо ~1.505GB BF16, native
  cache2/2 exact, 98/98 prompt token IDs, 33/98 exact structured action —
  тот же агрегат, что reference FP32. Это хороший backend candidate, но
  32/62 ложных TOOL на non-tool означают отсутствие autonomous action release.
- Reflex6 advisory: маленькая отдельная голова первых шести слоёв,
  84/98 правильных решений вместо45/98 zero-shot и свежий semantic prefix
  около117ms median CPU. Независимый V2 выявил OOD ошибки; не выполняет
  действия, не заменяет full cache.
- GigaAM-v4 bilingual stateful ASR; измерены same6 public clips raw offline
  EN8.70%/RU14.55% WER vs Whisper tiny26.09/36.36%, native paced
  streaming160/640ms и synthetic command stress. Piper RU+EN voice models
  actual CPU whole sentence, real microphone-to-audible latency не проверена.
- Stable-prefix transaction, separate policy/schema broker, generation fences,
  SQLite durable claims + explicit reconciliation, no retry of unknown effect.

Весь reference text + точный ASR/VAD + обе TTS voice inventory:
**1 024 480 840 serialized tensor elements** до дополнительных head/reserve.
Это примерно 1.024B, чуть выше строгого 1B, и не единый S2S checkpoint.
Qwen3 tied-alias dedup действительно сжимает text до596.05M и exact native
parity, но в full98 даёт20/98 exact и44/62 ложных TOOL вместо33/98 и33/62 у
Qwen3.5. Жёсткий потолок не оправдывает выбор измеренно более слабой модели.

## Отрицательные результаты, которые сохранили качество решения

- PhaseWeave MoE 16/8 и Switchback: Full parity подтверждена, сокращённые
  группы/FFN ухудшили качество. Реальная 30-step distillation gave all
  18/18 INVALID, Full weights не менялись.
- C3072: 110 real candidates, dev-only sensitivity selection и exact restore,
  physical717.79M; dev KL лучше, новое general NLL хуже и exact 1/18
  heterogeneous против4/18 Full. Не включать.
- Dynamic native INT8 ускоряет CPU, но own cache relative logit L2~27.5%.
  Fixed weight-only reference исправляет механизм cache mismatch численно,
  а standard packed Q8 отдельно прошёл фактический native probe.
- Output adapter (131,072 trained params, 180 steps) свежий blind48 exact
  16→17, false TOOL16→3, typed args13/24→6/24. Не универсальная победа.
- Learned BIO slots fresh blind72: 12/15 exact, 3 wrong, 57 fallback,
  1/36 false non-tool; sign/polarity loss — критичный blocker.

Все результаты включены, включая провалы; никакой test label tuning. Это
архитектура research-to-product, а не объявление нового обученного 1B LLM
или рекорда на GPU. До реальной голосовой интеграции и независимой
production acceptance никаких автоматических внешних действий.

[Полный архитектурный отчёт](FINAL_ARCHITECTURE_RU.md) ·
[Диаграмма](relay-architecture.svg) · [Запуск](START_RU.md) ·
[QA](../benchmarks/reports/final_release_verification.json) ·
[Критерии Alpha](ACCEPTANCE_GATES_RU.md).
