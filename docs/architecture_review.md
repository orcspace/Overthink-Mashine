# Lumi Relay 1B — независимое ревью архитектуры (29 декабря 2026)

**Решение:** PhaseWeave V2 стоит оставить как эксперимент по динамической ёмкости, но не объявлять её самой быстрой для локального assistive AI. Для первого релиза я бы параллельно тестировал более простого плотного ученика Qwen с уменьшенной FFN. Победителя определяют только скорость и качество на целевом GPU/CPU, а не число экспертов. Ни один результат ниже не является замером новой модели.

## 1. Что меняет исследование

- [Slicing and Dicing (2026)](https://arxiv.org/abs/2605.11689) проверяет более 2 000 обучений MoE до 6,6B параметров. Ёмкость и гранулярность экспертов важны; нет доказательства, что конкретно 16 экспертов по 448 оптимальны после upcycling маленькой Qwen. Сначала оставляем простой dropless routing.
- [Consumer/edge MoE study (2026)](https://arxiv.org/abs/2606.21428) установило ограничение памяти/dispatch у OLMoE-1B-7B на Apple M2 Pro и Jetson Orin Nano. В измеренном edge backend routing занимал менее 9% вычисления MoE-блока. Это не универсальный запрет MoE: исследование относится к конкретным моделям и двум устройствам. Оно запрещает делать вывод о скорости по active params.
- [D2DMoE](https://arxiv.org/abs/2310.04361) показывает потенциал динамического выбора числа частей FFN после специальной регуляризации и подготовки модели; [Prox (2026)](https://arxiv.org/abs/2607.27591) изучает маски промежуточных каналов SwiGLU и сообщает до 1,99× ускорения при 70% FFN sparsity на своих тестах. Это мотивирует измерять salience, но результаты нельзя переносить на Relay без реализации GPU kernels и тестов RU/EN.
- [Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/abs/2407.14679) и [Minitron](https://arxiv.org/abs/2408.11796) описывают структурное pruning + distillation вместо обучения с нуля. Их модели крупнее Relay; проверяем совпадающий по вычислениям компактный dense-вариант как обязательный контроль.
- [Нативный Qwen3.5 decoder](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen3_5.md) использует 3:1 Gated DeltaNet/Gated Attention; отсутствие causal_conv1d/flash-linear-attention означает медленный fallback. FlashAttention не ускоряет DeltaNet и не является отдельным типом весов.
- [LFM2.5 Instruct/Audio](https://www.liquid.ai/blog/introducing-lfm2-5-the-next-generation-of-on-device-ai) — полезные внешние контроли: author-reported высокая эффективность гибридного 1.2B текста и native 1.5B audio. Это результаты разработчика, не доказательство лучшего RU/EN качества на нашей карте. [Pipette](https://www.liquid.ai/blog/pipette-on-device-ai-benchmarking-by-liquid-ai) отдельно варьирует model/runtime/device/quantization/context — правильный подход.
- [Speculative Decoding: Performance or Illusion? (2026)](https://arxiv.org/abs/2601.11580) показывает разрыв между теоретическим и реальным ускорением, значительную стоимость verification и зависимость acceptance от запросов. [Liquid DSpark (2026)](https://www.liquid.ai/blog/lfm2.5-dspark) демонстрирует реально оптимизированные drafter kernels на CPU/GPU, но их выводы не переносятся автоматически на Qwen. Начать с штатного MTP в поддерживающем runtime, сравнить on/off, затем учитывать принятые токены/цикл и overhead отката GDN.
- [Retrofitting Recurrent Depth (2026)](https://arxiv.org/abs/2608.11233) исследует Qwen2.5-0.5B на контролируемых задачах. Результат обосновывает эксперимент, но не подтверждает универсальное рассуждение, автоматический выбор глубины или перенос на диалог.

## 2. Отправная точка: точные размеры, а не название 0.8B

Официальная [конфигурация Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) и формы [native model code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py): 24 слоя, hidden d=1024, FFN H=3584, 18 DeltaNet, 6 GQA, vocab 248320 и tied embedding/head.

Параметры text backbone, исключая vision encoder и отдельные MTP-веса:

| Тензоры | Расчёт | Параметры |
|---|---:|---:|
| tied embedding / LM head | 248320×1024 | 254,279,680 |
| 24 SwiGLU FFN | 24×3×1024×3584 | 264,241,152 |
| 18 DeltaNet | 18×10,543,264 (QKV, Z, A/B, out, conv, state bias, norm) | 189,778,752 |
| 6 gated GQA | 6×7,340,544 (Q+gate, K/V, out, Q/K norm) | 44,043,264 |
| Pre/post norm + final | 49×1024 | 50,176 |
| **Всего P₀** | | **752,393,024** |

22 преобразуемых FFN — 242,221,056 весов; это **32,19%** базы. Тied head один составляет ≈254,28M весов. Суммировать embedding и head нельзя; они одни и те же веса. Если декодирование упирается в пропускную способность памяти, идеальное уменьшение FFN наполовину даёт лишь 16,10% меньший поток весов, то есть ~1,19× (без dispatch). При уменьшении на четверть — ~1,09×. Это упрощённая верхняя модель для экономии чтения весов, не гарантированный предел всех оптимизаций и не latency benchmark.

## 3. Две архитектуры

### A. PhaseWeave-Elastic V2.1 (~996.3M text)

Сохраняем embedding, attention, GDN cache/state, все norm. Первый/последний FFN — dense. Каждый из 22 средних FFN разбивается на 8 непересекающихся групп по 448 исходных каналов, затем дублируется в две копии каждой. 16 хранимых экспертов, один из каждой активной группы. Не делать глобальный top-k 16: он может выбрать обе копии и потерять исходную группу.

У FFN вида y=D(silu(Gx)⊙Ux) сумма вкладов разрезов эквивалентна dense с точностью порядка FP-суммирования. На этапе полной конверсии включаем восемь групп, каждая с весом 1. Softmax по всем 8 группам изменил бы масштаб исходной функции. После конверсии и distillation пропускаем 4/2/0 групп. **Пропуск групп не является function-preserving.**

Сделать независимые logits для двух решений: 8 utility logits («нужно ли вычислять группу?»), 16 logits («какой дубликат группы?»), без bias. Не пытаться использовать max logits пары как достоверную salience без обучения.
- 22 новых двойных FFN вместо исходных: +242,221,056.
- Router 22×1024×24: +540,672.
- Text model subtotal: 995,154,752.
- Shared latent refinement block: pre-RMSNorm (1024), SwiGLU 1024→384→1024 (1,179,648), residual gate (1) — +1,180,673.
- **Итого 996,335,425 stored.** MTP, vision, ASR/TTS и runtime storage не входят.

| Режим | Группы/активные эксперты | FFN width | Номинально задействованные text weights до loop | С 1+ выполненными шагами loop |
|---|---:|---:|---:|---:|
| Reflex | 4 из 8 (4 из 16) | 1792 | 631,823,168 | 633,003,841 |
| Conversation | 6 из 8 (6 из 16) | 2688 | 692,378,432 | 693,559,105 |
| Full | 8 из 8 (8 из 16) | 3584 | 752,933,696 | 754,114,369 |

Это учёт используемых весов; число executed FLOPs, KV traffic, GPU warp occupancy и суммарная задержка зависят от реализации. Повторение loop не увеличивает stored params, но увеличивает вычисления. BF16 raw stored bytes ~1.993 GB; Q4 raw ~498 MB, без overhead scales/alignment/kernel workspace.

На старте копии одинаковы: выбор клона бессодержателен. Нужны обучение util-head на teacher ablation (падение NLL/logits при выключении группы), краткое разведение клонов после parity, load-balance и измерение collapse. Hard argmax не даёт стандартного градиента. Тренируем utility/choice с differentiable proxy/STE или imitation labels, затем обучаем student при фиксированном k=8/6/4, mixed budget и KL teacher. Не называть semantic specialists без наблюдаемой специализации.

### B. PhaseWeave-Compact / dense student (693.0M text), мой фаворит первого продукта

Сохраняем тот же 24-слойный гибрид и первый/последний FFN. Для 22 средних слоёв на независимом RU/EN calibration корпусе оцениваем важность каналов, затем убираем согласованные строки gate/up и столбцы down. Сначала width 3072, потом 2688, восстанавливаем качество distillation. Не выкидывать каналы просто по индексам и не менять hidden size/attention/tokenizer.

- Сокращение 22×3×1024×(3584−2688) = 60,555,264.
- Dense student C2688: 691,837,760.
- Тот же latent loop, если он действительно полезен: +1,180,673.
- **Итого 693,018,433 stored**, используемых в обычном пути 691,837,760.
- Optional Compact-C1792: 631,282,496 без loop; 632,463,169 с loop. Это агрессивная гипотеза, не второй release до quality gate.
- BF16 raw C2688 ≈1.386 GB; Q4 raw ≈346.5 MB без overhead.
- MTP/vision/audio исключены так же, как у A. Нативный KV/GDN остаётся совместимым; изменение ширины только части слоёв всё равно требует отдельного loader и перевода в runtime, не обычная правка общего intermediate_size в config.

A Conversation и B C2688 имеют одинаковую номинальную ширину вычисления FFN, но B требует меньше памяти, не собирает разрозненные эксперты и не нужен per-token dispatch. A может выиграть качеством от дополнительных хранимых весов. Поэтому это честная пара для сравнения. Ещё один контроль: немодифицированная Qwen0.8B на том же quantization/backend. Если B не удерживает качество, вернуться к оригиналу, а не форсировать compression.

## 4. Loop, audio и реальные устройства

**Refinement loop:** после 24-го слоя, до LM head, отдельный stateless residual block:
z₀=h, zᵢ₊₁=zᵢ+α·B(RMSNorm(zᵢ)).
Не прогоняем GDN/attention повторно: иначе convolution/state/KV advance меняет смысл авторегрессии. На старте zero-gate обход (bit-identical), обучаем gate, затем refinement. Проверять одинаковые результаты cached vs uncached, а также 0/1/2 дополнительных прохода при одинаковом общем budget, paired prompts, вычислительной стоимости. Если 2 прохода улучшили только тренировочные puzzle, удалить. Это локальная коррекция hidden state, не доказательство latent general reasoning.

**Voice:** Qwen text не speech-to-speech. Отдельные [GigaAM-v4 streaming](https://github.com/salute-developers/GigaAM/blob/main/README.md) RU/EN и Multilingual-v2 (например, Kyrgyz), endpoint/VAD, streaming TTS. GigaAM заявляет режимы 160/320/640 ms, что необходимо учитывать отдельно от модели. Входящие 20ms PCM → ASR partial → stable токены → предварительный prefill, но provisional суффикс не загрязняет основной state. Перетокенизировать границу при обновлении. У инструмента два этапа: перспективный план из частичного текста, потом commit только после финального intent + schema/policy/permissions; небезопасные действия требуют подтверждения. Barge-in меняет generation epoch и прерывает decode/TTS/audio queue, а delayed tool result не возвращается в новую реплику. [Moshi](https://github.com/kyutai-labs/moshi) и LFM2.5-Audio полезны как контроль более сложных двусторонних speech architectures; не заменяют измерение качества русского/английского.

**Ресурсы:** RTX3070 8 GB допускает попробовать небольшие веса BF16 или Q4 и native CUDA, но runtime, ASR, TTS и конкурирующие приложения уменьшают доступную VRAM. Для 6 full-attention слоёв с двумя KV головами ×256 BF16 K/V cache =12,288 bytes/token (~48 MiB на 4096 токенов, batch=1); DeltaNet state примерно 18 MiB FP32 + conv buffers. Это оценки только тензоров, не peak VRAM. Apple Silicon использовать собственные Metal/MLX/llama.cpp kernels, не рассчитывать скорость через CUDA тесты. 16 GB RAM и 8 GB VRAM подходят для inference experiment; полное обучение/optimizer state такой модели — другая ресурсная задача.

## 5. Killer tests и критерий выбора

До обучения: на оригинальных BF16 весах с FP32 вычислением full 8/8 group conversion → tie logits tolerance заранее фиксируется (например atol/rtol 5e−4); проверить 256+ prompts, ≥4k context, несколько последовательных cached decode steps, greedy token agreement и повторные маршруты для разных seeds. Полный model test предыдущей V1 не доказывает V2, и не доказывает compressed 4/8.
1. **Quality gate**: held-out 300+ RU/EN голосовых намерений, 300+ разговорных реплик, 200+ hard-negative NO_TOOL/HANDOFF/CLARIFY, 100+ correction/barge-in. BFCLv4/IFEval и language perplexity как вторичные ориентиры; главное — tool name exact match, argument exact match, abstain recall, unsafe false positives, correct handling incomplete ASR. Требование ≥95% tool accuracy на локальном осмысленном тесте, non-inferiority A/B vs original (≤2 процентных пунктов на каждой критической метрике) и zero actionable tool commits on partial speech. Если нет достаточно тестов, назвать ограниченный набор, не обобщать.
2. **Actual hardware**: RTX3070 8GB, Apple Silicon отдельно, одинаковые runtimes/precision, fixed prompt=128/512/2048/4096, batch=1, 30 repeats, cold/warm separate. TTFT p50/p95, decode p50/p95, tokens/sec, peak RAM/VRAM, joules/token где измеримо. A/B сравнивать при сопоставимом качестве, одинаковом context, quantization и output lengths. Compare MTP on/off и acceptance/verified step. Не считать synthetic NumPy FFN или CPU tiny latency результатом RTX3070.
3. **Voice**: final speech timestamp→first playable semantic PCM p50/p95, ASR endpoint and stabilization, model prefill, time to first token, TTS cold/warm и RTF отдельно. Цель ≤500ms median простых реплик, ≤900ms p95, барge-in ≤150ms p95; backchannel «угу» не засчитывать как полный ответ. 30 минут непрерывной сессии без роста памяти/зависаний.
4. **Cache integrity**: after partial ASR correction, speculative reject, router budget switch, loop count switch and Stop, compare clean replay from committed sequence; no stale cache, no duplicate action. Fuzz target-window visibility/tool principal and invalid JSON. Tool execution outside model handled by typed policy and idempotency keys.
5. **Select**: baseline first, B C2688 as product candidate; preserve A as research challenger. Choose A only if it wins by a statistically meaningful quality margin at comparable p95/energy/peak-memory or improves end-to-end p95 ≥10% without critical quality regressions. Otherwise B or original. If neither beats baseline sufficiently, optimize streaming pipeline and runtime, not add experts. 1.3× is a target for full stack, not an asserted FFN gain.

No claim of trained new model, GPU results, native speech ability or all-purpose superiority. Document is design review with reproducible arithmetic and test plan.

## 6. Измеренный промежуточный результат: real Qwen layer 11

Официальные веса layer 11 Qwen3.5-0.8B и реальные активации на 126 calibration / 47 held-out токенах из раздельных синтетических RU/EN prompts. Эксперимент `experiments/compact_ffn_probe.py` выбирает salience только по calibration rows, сравнивает относительную/абсолютную важность, пять случайных масок и первый непрерывный срез. Ridge hyperparameter выбирается ещё внутри calibration split (в обоих width выбран relative salience + λ=.1), затем refit на всех calibration rows. Held-out не используется при выборе. Aggregate report: `experiments/real_compact_ffn_report.json`; исходных тензоров/активаций в репозитории нет. Полная packed width 3584 совпала с dense результатом точно в этом NumPy FP32 тесте.

| Width | First slice error mean/p95 | Relative salience mean/p95 | Compact + selected ridge mean/p95 | Group dynamic utility mean/p95 |
|---:|---:|---:|---:|---:|
| 2688 | .358/.439 | .268/.361 | **.231/.351** | .357/.439 |
| 1792 | .549/.660 | .424/.533 | **.357/.520** | .539/.639 |

Error = per-token L2 residual / dense FFN output L2. Меньше лучше. Compact заметно лучше данного grouped routing control в одном слое, но даже .231 — существенная ошибка, не допускающая вывода «модель сохранила качество».

FP32 NumPy CPU, один BLAS thread, 25 интерливированных замеров, 4 warmup, одни и те же held-out rows каждого раунда; настоящие матричные вычисления gate/up/down, без полной dense работы в sparse пути. Медиана batch=1: original dense 2060 µs; compact2688 1627 µs (1.266×) vs grouped dynamic 1765 µs; compact1792 1051 µs (1.961×) vs grouped dynamic 1115 µs. Batch=8: оригинал 6873 µs, compact2688 5197 vs grouped 6691, compact1792 3530 vs grouped 4618. Это **один CPU FFN**, не whole-model GPU, не ускорение продукта Lumi, не voice first-audio.

Следующий эксперимент `experiments/compact_native_probe.py` физически уменьшает все 22 middle FFN до 2688, распределив отдельные train/dev prompts. Он проверяет реальные полные logits(prefill/cache), count и timing до/после; ожидается ненулевая деградация, затем требуется полноценная distillation. Код проверен synthetic PyTorch tests, не считать это заменой реальному тесту модели.

## 7. Новый компромисс: Switchback FFN (~813M stored text)

Вместо жёсткого выбора Sparse A vs Compact B предлагается **dual-width dense**: физически переставить строки gate/up так, чтобы 2688 важных каналов стали непрерывным префиксом; соответственно переставить столбцы полного down. Хранить отдельный узкий down_fast (в него свёрнут обученный residual correction). Fast выполняет только prefix gate/up и down_fast, Full выполняет оригинальные 3584 канала и соответствующий полный down. Gate/up не дублируются, prefix — view, экспертных gather/scatter нет. Полный режим сохраняет математическую исходную функцию, но возможны FP-округления из-за перестановки суммы.

- 22 × 1024 × 2688 = **60,555,264** дополнительных весов down_fast.
- **812,948,288 stored text**, если не добавлять loop/heads (vision/MTP/audio вне этого бюджета).
- Fast nominal 691,837,760; Full nominal 752,393,024. С опциональным shared loop всё ещё **814,128,961 stored text**.
- В режиме Fast качество зависит от calibration/distillation. В режиме Full после предыдущих Fast токенов собственный cache/state всё ещё построен изменёнными активациями; для восстановления pristine Full sequence требуется повторный prefill от согласованного committed snapshot. Не выполнять переключение посреди подтверждённой транзакции инструмента, не повторять side effect при replay.

Проверка формы на real layer 11: `experiments/switchback_ffn_probe.py` + aggregate `experiments/real_switchback_ffn_report.json`, 126 calibration / 47 held-out. На 2688 Full vs dense max abs 1.788e−7, normalized p95 4.775e−7, allclose (5e−4) pass. Fast vs standalone Compact с теми же матрицами — точно 0.0. На 1792 Full max abs 1.49e−7, Fast vs Compact 0.0. Shared memory views и physical/active count тестируются отдельно. Но Fast vs teacher сохраняет те же существенные ошибки Compact (.231 mean/.351 p95 для width2688); без distillation доверять Fast нельзя.

**Обновлённая рекомендация:** Switchback — наиболее полезный компромисс для последующего эксперимента, поскольку сохраняет Full path и позволяет проверять узкий dense Fast без отдельного полного набора FFN. Compact остаётся контролем стоимости, MoE — исследовательским контролем качества. До полноценной проверки Switchback/Compact на всей модели и целевом оборудовании base Qwen остаётся безопасным default.

Related prior art: [MatFormer: Nested Transformer for Elastic Inference](https://arxiv.org/abs/2310.07707) trains nested FFN blocks jointly and reports a 850M decoder with submodels 582M–850M; [DynaBERT](https://arxiv.org/abs/2004.04037) uses importance-based rewiring and distillation to support multiple widths; [MatMamba](https://arxiv.org/abs/2410.06718) applies nested dimensions to SSMs. Поэтому не заявляем изобретение общей идеи dynamic/elastic FFN. Конкретная гипотеза Switchback — ретрофит предобученной гибридной Qwen3.5 с отдельной calibrated down_fast и сохранённым исходным Full path, а успешность проверяем описанным опытом.

## 8. Native проверка Switchback / Compact, все 22 средних слоя

`experiments/compact_native_probe.py` реально загрузил один официальный
Qwen3.5-0.8B (revision `2fc06364715b967f1860aea9cf38778875588b17`) FP32 CPU
и зафиксировал результаты в `experiments/real_compact_native_report.json`.
16 отдельных RU/EN calibration prompts (198 token rows), 8 development
prompts (104 rows) для выбора регуляризации; две другие короткие контрольные
фразы для сравнения logits. Все 22 слоя 1..22 изменены физически, 0/23
остались dense. Никаких модельных весов или токеновых активаций в отчёте.

- Base: 752,393,024 уникальных text params; с загруженным, но не используемым
  здесь vision 852,985,920. MTP в этом runtime не загружался.
- Switchback: 812,948,288 text params хранятся, ровно 60,555,264 дополнительных
  down_fast; nominal active Full 752,393,024 / Fast 691,837,760.
  **Full vs original: 4/4 prefill/cache checks прошли, argmax 100%, max
  logit delta 2.67e-5**, в пределах заявленного numerical tolerance.
- Native Fast vs physically shrunk Compact: **4/4, max delta 0.0**.
  Compact действительно содержит 691,837,760 text params (792,430,656
  с vision). Уменьшение ровно 60,555,264, без маскирования исходной ширины.
- Fast без коррекции: 4/4 allclose FAIL (ожидаемо); prefill argmax EN 87.5%,
  RU 66.7%, cached next token 100% на обеих фразах.
  После ridge refit (22 независимых коррекции, выбор lambda на dev):
  prefill EN 100%, RU 88.9%, cache 100%/100%; 4/4 allclose всё ещё FAIL.
  RMS logit drift четырёх probes 0.605/0.645/0.798/0.967 →
  0.559/0.562/0.666/0.739. Средний per-layer dev residual 0.293 → 0.248;
  это не downstream task accuracy. No-refit max drift 4.665,
  refit max drift 4.813, поэтому даже улучшение средней ошибки не гарантирует
  исправления всех выбросов.
- Контролируемое чередование Full/Fast на одном экземпляре, 10 прогретых
  измерений каждого режима, короткий prefill + 1 cached step, 4 threads:
  Full p50/p95 785.57/1019.52 ms, Fast 717.03/977.49 ms.
  Отношение p50 = 1.096×; только локальный диагностический benchmark.
  Отдельно measured native base p50 656.14 ms (p95 906.09);
  физический Compact без коррекции 736.63 ms и после refit 562.85 ms,
  хотя их размеры совпадают. Это указывает на шум измерений: нельзя
  объявлять Fast стабильно быстрее оригинала или публиковать 1.3× ускорение.
  CPU fallback без fused linear-attention kernels; GPU, quantization, ASR/TTS
  не проверены.

**Выбор:** Full Switchback сохраняет плотную исходную модель в том же
дереве весов и теперь проверен на уровне целой модели; Fast остаётся
экспериментальным режимом, без достаточного evidence качества. Full
включается с fresh state/replay, а не как магическое восстановление
прошлого сжатого cache. Перед релизом нужны независимая большая
held-out tool-generation suite, обучение/дистилляция и целевой
GPU/quantized runtime benchmark. Ускорение без качества не является
победой.

### Дальнейшая проверяемая гипотеза

Работы [FLAP](https://arxiv.org/abs/2312.11983) и
[Minitron](https://arxiv.org/abs/2407.14679) подтверждают, что поиск
неравномерного структурного бюджета и восстановление после pruning —
осмысленные направления, а не доказательство результата конкретного Lumi.
FLAP использует адаптивный поиск глобальной структуры и компенсацию
выходов. Авторы Minitron на своих моделях предпочли width pruning depth
pruning и KL distillation при сохранении глубины; их масштаб обучения
несравним с маленьким CPU-пилотом. Поэтому следующий тест — фиксированный
суммарный FFN width с распределением по слоям, найденным только на dev,
затем student-aware последовательный ridge к teacher hidden states и
малый distillation pilot только для down_fast. См.
`experiments/heterogeneous_ffn_probe.py` и
`experiments/sequential_switchback_probe.py`. Качество оценивается
отдельно, Full исходные веса остаются заморожены.

Для неоднородной ширины с бюджетом Σ w_i = 22×2688 номинальный
Fast остаётся 691,837,760 text params. Если f средних слоёв получили
исходную ширину 3584 и их native MLP используется без второго down,
stored text = 812,948,288 − 3,670,016 × f. Уменьшение stored params
не является автоматическим ускорением: width choices кратны 448/64,
но не все кратны 128; нужны совместимые quantized kernels и замеры.
Не вводим token-level width switching в релиз. Выбор режима безопасно
делать на новом turn/session state либо с bounded replay; при малом
реальном выигрыше сохраняем dense+reflex baseline и оставляем Switchback
экспериментом, а не усложняем production ради красивого счёта параметров.

### Реальный dev-only heterogeneous budget (22 layers)

Отчёт `experiments/real_heterogeneous_ffn_report.json`: одинаковый
суммарный width 59,136. Поиск среди 5 разрешённых ширин выбрал
3584 для 1–9, 15–16 и 1792 для 10–14, 17–22. Dev proxy —
средняя ошибка восстановления MLP output, нормализованная на
teacher postlayer norm, среди кандидатов с заранее выбранным
по MLP-relative dev loss lambda. 0.10000 (uniform) → 0.05251
(heterogeneous), −47.5%. Это **локальный surrogate**, не общая
точность. Uniform path был восстановлен в исходную модель до
второго сравнения; max absolute logit delta = 0.0, 4/4 parity.

При одинаковом actual числе text params 691,837,760 heterogeneous
на двух контрольных фразах дал mixed результат: четыре RMS
uniform 0.559/0.562/0.666/0.739 → heterogeneous 0.596/0.473/0.673/0.406;
максимальный logit drift вырос 4.813→7.079. Prefill argmax EN
100%→87.5%, RU 88.9%→88.9%, cached top-1 100%→100% обеих фраз.
Обе compact конфигурации не прошли strict allclose. Нельзя объявлять
неоднородное распределение победителем; local dev proxy может быть
неадекватным для накопленной ошибки модели. Dev-selected heterogeneous
используем как заранее определённый следующий learning candidate.
В Switchback-варианте он хранит 772,578,112 text params при том же
691,837,760 nominal active Fast; 11 full middle MLP не требуют
отдельного fast down. Full до обучения прошёл 4/4 сравнения,
max delta 2.38e-5.

### Измеренный native cache

В официальном checkpoint при FP32 CPU, batch=1, 8 tokens:
18 conv states формы [1,6144,4] =1,769,472 bytes суммарно,
18 recurrent states [1,16,128,128] =18,874,368 bytes,
6 K и 6 V [1,2,8,256] =196,608 bytes суммарно.
Total 20,840,448 bytes (unique underlying tensor storage совпадает).
После 9-го cached token K/V увеличились на 24,576 bytes, total
20,865,024; GDN conv/recurrent формы и размеры неизменны.
Это размер измеренных dtype/state tensors, а не весь runtime RAM,
не quantized weights и не GPU allocator reservation.

### Student-aware refit и настоящее CPU distillation (heterogeneous Switchback)

`experiments/sequential_switchback_probe.py` использует исходную
модель в Full как frozen teacher. На 16 train /8 dev prompts собирает
teacher postlayer hidden states, а в Fast — реальные student
post-attention residual и SwiGLU features с уже изменёнными
предыдущими слоями; оптимизирует down_fast к teacher_postlayer
минус student_residual, выбор lambda только на dev. Проверена
native residual decomposition. 11 FFN с половинной шириной
получили student-aware ridge. Dev mean hidden-relative drift
0.190019→0.189743 (всего ~0.15% улучшения); short heldout RMS
0.596/0.473/0.673/0.406→0.596/0.467/0.676/0.411, max drift
7.079→7.103, argmax agreement остался тем же. В 18 matched live
tool cases teacher-only и student-aware оба: 2/18 decision,
0/18 exact action, 4/18 schema valid, 8/12 ложных TOOL среди
не-tool случаев. Компенсация сама по себе не спасла режим.

Затем выполнено ровно 30 реальных AdamW backward steps на CPU,
FP32, trainable только 20,185,088 down_fast params (остальные
852,985,920 загруженных model params frozen). T=2, teacher top32
и агрегированная probability mass остальных токенов, KL loss,
lr=3e-5, gradient clip=1. 20 независимых train (213 completion
tokens), 8 dev (74), 8 JSON-heldout (74), 12 дополнительные
general-conversation heldout (95); только dev KL выбирает checkpoint.
Вычисления teacher-forced; это не полноценное обучение instruction
model, ни human-rated generation quality. Все 30 steps были
конечными, step30 выбран по минимальному dev loss.

| Metric (scaled sparse KL) | Before | After |
|---|---:|---:|
| Train | 0.36922 | 0.26819 |
| Dev | 0.38256 | 0.13986 |
| JSON-heldout | 0.39383 | 0.12510 |
| General-heldout | 0.50980 | 0.60931 |

JSON teacher top1 agreement вырос 37.84%→63.51%, но reference
completion NLL ухудшился 3.452→3.681. General heldout teacher top1
65.26%→60.00%, NLL 2.195→2.372 (Full 1.933). Short native drift
RMS 1.006/0.798/0.925/0.692, max 8.881. Это реальная оптимизация,
но отрицательный результат для широкого качества: JSON-specific
teacher objective не равен качеству реального task execution.
Не следует называть такое состояние production ready.

Окончательный результат generation после distillation: **18/18
INVALID, 0% decision/exact/schema**. Ноль false positive не означает
безопасность: модель не сформировала ни одного валидного ответа.
Дальнейшие 98 cases для этого неудачного checkpoint не запускались.
Full fallback после всех 30 steps: 4/4 parity, max delta 2.384e-5;
SHA256 всех 852,985,920 исходных native parameter bytes (после
согласованной перестановки каналов, без down_fast) совпал точно
до/после `c58c99fdf6c85930e0d39e6b9d9c3e1b4db050bf324d9ed2f2540804600c9e61`.
Это подтверждает, что эксперимент Fast не испортил замороженный
Full, но не утверждает абсолютную численную идентичность каждого
возможного ответа.

Отдельный root-cause bug, найденный реальным прогоном:
Qwen3.5 conditional generation оставляет `model.model.rope_deltas`
даже после text-only generate. Независимый manual cached decode
мог получить position IDs длиной всего mask вместо one-token query
и падал с rotary shape mismatch. `runtime.fresh_text_state`
изолирует этот mutable state для независимых текстовых probes,
сохраняя предыдущее значение после окончания. Проверка native tiny
conditional generation → fresh prefill/cache прошла. Не трактовать
это как разрешение менять состояние действующей multimodal session.

## 9. Последний challenger C3072: dev-only end-to-end sensitivity

Чтобы проверить более мягкую компрессию под строгий speech+language
budget, сравнили uniform 3072 и heterogeneous widths
{2560,2816,3072,3328,3584} при одинаковой сумме 67,584 по слоям 1..22
(0/23 dense). Код `experiments/sensitivity_width_probe.py`, actual
report `experiments/real_sensitivity_C3072_report.json`.
Тот же pinned Qwen3.5-0.8B FP32 CPU. Train salience, separate
ridge-dev и третья отдельная allocation-dev выборка из 12 RU/EN
чат-промптов. Для каждого одного изменённого FFN измерялся
полный model final-token categorical KL, затем проверялись SHA
восстановленных исходных gate/up/down и exact control logits.
Все 110/110 slots прошли восстановление битов и контрольного
выхода, итоговая baseline parity 4/4 max_delta=0.0.
Ширины зафиксированы исключительно по allocation-dev до heldout.

DP при том же количестве активных параметров распределил:
- 3584: слои 1,2,4,5,7,10,15 (7 слоёв);
- 3072: 3,6,8,13,18 (5);
- 3328: 9,11 (2);
- 2560: 12,14,16,17,19,20,21,22 (8).

Single-layer additive dev KL .541265 (uniform) → .337905 (−37.6%);
собранный joint model на той же allocation-dev .387511 → .250924
(−35.25%), top1 58.33% → 83.33%. Это подтверждает полезность
end-to-end sensitivity как dev proxy, **не** победу по качеству.

| Независимый diagnostic | Full dense | Uniform C3072 | Heterogeneous C3072 |
|---|---:|---:|---:|
| Reference continuation NLL (12 fresh prompts, 105 tokens) | 2.72605 | 2.80973 | 2.92531 |
| Scaled sparse teacher KL | ≈0 | 0.24527 | 0.23158 |
| Teacher top1 agreement | 100% | 69.52% | 68.57% |
| Matched 18 exact actions | 4/18 | 0/18 | 1/18 |
| Matched 18 valid schemas | 18/18 | 5/18 | 1/18 |
| False TOOL among 12 no-tool | 8/12 | 10/12 | 7/12 |

Dense matched18 — ранее измеренный same-source, same-protocol
baseline; все direct generation tool результаты неудовлетворительны
и не означают способность безопасно исполнять реальные действия.
Reference NLL — teacher-forced diagnostic, а не полноценная оценка
разговорного качества. Нельзя выбрать heterogeneous по лучшему dev
при худшем независимом NLL; uniform тоже не сохраняет tool accuracy.

Реальная физическая финальная Compact модель: 717,790,016 text
params (818,382,912 с загруженным, но неиспользованным vision),
проверено точное уменьшение и 4/4 packed-versus-physical logits
parity max_delta=0.0. Экспериментальная shared/full Switchback
структура хранила больше: heterogeneous 795,908,928 / uniform
821,599,040 text params, хотя nominal Fast 717,790,016 у обоих.
Нельзя путать этот stored объём с физически компактным вариантом.
Full vision checkpoint не экспортировали и не публиковали.

**Итог:** даже более мягкий C3072 и real end-to-end dev sensitivity
не дали убедительного сохранения качества. Дополнительные blind24
и full98 не запускались, чтобы не тратить compute на явно слабый
direct-generation challenger. Production default не должен
жертвовать проверяемой языковой способностью ради условного
арифметического 1B budget. Сохраняем packed/compact/Switchback
как воспроизводимые исследовательские инструменты и отделяем
typed reflex / policy / fallback от генеративной модели.
