# Lumi Relay — Reflex / Full Hybrid
### Итоговый исследовательский выбор архитектуры

Цель: маленькая модель для живого RU/EN диалога и надёжных инструментов. Ограничение — около 1B параметров языкового ядра, работа на обычном компьютере (например RTX 3070 8GB и Apple Silicon). **Главный кандидат для первого продукта — исходное native text-ядро + Reflex6 как advisory routing + транзакционная голосовая оболочка. Switchback и другие Fast ветки остаются лабораторными: точность ещё не доказана.** Не объявляем модель обученной, S2S или быстрее других на основании тензорных тестов.

## Решение: three-lane architecture

Вместо одного маленького autoregressive генератора, который и слушает, и решает, и выполняет, разделяем голосовой продукт на независимые контрольные пути:

1. **Native Full text core (752.39M):** используем 24 родных слоя Qwen3.5 (18 Gated DeltaNet + 6 Gated GQA, hidden 1024, FFN 3584). Физически выделяем только текстовые веса, без vision/MTP: все сохранённые тензоры проверены побайтно. Полная ветка сохраняет полезное pretrained ядро. Оптимизированный INT8, Flash/SDPA и аппаратные kernels — отдельные измеряемые варианты, не обещание скорости.
2. **Reflex6:** небольшая обученная голова на первых шести слоях классифицирует намерение. Не тратим многократную генерацию JSON на предварительное решение о том, нужен ли инструмент. Это **совет** маршрутизатору, а не разрешение действовать; false-positive на новых OOD выявлены. Обязателен scope gate, точные typed args, уточнение, Full fallback и независимая политика.
3. **Voice Turn Controller + durable journal:** ASR/endpointing, стабильный префикс, отдельная спекулятивная ветка, commit только после окончательной реплики, отмена по generation ID и очередь аудио. SQLite-прототип сохраняет идемпотентность и состояние заявленного эффекта между перезапусками; не повторяет неизвестные эффекты автоматически. Это не гарантия exactly-once внешнего действия. Реальные ASR/TTS и end-to-end device latency проверяются отдельно.
4. **Switchback (research):** 22 средних FFN упорядочивают каналы; Full 3584 сохраняет исходные матрицы, Fast 2688 использует компактный префикс и отдельную скорректированную down_fast. При смене режимов обязателен чистый replay, потому что KV/GDN несовместимы. Урезанный Fast намеренно выключен, пока независимые метрики не достигнут качества Full.

![Lumi Relay reference architecture](relay-architecture.svg)

Для сложных задач — отдельные небольшие residual-адаптеры после backbone, без обновления KV/GDN на дополнительных проходах. Базовый режим 0 дополнительных шагов. Сравнить 1–2 untied адаптера с shared Loop; синтетическое исследование показало, что shared Loop хуже параметрически сопоставимого untied варианта. Не включать дополнительное мышление по умолчанию до проверки.

## Размер исследовательской ветки Switchback

| Часть | Параметры |
|---|---:|
| Исходное text-ядро Qwen | 752 393 024 |
| Дополнительные down_fast матрицы 22×1024×2688 | 60 555 264 |
| Switchback text core, хранимые веса | **812 948 288** |
| Номинально задействованные text-веса Fast | **691 837 760** |
| Номинально задействованные text-веса Full | **752 393 024** |
| Reflex6 экспериментальный decision head | 6 150 |
| 1 небольшая residual refinement (оценка) | 1 180 673 |

Хранимый объём не равен фактическим FLOP или скорости. Tied embedding/head посчитан один раз. Vision, отдельные MTP weights, ASR и TTS не включены в text-числа. При строгом **1B для всей голосовой системы** (не только ядра) нужен отдельный ledger: два реальных Piper voice ONNX имеют суммарно 31.30M serialized tensor elements, GigaAM-v4 заявляет 238M. Полный text-only Qwen + эти компоненты ≈1.0217B по первоначальному rounded ASR count (≈1.02448B после точной ASR/VAD инвентаризации) до дополнительных head; это чуть выше строгого порога, но гораздо разумнее, чем терять качество при неудачной дистилляции. Варианты меньше 1B требуют отдельной проверки качества. Это не единая S2S-модель.

## Что настоящими экспериментами уже доказано

- Реальная перестройка Qwen (официальный safetensors, pinned revision) в 16/8 MoE на 22 слоях сохраняет полную функцию при всех активных группах: 4/4 численные проверки и совпадение всех 18 строк greedy output. Однако full MoE в исследовательском CPU runtime медленнее dense. Непренастроенные 6/4-групповые режимы ломают качество; при 4 группах все 18 ответов не прошли строгую схему.
- На одном реальном слое при width 2688 компактная коррекция даёт меньшую ошибку, чем learned routed groups. Это диагностический результат, не качество целой модели.
- Настоящий Switchback на 22 слоях: 4/4 численные проверки Full против исходного, 100% argmax на двух фразах и префилл/следующем cached шаге; максимальная разница логитов 2.67e-5. Fast ветка пока не эквивалентна. В CPU-паре Full/Fast median 785.6/717.0 мс (1.096× только внутри прототипа), оригинал p50 656.1 мс — ускорение относительно Qwen не доказано.
- Полностью физически компактная C2688 равна Switchback Fast без refit на проверенных входах. Train-only salience + dev refit улучшают реконструкцию, но полная модель всё ещё отличается от исходной; нужна дистилляция.
- **Reflex6**: 230 train, 60 dev, 98 независимых fixture; 85.71% выбора намерения, 96.43% precision TOOL, 75% recall TOOL (27/36), одна неверная TOOL proposal среди 62 не-tool кейсов; 11.22% abstain. Свежий prefix CPU p50/p95 117.36/135.60ms против depth24 540.64/640.74ms. Это не время слышимого ответа, не генерация аргументов и не разрешение на внешнее действие.
- Реальная int8 диагностика одного слоя: примерно 50.15% размера BF16 с учётом scales, только 1.58% средняя относительная ошибка FFN. Непренастроенный compact BF16 — 75% размера и 26.84% ошибка на той же выборке. Поэтому обязательный конкурент — оптимизированная **полная int8 ветка**, а не только pruning/MoE. Файл диагностики не является готовым/runtime-совместимым GGUF.

## План выпуска и критерии

1. Пинованный text-only Full + Reflex6 + защищённый Voice Turn Controller и durable journal как safety-first исследовательский baseline; без автоактивации быстрых инструментов. Производственную точность подтвердить внешними независимыми примерами.
2. Дообучить отдельный Fast down и/или компактного ученика с frozen full teacher, не изменяя исходный Full маршрут, и измерить полную модель. Если точность не достигнута, включать Full, не заставлять урეზанный Fast.
3. Native Q8/профилированный Q4 и Flash/SDPA + оптимизированный Gated DeltaNet на CUDA/Metal; сравнить реальные p50/p95, VRAM, время от конца речи до первого полезного PCM. Целевой real-time ≤500ms median, но это цель, не результат.
4. Лишь после этих тестов выбирать Fast для безопасных случаев и optional refinement для сложных. Не использовать ранний выход как полноценный autoregressive cache.

## Ссылки

[Детальные вычисления, результаты и ссылки на исследования](relay-design.md) · [Независимое ревью](architecture_review.md) · [Training plan](training-plan.md) · [Численные критерии Alpha](ACCEPTANCE_GATES_RU.md) · [Windows/Metal deployment](DEVICE_RUNTIME_PLAN.md) · [Cache mode protocol](cache-mode-protocol.md) · [Voice benchmark](voice-benchmark.md) · [Native audio roadmap](native-audio-roadmap.md) · [Полный код экспериментов](../experiments/) · [Данные и benchmark reports](../benchmarks/).

[Диаграмма Switchback (исследовательский challenger)](switchback.svg).

## Статистическая проверка решения (одни и те же 98 примеров)

На независимом от первоначального train наборе из 98 синтетических RU/EN сценариев исходная генерация Qwen (zero-shot JSON) выбрала верное решение 45/98 = 45.92%, Reflex6 после обучения только малого head — 84/98 = 85.71%. В 46 примерах оказался прав только Reflex6, в 7 — только dense. Wilson 95% интервалы: 36.39–55.75% и 77.44–91.30%. Это приблизительная выборочная неопределённость, а не доказательство обобщения на реальных пользователях; сценарии могут быть коррелированы и обучающие протоколы отличаются.

Не надо приравнивать классификацию к готовому действию: dense exact action 33/98, Reflex6 не генерирует аргументы. Неверные предложения TOOL среди 62 non-tool: 33 у dense против 1 у Reflex6, но recall TOOL падает с 30/36 до 27/36. При повторном native запуске метрики решения совпали. Отдельная 9-tool голова: 21/23 точных предложений имени вместе с решением, 75 fallback. После консервативной typed binder — лишь 3/36 точных предложений среди gold tool кейсов, 0 ошибок на этой малой выборке, 95 fallback. Таким образом, Reflex6 нужен для маршрутизации/отказа от ненужных инструментов, а не как автономный исполнитель.

[Воспроизводимый paired report](../benchmarks/reports/paired_reflex_analysis.json) · [Результаты joint native rerun](../benchmarks/reports/frozen_qwen_reflex_joint.json).

## Более сложная проверка переноса, 108 новых сценариев

После первого head создан отдельный 860-примерный обучающий набор. Variant selection проведён только на dev, до чтения результатов нового blind holdout; нормализованных точных совпадений между всеми train/dev/test наборами нет.

| На новом 108-case holdout | Изначальный head | Расширенный head |
|---|---:|---:|
| Верное решение | 57.41% | 76.85% |
| TOOL recall (40 gold tool) | 18/40, 45% | 36/40, 90% |
| Ложные TOOL (68 non-tool) | 9/68 | 12/68 |
| Сырой выбор имени инструмента, gold tool | 33/40 | 38/40 |
| Совместный правильный decision + name | 12 | 28 |
| Ошибочные совместные предложения | 5 | 7 |
| Точные typed-argument предложения | 0 | 0 |

Это важный отрицательный результат: улучшение классификации не означает улучшение безопасности. Расширенный head лучше переносится на новые формулировки и резко повышает recall, но ошибочно пытается действовать для новых unsupported задач. Из 12 неправильных TOOL proposals 11 приходятся на out-of-scope. Оба прежних conservative binder отказались от всех заданий на новом наборе. Нулевую долю ошибочно выданных аргументов нельзя считать 100% точностью при нулевом покрытии.

На исходных 98 расширенный head получил 74.49% decision против 85.71%, то есть есть trade-off, не универсальная победа. Для продукта нужен **явный scope gate + проверяемые typed contracts + уточнение/полный fallback**, а не один классификатор. [Полный отчёт](../benchmarks/reports/frozen_qwen_reflex_expanded.json).

## Почему fixed-width не обязательно оптимален

При равном суммарном бюджете средних FFN (59 136 каналов) динамическая оптимизация по dev-реконструкции выбрала 11 полных width 3584 и 11 width 1792 вместо 22×2688. Proxy reconstruction error снизилась примерно на 47.5%, однако независимая проверка complete model показала смешанные результаты и больший max logit drift (4.81→7.08). Значит, наивная layer-local ошибка недостаточна для выбора качества whole-model. Heterogeneous width — экспериментальная ветка, не подтверждённая замена однородной. Для этой конфигурации понадобится лишь +20 185 088 отдельных fast down weights; хранимый текстовый Switchback ~772.58M. Проведена teacher/student-aware последовательная коррекция и реальное обучение отдельного Fast down, но результат не стал релизным.

[Отчёт по heterogeneous width](../experiments/real_heterogeneous_ffn_report.json). [Расчёт памяти гибридного KV/GDN cache](hybrid-cache-budget.md).

### Независимый blind v3: полный девяти-инструментный grammar

Новый консервативный typed gate был заморожен на train/dev до получения независимого набора. На dev: 36/36 точных tool, 0/48 ложных non-tool. На **120 новых blind RU/EN случаях**: 72 gold TOOL, 3 предложения, только 2 точных, 1 неверное, 117 fallback. Exact precision 66.67% (Wilson 95% 20.77–93.85), gold coverage 2.78% (0.77–9.57); ни одного ложного TOOL среди 48 non-tool, но верхняя граница Wilson 7.41%. Ошибка в идентификации literal argument при поиске документов (грамматически допустимое значение, семантически неверное). Семь из девяти инструментов не покрыты ни одним точным предложением. После теста правила не менялись.

**Вывод:** ручной грамматический fast gate полезен лишь для ограниченного, заранее формализованного интерфейса; не годится как основная обработка свободной естественной речи. Обязательная архитектура — schema-grounded извлечение аргументов с моделью, проверка фактического значения, уточнение при неоднозначности, отдельный executor с политикой полномочий. Ни ML head, ни простая грамматика не могут самостоятельно «разрешить» действие.

[Blind v3 результаты](../benchmarks/reports/schema_gate_blind_v3.json) · [Независимый протокол](relay_binder_blind_v3_protocol.md).

## Реальная голосовая часть и ledger

Полная оригинальная модель оказалась достаточно близка к ~1B, если не считать неиспользуемую vision/MTP. Сделан отдельный настоящий text-only export 488→320 тензоров, 873,438,784→752,393,024 параметра, **320/320 byte-exact**, исходный SHA не изменился. Удалены только vision/MTP. Tiny native test и фактическая полноразмерная official runtime проверка conditional→text подтвердили все 4/4 EN/RU prefill/cached проверки **max abs delta = 0.0**. Tied embedding и prompt token IDs совпали, 24 слоя остались, native loaded 852,985,920→752,393,024 (удалено 100,592,896 vision; MTP сам original runtime не загружал). [Native parity](../experiments/native_text_only_parity_report.json). [Отчёт экспорта](../experiments/text_only_export_report.json).

Для качества голосового ввода рекомендую исследовать stateful GigaAM-v4 RU/EN RNN-T 238M (официальная оценка вендора, не наша). Бюджет двух проверенных по ONNX инвентарю независимых Piper voice RU/EN: 31,301,226 tensor elements включая константы; лицензии конкретных pinned версий проверены, GPL runtime требует отдельного внимания. Вместе с Full text-only около 1.0217B. Гипотетический width3072 compact дал бы ≈987.09M, но это не обученная архитектура и не проверенный по качеству результат.

Действительно запустили multilingual Whisper tiny INT8 CPU на шести public FLEURS clips (3 RU,3 EN): non-streaming component p50 436/412ms, micro WER 36.36/26.09%. Быстро, но недостаточно для надёжной обработки голосовых аргументов. Пример со сверхлёгкой моделью показывает, что **сохранение точности речи важнее минимизации количества параметров**. Не объявляем GigaAM проверенным на нашей машине, не переносим vendor WER на наши данные. [Voice comparison, licenses, budget, reproducible tests](voice-model-budget.md).

Реально запущены также обе текущие Piper voices (CPU ORT, 30 warmed whole-sentence calls на язык): RU Denis p50/p95 209/372ms, EN Joe 216/555ms. Каждый вызов выдавал один законченный аудиочанк; это не потоковый PCM и не время до слышимого ответа. [Piper component benchmark](../benchmarks/reports/voice_piper_component.json). Для будущего streaming-производства нужен split decoder или другой действительно потоковый TTS.

[Durable journal](durable-tool-journal.md): атомарный SQLite claim, immutable idempotency key и generation allocator, отдельное состояние EFFECT_UNKNOWN после сбоя, никакого автоматического повторного выполнения неизвестного эффекта. 8/8 новых тестов, включая четыре независимых процесса, competing claims и аварийное завершение после claim; прежние 19/19 turn controller tests также прошли. Это контрольная оболочка, не реальный запуск сторонних действий.

## Реальная дистилляция Fast: почему я не выбрал её для релиза

Выполнены **30 реальных AdamW backward steps** на CPU FP32. Обучались только 20 185 088 параметров 11 fast down-матриц; Full native weights заморожены. Sequential calibration улучшила layer-local dev proxy лишь на ~0.15%. После дистилляции dev sparse KL 0.38256→0.13986; независимый JSON teacher-forced KL 0.39383→0.12510, но general conversation KL ухудшился 0.50980→0.60931, а reference NLL ухудшился и на JSON, и на общем диалоге.

Самый важный показатель: исходная Fast + sequential дали 0/18 точных действий и 4/18 схематически валидных ответов. **Distilled Fast после 30 шагов дал 18/18 INVALID.** Никаких ложных TOOL при полностью невалидных ответах не является успехом. Зато Full после эксперимента прошёл 4/4 native parity (max delta 2.384e−5) и все 852 985 920 загруженных frozen параметров совпали по SHA до/после. Оригинал сохранён, экспериментальные веса не опубликованы.

Следовательно, оптимизация локальной реконструкции или KL на малой синтетической выборке не заменяет реальную инструкционную точность. Выбираем Full основой, а Fast включим только когда он выдержит независимую качественную проверку. Этим экспериментом отказ от сложного MoE/агрессивного pruning обоснован фактическим наблюдением. [Полный sequential/distillation отчёт](../experiments/real_sequential_switchback_report.json).

## Native CPU INT8: скорость выросла, но cache gate провален

На исходном реальном Qwen заменили 72 FFN Linear (264 241 152 параметра) на нативный PyTorch dynamic per-channel INT8. Не изменяли attention/GDN, embedding и tied head. Одинаковые восемь RU/EN prompt и 24 замера:

| CPU операция | FP32 p50/p95 | Dynamic INT8 p50/p95 |
|---|---:|---:|
| Prefill | 481.72 / 1063.15 ms | 293.23 / 609.63 ms |
| Cached decode | 174.86 / 326.45 ms | 126.70 / 318.41 ms |

То есть medians примерно 1.64×/1.38× быстрее для этого backend и набора, а не для полного голоса/GPU. Логический весовой размер FFN 1.057GB FP32→267.39MB INT8 с scale+zero points, не фактическая packed RAM. Но mean relative L2 logits к original **16.54%** и top1 14/16. Хуже всего: у INT8 самой модели cache-vs-fresh средний относительный L2 **27.50%**, top1 только 7/8; у оригинала ошибка порядка 8e−7. Вариант не проходит требуемую consistency и не должен быть default. Возможная причина — динамическая квантизация активаций по разным диапазонам для full sequence и 1-token decode. На независимом tiny native Linear тесте добавление второй строки с 100× диапазоном изменило ответ на ту же первую строку на 0.27083 для dynamic INT8; FP32 и fixed weight-only отличались менее 1.2e−7. Это механизм, а не доказательство единственной причины ошибки полной модели.

Следующий достойный кандидат — fixed weight-only quantization без динамической активационной шкалы и проверка настоящего поддерживаемого backend. [Результат фактического native INT8](../experiments/native_int8_ffn_report.json).

## Если 1B — это жёсткий потолок всего голосового стека

Проверенная инвентаризация GigaAM RNN-T + отдельного VAD + двух Piper: **272 087 816 serialized tensor elements** включая буферы/константы. Независимо от того, какая voice резидентна в RAM, считаем обе. Full text-only + audio = 1 024 480 840; с 2M engineering reserve = 1.02648B. До порога в 1B нужно экономить ~26.5M без ухудшения качества.

Нашли реальную альтернативу: official Qwen3-0.6B в файле фактически содержит **751 632 384** BF16 elements, однако 155 582 464 — полностью идентичная сохранённая копия tied LM head. Отдельный новый checkpoint удаляет только дублированный alias, 310/310 retained tensors побайтно подтверждены, tokenizer/config идентичны source, веса 596 049 920. Таким образом, консервативный ledger с теми же audio models и 2M резервом = **870 137 736**, запас ~129.86M до строгих 1B. Native качество/совместимость сравниваем отдельно. Qwen3 — dense GQA, а Qwen3.5 — гибрид; это разные архитектуры. По аналитике BF16 KV cache растёт у Qwen3 112KiB/token против 12KiB/token у гибридной Qwen3.5. При 3 247 token (один кеш) или 1 720 token (два отдельных кеша) даже raw weights+state гибридной становятся меньше, несмотря на больший text core. Это расчёт, не GPU benchmark.

[Exact alias export](../experiments/qwen3_tied_alias_export_report.json) · [Whole-stack ledger](../benchmarks/reports/whole_stack_parameter_ledger.json) · [Hybrid vs dense memory analysis](../experiments/hybrid_vs_dense_memory_budget.json).

## Малый Output Adapter: реальное supervised обучение, не новая LLM с нуля

Отдельный эксперимент проверяет, можно ли улучшить структурированный вывод
без обучения всего 752M backbone. Замороженный Qwen, отдельный residual
1024→64→1024 (131 072 обучаемых параметра), 116 независимых typed train cases,
36 dev, 180 AdamW steps. По dev-only teacher-forced NLL выбраны step180,
gate1.0. Freeze hash зафиксирован до доступа к original98 и независимому
blind48. Все базовые параметры остались без градиентов/изменений; bypass mode
прошёл 6/6 точных логитных проверок. Gate-on изменяет обычный диалог (max
drift 8.56), поэтому адаптер не следует применять к Full/TALK без отдельной
квалификации. Dev case NLL .26417→.16874, но token-argmax слегка ухудшился;
teacher forcing не заменяет greedy output тест.

На прежних 98 exploratory сценариях exact actions **33/98→48/98**,
decision 45.92→55.10%, schema 91.84→98.98%. Неверные TOOL на 62 non-tool
сократились 33→14 (53.23→22.58%). При этом gold tool-name accuracy
72.22→44.44%, typed args 50→38.89%: adapter стал консервативнее, но всё ещё
ошибается. Ambiguous subset не решён. Это кандидат специализированного
proposal decoder, не аргумент за автоматическое действие. Решение о
переносе принимается только после нового frozen blind48; правила и веса
после freeze не изменяются.

**Новый blind48, frozen paired test:** исходный Full exact 16/48 (33.33%),
адаптер 17/48 (35.42%). Decision 50→47.92%; schema 87.5→100%. TOOL false
proposals среди 24 non-tool снизились 16→3 (66.67→12.5%), но точное имя
gold tool упало 17→12/24 и typed arguments 13→6/24 (54.17→25%). EN exact
41.67→33.33%, RU 25→37.5%. Таким образом, обученный adapter повысил
структурную валидность и осторожность, но **не доказал превосходство по
реально завершённым задачам** на новой выборке; +1 точный случай из 48 не
повод для выбора универсального нового decoder. Не включаем gate-on
по умолчанию; оставляем adapter отдельным research branch. Полный bypass
не меняет исходное ядро.

В blind48 оба варианта exact в 9 случаях, только dense в 7, только adapter
в 8, оба неверны в 24. Wilson95 exact: dense 21.68–47.46%, adapter 23.43–49.56%,
интервалы относятся к малой synthetic выборке. Из 24 non-tool оба предложили
инструмент в 3 случаях, только dense в 13, только adapter ни в одном, оба
отказались от TOOL в 8. Сохранены paired raw synthetic predictions;
независимый пересчёт 15/15 проверок прошёл, включая hashes, frozen base,
полные метрики и paired counts. [SFT report](../experiments/qwen35_output_adapter_sft_report.json) ·
[Read-only provenance audit](../benchmarks/reports/output_adapter_provenance_audit.json).

Фактическая native проверка Qwen3 подтвердила важный скрытый факт: при наличии
двух одинаковых serialized матриц текущий Transformers 5.3, несмотря на
`tie_word_embeddings=true`, загрузил **751 632 384** уникальных параметра
как два отдельных объекта. После нашей byte-exact дедупликации standalone
нативно загрузил **596 049 920**, embedding/lm_head стали одним объектом
и одним storage. 4/4 EN/RU prefill+cached проверок прошли с max delta 0.0.
Native FP32 cache 56 K/V tensors: 8 token 1 835 008 bytes, 9 token
2 064 384, +229 376 bytes/token — формула подтверждена.

На matched18 zero-shot Qwen3 dedup p50 около 2.90s против 6.36s Qwen3.5
dense в исследовательском CPU inference, но exact action лишь 16.67%
vs 22.22%, schema 50% vs 100%, non-tool false 9/12 vs 8/12. Иные
tokenizer/архитектура/длины ответа (Qwen3.5 334 output tokens, median21;
Qwen3 161 total, median7), поэтому сравнение latency **не равно**
ускорению декодера: более короткие и часто менее валидные ответы confound. Меньшая модель — реальный strict-size кандидат,
но не безусловно лучшая по качеству; Full Qwen3.5 остаётся опорой, пока
сравнение полного набора и новая calibration не докажут обратное.

**Полный matched98 результат Qwen3 dedup:** decision 41.84%, exact 20/98 =
20.41%, schema 48.98%, имя 11/36, typed args 7/36, ложные TOOL 44/62 =
70.97%. Qwen3.5 original dense exact 33/98 и 33/62 ложных TOOL.
Таким образом, дедупликация математически/нативно правильная и полезная под
жёсткий размер, но этот меньший baseline существенно уступает по structured
actions и не является нашим главным продуктовым маршрутом. Прямой
автономный tool execution не квалифицирован у обоих. Никакой подстройки
после matched/test. [Native Qwen3 full report](../experiments/qwen3_small_native_report.json).

## GigaAM-v4: настоящий streaming ASR эксперимент

Пинованный MIT RNN-T загружен из официальных safetensors, reviewed class
локально, без trust_remote_code. Реально **238,476,189 trainable params** +
10,624 buffer elements, FP32 CPU, peak ~1.80GB. Отдельная ASR/VAD inventory
учтена консервативно. На тех же шести public FLEURS clips:

| Режим | EN WER | RU WER |
|---|---:|---:|
| Whisper tiny INT8 offline | 26.09% | 36.36% |
| GigaAM raw offline | 8.70% | 14.55% |
| GigaAM formatted offline | 10.87% | 10.91% |
| Native streaming 160ms raw | 13.04% | 14.55% |
| Native streaming 640ms raw | 15.22% | 14.55% |

Это маленькая парная выборка, не deployment WER. В streaming тесте настоящие
native stateful partial/flush с prerecorded paced 160ms packets. 160ms context
даёт first nonempty partial p50 EN1.823s/RU2.243s, финал после запланированного
конца аудио p50 EN252/RU220ms, compute RTF .840/.766. 640ms context:
first partial EN2.241/RU2.275s, финал255/190ms, compute RTF .315/.282.
**Не равно реальному microphone-to-response:** нет живого endpoint,
акустического устройства, полной LLM/TTS интеграции. 640 существенно дешевле
по compute на CPU, 160 быстрее ранний partial EN. Выбирать после hardware
test, не переключать несовместимые streaming states скрытно.

На ещё 24 чистых synthetic Piper command clips (по 12 RU/EN) GigaAM raw head
дал WER EN2.47% / RU1.47%, все критические lexical группы EN11/12, RU12/12;
Whisper tiny на тех же аудио EN16.05%/8 из12, RU63.24%/1 из12. На matched
10dB noisy subset GigaAM raw all-critical EN3/4 RU4/4. Это не parsed semantic
argument accuracy и не естественные реальные голоса. Однако evidence
убедительно выбирает GigaAM-v4 raw head как основной **ASR candidate**,
formatted head для отображения, независимое typed normalization/confirmation
для действий. [Полный native ASR report](../benchmarks/reports/voice_gigaam_component.json).

## Root-cause fix в настоящем runtime модели

Проверка реального layer-drop (24→23, 474 retained payloads exact) впервые
показала failure cached-vs-fresh: max logit delta 0.20483 несмотря на запрос
FP32. Найдена причина: source BF16 config влиял на constructor, а runtime
пропускал cast для requested FP32; также изолирован mutable rotary state.
Исправили actual dtype check/cast и повторили именно реальный checkpoint:
**8/8 native cache checks PASS**, max delta **9.179e−6**, actual FP32 и
неизменный SHA производной. Это доказывает корректность исполнения изменённого
графа, не прежнее качество исходной модели. Ошибочная попытка сохранена в
отдельном отчёте, не скрыта. [До исправления](../experiments/real_graph_api_runtime_before_dtype_fix.json) · [После](../experiments/real_graph_api_runtime_report.json).

**Контрольная ветка fixed weight-only INT8 реально проверена.** Взяли именно
те же per-channel INT8 веса 72 FFN projections (quantization relative L2
0.90136%), но один раз реконструировали их в обычные неизменённые FP32 Linear,
без динамической квантизации input activation. В тех же EN/RU prefill/cache
пробах mean relative logit L2 к reference **1.8336%** вместо 16.54% у dynamic
INT8; top1 **16/16** вместо 14/16. Candidate own cache-vs-fresh relative L2
8.33e−7, max abs1.812e−5, top1 **8/8**, против 27.50% L2 у динамического
INT8. Это controlled evidence, что fixed weight quantization может сохранить
cache correctness, но в данном контроле физические native weights остаются
FP32, поэтому **нет** packed memory/throughput claim. Настоящий Q8 packed
deployment/качественный тест — отдельный эксперимент. [Native weight-only diagnostic](../experiments/native_weight_only_int8_report.json).

### Настоящий packed Q8 runtime, а не NumPy имитация

Официальный llama.cpp b13747 (исходный signed commit и все source blobs
проверены) напрямую сконвертировал нашу standalone Qwen3.5 text-only в
Q8_0 GGUF за ~20.31s, без BF16 промежуточного файла. Размер **811,841,184
bytes** против ~1.505GB Safetensors, SHA источника не изменён. Overthink
Machine реально прочитал qwen35 / 24 layers / hidden1024 / 752,393,024
elements и 284 serialized tensors (151 Q8_0, 133 F32); Q8 numerical preview
finite. Это совместимый packed файл, не реальная VRAM и не уменьшение
parameter count.

Нативный C API проверен без HTTP/TCP listener: loaded 752,393,024
params, 800,881,920 tensor bytes; 18/18 совпадений tokenizer IDs и
2/2 full-vocab cache-vs-fresh checks (248,320 logits, max delta0.0, native
state position проверен). Matched18 exact 5/18 против исходных 4/18,
не-tool false7/12 против8/12, no parse failures. Обычно малая выборка
не доказывает улучшение качества, но это настоящий packed-runtime
кандидат с correct cache behavior. Сравнение полного 98-case набора
проводится отдельно; target CUDA/Metal не проверены.

## Learned slots: почему нужен отдельный семантический слой (blind v5)

Последний независимый challenger учит не длинную JSON строку, а отдельные
intent/scope/tool classifiers и token BIO span boundaries с нормализацией
по девяти typed schemas. Новый train748 (432 TOOL), dev264 (108 TOOL),
3 914 BIO-labelled train tokens; freeze rules and
thresholds **до** нового независимого blind72, без совпадения нормализованных
utterances. Dev calibrated78 точных предложений/0 wrong из108 gold TOOL,
но этот dev не deployment evidence.

На новом blind72 (36 TOOL,36 non-tool): raw21 proposals/15 exact/6 wrong.
Calibrated **15 proposals,12 exact,3 wrong,57 fallback**. Exact precision
80% (Wilson95 54.81–92.95), gold coverage 33.33% (20.21–49.67), false
TOOL 1/36 non-tool (2.78%). При известном gold tool name все typed args exact
16/36, не token F1 и не all-span boundary accuracy. CPU classifier+span
p50/p95 4.62/6.80ms, не общий voice pipeline.

Три конкретных ошибки раскрывают root cause: неправильное извлечение части
инфлектированного города «Великих Луках»; "mute off" превращено в muted=true;
«минус 12» интерпретировано как +12 для неверной TOOL proposal вместо
CLARIFY. Значит, learned span лучше ручного grammar **описательно на разных
наборах**, но потеря отрицательного знака или semantic polarity — достаточный
блокер автоматического действия. Не исправляли правила по blind. Для продукта
предлагаем retrieval grounded in schema, typed normalization и отдельную
проверку sign/polarity/units, не считать confidence разрешением.
[Blind v5 report](../benchmarks/reports/learned_slot_blind_v5.json) ·
[Method and audit](learned-slot-challenger.md).

**Полный packed Q8 native matched98 завершён:** 98/98 tokenizer IDs точно
совпали, все 98 ответов parsed (schema 91.84%). На тех же зафиксированных
prompt и cap48 суммарно **decision45/98=45.92%, exact33/98=33.67%,
typed18/36**, ровно как original FP32 по этим агрегатам; false TOOL 32/62
вместо33/62. Это не полное совпадение всех ответов и не deployment quality,
но сильный результат для **сохранения наблюдаемого baseline качества при
packed Q8**. Native cache прошёл 2/2 full-vocab checks delta0.0. Official
llama-bench CPU 4 threads, 3 повторения: fixed prefill32 tokens median147.75
tok/s, prefill128 median189.40 tok/s, decode16 median20.91 tok/s;
нельзя сравнивать с предыдущей Torch latency напрямую. Текстовый Q8 runtime
теперь наиболее обоснованный компактный кандидат для теста на
RTX3070/Metal, с original FP32 reference для диагностики. **Весовые элементы
не исчезли** (752.39M), уменьшается precision/storage, около0.812GB file.
Инструментальные команды всё ещё требуют policy/clarify и безопасного
исполнения. [Native packed Q8 full report](../experiments/native_q8_deployment_report.json).

## Последняя проверка строгого бюджета: C3072 end-to-end sensitivity

Чтобы убрать всего ~34.6M текстовых параметров, а не агрессивно 60.6M,
проверили средний width3072 и распределение ширины по слоям. Выполнены
**110/110 действительных single-layer candidates** на пяти ширинах с
вычислением whole-model final-token KL на dev. После каждой проверки исходная
FFN SHA и контрольный native логит восстановлены точно. При равных 67 584
суммарных каналах dev-only allocation выбрала 7×3584, 5×3072, 2×3328,
8×2560. Additive dev KL 0.541265→0.337905, совместный joint-dev KL
0.38751→0.25092. Но heldout general reference NLL: Full2.72605,
uniform2.80973, heterogeneous2.92531 — неоднородная модель хуже uniform
на новых текстах. Matched18 exact action: Full4/18, uniform0/18,
heterogeneous1/18; valid schema uniform5/18 vs heterogeneous1/18, ложные
TOOL 10/12 и7/12 соответственно. Physical text 717,790,016 действительно
подтверждён; packed-to-physical parity 4/4 max0.0, но это не восстановление
качества. Ни один C3072 не проходит проверку на нужные задачи, blind24 не
открывался и дальнейшая подстройка не проводилась.

**Окончательный выбор:** не жертвовать pretrained Full ради номинальных
2.5% бюджета. Qwen3.5 native Full text-only + standard Q8 packed deployment
candidate, Reflex6 advisory + независимая policy/typed proposal layer,
stateful GigaAM-v4 и отдельный Piper TTS, transactional turn и durable
idempotency journal. Строгое 1B — отдельный следующий этап обучения/выбора
моделей; текущий референс ≈1.02448B serialized с полноценными audio assets,
без отдельных head reserve. Все модели не являются единой обученной
speech-to-speech нейросетью. [C3072 actual report](../experiments/real_sensitivity_C3072_report.json).
