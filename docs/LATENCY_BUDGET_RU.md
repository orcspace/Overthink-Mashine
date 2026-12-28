# Реальная задержка Lumi Relay: что измерено, куда вкладывать оптимизацию

Нельзя сложить p50 разных микробенчмарков и назвать сумму
speech-to-speech latency. Измерения сделаны на CPU, разных процессах,
длинах, числе потоков и данных. Их можно использовать только для
выбора очередности инженерных работ.

| Компонент | Фактически наблюдавшийся результат | Что не измерено |
|---|---|---|
| Stateful GigaAM 160ms context | после запланированного конца prerecorded audio, финал p50 ~252ms EN / 220ms RU; first partial ~1.82/2.24s | реальный микрофон, endpoint decision, AEC, speaker |
| Stateful GigaAM 640ms context | финал ~255/190ms; first partial ~2.24/2.28s; CPU compute RTF ~.315/.282 | те же ограничения; менять context посреди cache нельзя без теста |
| Frozen Reflex6 | fresh semantic-prefix CPU p50 ~117ms, p95~136ms | полноценный decode, exact slots, authorization |
| Full Qwen3.5 native | prompt-only structured output old98 median ~6.15s, модельная генерация | не audible latency и не RTX3070 |
| Piper RU/EN | resident whole-sentence p50 ~209/216ms, p95~372/555ms | реальный streaming PCM, playback, quality |
| Durable controller | in-memory transitions microseconds, SQLite claim tests cross-process | OS action and provider/network latency |

Уже видно, что на CPU Full autoregressive генерация и непотоковый TTS —
не путь к гарантированным 500ms. Даже простая сумма типичных компонентных
медиан ASR-final≈220ms + свежий Reflex≈117ms + complete Piper≈209ms
получается примерно 546ms **до** полноценной языковой генерации,
typed slots и устройства воспроизведения. Не считать это реальным
end-to-end замером или p50 совпадающих наблюдений.

## Что делать для быстрого голоса

1. Держать ASR, text runtime и TTS тёплыми, отдельные bounded очереди,
   CPU threads/resident sessions измерить под одновременной нагрузкой.
2. Проводить безопасную prefill/intent speculation только по stable
   prefix пока человек говорит; не создавать разрешение на действие,
   не произносить «успешно» до факта результата. На retract отменять generation,
   воспроизводить из совместимого checkpoint. Реально проверить пользу
   speculation против обычного one-shot prefill.
3. На Full path измерить time-to-first-useful-token, time-to-first-speakable-clause
   и output token count, не ждать длинный JSON для обычного диалога.
   Early Reflex может избежать генерации для *маршрутизации*, но его результат
   недостаточен для самостоятельного исполнения.
4. Истинный streaming/split decoder TTS для первых осмысленных слов. Piper
   Python runtime в нашем тесте выдавал один полный sentence chunk; это
   ограничение. Эксперимент с реально chunked synthesis, leading silence,
   playback scheduling и interruption должен включать фактические PCM
   timestamps и акустический контроль. Не подменять first audio тишиной,
   filler «угу» или началом вычислений.
5. Включить validated packed weight-only Q8/GPU kernels как инженерный
   challenger, а не урезать FFN вслепую. Реальные dynamic INT8 ускорения
   провалили cache consistency; fixed-weight numerical reference прошёл,
   но не доказал packed runtime latency.
6. Отдельно мерить обработку user barge-in/Stop: pause playback может быть
   немедленной обратимой реакцией на onset; semantic cancellation только
   после подтверждения намерения. Durable broker fencing не гарантирует
   отмену эффекта, уже заявленного внешним исполнителем.

**Главный продуктовый тест:** трассировать одну и ту же реплику от фактического
audio-end через ASR stable/final, text prefix, proposal, optional confirmation,
tool/result, TTS first meaningful PCM ready, playback onset и interruption.
Собрать ≥30 paired warm/cold runs на каждой целевой платформе,
с шумом, длинным контекстом, нормальным диалогом и сложными аргументами.
Не оптимизировать UX только по tokens/s. [Численные acceptance gates](ACCEPTANCE_GATES_RU.md)
и [voice trace format](voice-benchmark.md).
