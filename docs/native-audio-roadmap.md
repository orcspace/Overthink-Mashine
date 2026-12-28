# Native audio roadmap (separate from the verified text checkpoint experiments)

The intended product is a real conversational voice and tool assistant. For the first version a streaming speech recognizer + Relay + speech synthesizer is the lowest-risk path: it allows independent Russian/English ASR, action policy, cancellation and audio quality evaluation. The verified experiments here are text-model surgery and a logic controller, not a native multimodal speech model.

## If we later need a single dedicated speech model

Research target, not trained:
- compact hybrid text backbone with 18 Gated DeltaNet + 6 GQA blocks, preserving a pretrained text model wherever feasible;
- causal audio front end consuming 16 kHz PCM in short chunks, stride/encoder latency and projection to the 1024 hidden representation;
- separate text and audio timing streams, explicit turn-control and interruption state; do not join two modalities by arbitrarily adding raw tensors;
- interleaved text tokens and learned audio representations. Use audio–text paired speech data to align embeddings; text instruction/action supervision stays in the shared linguistic representation;
- dedicated causal audio decoder predicting compressed codec tokens (potentially parallel codebook groups) into a streamable detokenizer; use a learned acoustic model and codec, not the existing Qwen LM output rows;
- text/control/tool head shares stable linguistic state; audio generation must not cause additional external action. Tool calls remain discrete validated decisions from committed intents;
- train encoder/projector and codec head first with frozen text backbone, then controlled joint fine-tuning with text-only replay, speech data, endpoint/interrupt examples and safe tool dialogues; test teacher retention and acoustic quality independently.

Moshi, LFM2.5-Audio and LFM3-Audio provide primary architecture examples: separate encoded audio input, interleaving or parallel audio-token output and streaming detokenization. [Moshi](https://github.com/kyutai-labs/moshi), [LFM2.5-Audio](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B), [LFM3-Audio](https://huggingface.co/LiquidAI/LFM3-Audio-2B). Their model sizes, languages, and measured latency constraints differ; copying their architecture does not transfer trained speech.

### Hypothetical strict 1B allocation

| Component | Budget (not actual trained parameter count) |
|---|---:|
| Compact language backbone | ~692M |
| Causal audio encoder + projector | up to 110M |
| Streaming codec output model | up to 140M |
| Codec/detokenizer and control heads | up to 55M |
| Total | ~997M |

These numbers merely allocate budget and depend on actual acoustic model designs. A 238M separate GigaAM recognizer does not fit in this hypothetical native audio allocation; it is a reference for the first cascade. Audio codec capacity, multilingual acoustic training set, and text/audio alignment determine feasibility. Under 1B, lower acoustic quality or tool capability is a real risk. Test Russian and English speech (natural, noisy, code-switched), speaker intelligibility, onset latency, interruptions, no tool from partial speech, and speech/text consistency before replacing the cascade.

Do not represent the programmed text MoE surgery as audio-to-audio training. Native audio warrants an explicit dataset, training budget and architecture validation stage; no such paid training was launched for today's task.
