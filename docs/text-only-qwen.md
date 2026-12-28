# Native text-only Qwen3.5 checkpoint

For a voice-first product, the official multimodal checkpoint includes weights that the text path does not need: vision and separately stored MTP. Removing those modules is a real size improvement without inventing untrained pruning of the useful language backbone. A native text-only Qwen3.5 class already exists in supported Transformers.

```bash
python -m overthink.text_export /path/to/official-qwen35 /path/to/new-text-only-directory --revision 2fc06364715b967f1860aea9cf38778875588b17
```

The exporter is deliberately narrow: tied, native, nonquantized Qwen3.5 conditional checkpoints, known serialized tensor families only. It copies language tensors byte-for-byte under the native text-only `model.*` namespace, creates the native text config, retains exact tokenizer assets, refuses pre-existing output or unknown tensor families and never writes the original. It does not convert arbitrary multimodal models. Write+verify in the local trusted directory; no pickled or model-supplied code.

Real pinned 0.8B checkpoint result:
- 488 → 320 serialized tensors.
- 873,438,784 → 752,393,024 serialized parameters; removes 121,045,760 unused vision & MTP parameters for text-only operation.
- All 320 preserved tensor payloads checked against source hashes; tied embedding retained; source checkpoint file SHA-256 unchanged.
- Weight bytes 1,504,827,952, including Safetensors header; elapsed ~23.67 s on the experiment CPU host.
- Text-only checkpoint is independent; no weights uploaded or included in this source repository. Native parity is a separate test; no speech/vision features are inferred.

See [actual export report](../experiments/text_only_export_report.json). The original checkpoint must be retained for multimodal workflows. If native runtime validation verifies identical prefill/cached logits under text prompts, this should be the first voice deployment baseline before any risky FFN pruning.
