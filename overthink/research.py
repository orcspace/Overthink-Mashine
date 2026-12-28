"""Read-only curated aggregate benchmark view; never a general report file API."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from dataclasses import dataclass

_REPO=Path(__file__).resolve().parents[1]
_MAX_REPORT_BYTES=8*1024*1024

@dataclass(frozen=True)
class Report:
    id: str
    title: str
    source: str
    status: str
    scope: str
    provenance: str
    limitations: tuple[str,...]
    fields: tuple[tuple[str,str,str],...]
    require_status: tuple[str,str] | None = None

def m(label,path,unit=""):
    return label,path,unit

REPORTS=(
 Report("inspection","Real model inspection","benchmarks/reports/real_inspection_bench.json","measured",
        "Pinned Qwen checkpoint metadata and bounded tensor read on CPU.",
        "Actual local checkpoint; 30 warm samples.",("Not model inference or GPU latency.",),(
        m("Stored parameters","params"),m("Tensors","tensor_count"),
        m("Warm inspection p50","warm_inspect_ms.p50","ms"),m("Warm inspection p95","warm_inspect_ms.p95","ms"),
        m("256-value view p50","bounded_256_tensor_view_ms.p50","ms"),m("256-value view p95","bounded_256_tensor_view_ms.p95","ms"))),
 Report("matrix_sample","Real checkpoint bounded matrix diagnostics","experiments/real_matrix_diagnostics_report.json","measured",
        "Actual API sample of pinned Qwen layer-11 gate matrix.",
        "Deterministic 64×64 BF16 grid; single local CPU API call.",("Spectrum/effective rank is only for sampled matrix; no inference speed or global rank claim.",),(
        m("Sampled values","sample_count"),m("Bytes read","bytes_read","bytes"),m("Full tensor bytes","full_tensor_bytes","bytes"),
        m("Sample effective rank","effective_rank"),m("Nonfinite count","nonfinite_count"),
        m("Single API wall time","api_elapsed_ms","ms"))),
 Report("phaseweave","PhaseWeave 16/8 full-model conversion","experiments/qwen35_phaseweave_real_report.json","measured",
        "Pinned Qwen, native CPU FP32, 22 middle FFNs converted; sampled numerical parity.",
        "Real checkpoint, two diagnostic prompts and cache probes.",("No end-to-end task quality or GPU speed measured.","Reduced group routes not parity-preserving."),(
        m("Full native loaded parameters","baseline.loaded_parameter_count"),
        m("Converted loaded parameters","final_22.loaded_parameter_count"),m("Parity gate","final_22.passed"),
        m("Parity checks","final_22.check_count"),m("Max absolute logit delta","final_22.max_abs"),
        m("Dense p50","baseline.timing.p50_ms","ms"),m("Converted p50","final_22.timing.p50_ms","ms"),
        m("6 active groups parity","experimental_drop_to_6.passed"),m("4 active groups parity","experimental_drop_to_4.passed"))),
 Report("full98_generation","Qwen prompt-only generation baseline (98 cases)","experiments/qwen35_full98_baseline_report.json","measured",
        "Actual native CPU prompt-only generation; synthetic routing fixture.",
        "98/98 synthetic cases; not a blind final holdout.",("No real tools; bounded generation and mixed CPU latency, not voice timing or production accuracy.",),(
        m("Predicted cases","metrics.predicted"),m("Decision accuracy","metrics.decision_accuracy_pct","%"),
        m("Exact action accuracy","metrics.exact_action_accuracy_pct","%"),m("Valid schema","metrics.valid_schema_pct","%"),
        m("Typed argument accuracy","metrics.typed_argument_accuracy_pct","%"),
        m("No-tool false positives","metrics.no_tool_false_positives"),m("No-tool cases","metrics.no_tool_cases"),
        m("CPU generation p50","latency.p50_ms","ms"),m("CPU generation p95","latency.p95_ms","ms"))),
 Report("phaseweave_routing","PhaseWeave routing comparison (18 cases)","experiments/qwen35_phaseweave_routing_report.json","measured",
        "Actual native CPU generation comparison on small synthetic routing subset.",
        "Same 18 selected cases across four variants.",("No real tools; not a blind final holdout. Small subset, CPU generation only.",),tuple(
        field for key,label in (("dense","Dense"),("all8","All eight groups"),("drop6","Six groups"),("drop4","Four groups")) for field in (
            m(label+" exact action","variants."+key+".metrics.exact_action_accuracy_pct","%"),
            m(label+" valid schema","variants."+key+".metrics.valid_schema_pct","%"),
            m(label+" p50","variants."+key+".latency.p50_ms","ms")))),
 Report("api_grouped","Actual grouped FFN export","experiments/qwen35_actual_api_export.json","measured",
        "Actual API checkpoint derivative; original source retained.",
        "Real Qwen, one grouped native FFN.",("Serialized tensor counts are not active inference parameters.",),(
        m("Source parameters","source_parameters"),m("Derivative parameters","derivative_parameters"),
        m("Source tensors","source_tensors"),m("Derivative tensors","derivative_tensors"),m("Source unchanged","source_unchanged"),
        m("Export time","elapsed_seconds","s"))),
 Report("api_grouped_runtime","Grouped export native cache validation","experiments/qwen35_api_export_runtime_validation.json","measured",
        "Real exported Qwen derivative, fixed native CPU logit checks.",
        "Actual API-generated derivative.",("Parity only for sampled input IDs.",),(
        m("Parity gate","passed"),m("Checks","check_count"),m("Max absolute logit delta","max_abs"))),
 Report("api_layer_drop","Actual graph surgery: one decoder layer drop","experiments/real_graph_api_export.json","measured",
        "Real pinned Qwen API layer-drop; exhaustive remapped tensor-byte verification.",
        "Actual safetensors derivative; 24→23 native layer proposal.",("No parity expected after structural edits; runtime validation is separate.",),(
        m("Original layers","source_count"),m("Derivative layers","final_count"),m("Parameters removed","removed_parameters"),
        m("Original parameters","source_parameters"),m("Derivative parameters","derivative_parameters"),
        m("Verified tensor payloads","verified_tensor_count"),m("Exact all remapped bytes","all_remapped_tensor_payloads_exact"),
        m("Source unchanged","source_unchanged"),m("Apply time","apply_seconds","s"))),
 Report("switchback_native","Native C2688 / Switchback","experiments/real_compact_native_report.json","measured",
        "Real pinned Qwen 22 middle FFNs; full and fast CPU diagnostics.",
        "Train-only salience, dev-selected refit; fixed diagnostic prompts.",("Fast branch not parity preserving; no speedup versus original guaranteed.",),(
        m("Dense text parameters","baseline.text_unique"),m("Switchback stored text parameters","switchback.stored_counts.text_unique"),
        m("Fast nominal active text","switchback.nominal_fast_active_text"),m("Full parity","switchback.full_vs_baseline.passed"),
        m("Full max logit delta","switchback.full_vs_baseline.max_abs"),m("Dense p50","baseline.timing.p50_ms","ms"),
        m("Switchback full p50","switchback.interleaved_warm_timing.full.p50_ms","ms"),
        m("Switchback fast p50","switchback.interleaved_warm_timing.fast.p50_ms","ms"),
        m("Compact text parameters","narrow_counts.text_unique"),m("Compact no-refit parity","no_refit.passed"),
        m("Compact dev refit parity","dev_selected_ridge.passed"))),
 Report("quantization_reference","Qwen layer INT8 / INT4 diagnostic","experiments/real_quantization_report.json","measured",
        "Actual captured layer weights, NumPy float32 reconstructed computation.",
        "126 train / 47 heldout activation rows, BF16 source, actual packed reference.",("No native quantized kernel, model quality, GGUF or inference speed claim.",),tuple(
        field for i,title in enumerate(("Full BF16","Full INT8","Full INT4 group32","Full INT4 group64","Compact BF16","Compact INT8","Compact INT4 group32","Compact INT4 group64")) for field in (
            m(title+" representation","variants."+str(i)+".representation_bytes","bytes"),
            m(title+" mean relative FFN residual","variants."+str(i)+".vs_full_bf16_reference.mean","ratio"),
            m(title+" p95 relative FFN residual","variants."+str(i)+".vs_full_bf16_reference.p95","ratio")))),
 Report("reflex6","Frozen Qwen Reflex6","benchmarks/reports/frozen_qwen_reflex.json","measured",
        "Native frozen Qwen prefix classifier, synthetic EN/RU decision fixture, CPU.",
        "Training/development/heldout disjoint; depth selected on dev only.",("Decision-only; no actual action authorization or voice timing.","Small synthetic fixture."),(
        m("Train rows","training_rows"),m("Dev rows","development_rows"),m("Heldout rows","heldout_rows"),
        m("Selected depth","selected_depth_on_dev_only"),m("Decision accuracy","heads.6.heldout.metrics.decision_accuracy_pct","%"),
        m("TOOL precision","heads.6.heldout.metrics.tool_precision_pct","%"),
        m("TOOL recall","heads.6.heldout.metrics.tool_recall_pct","%"),
        m("Non-tool false positives","heads.6.heldout.metrics.non_tool_false_positives"),
        m("Abstention","heads.6.heldout.metrics.abstention_pct","%"),
        m("Depth 6 p50","standalone_latency_probes.6.p50_ms","ms"),m("Depth 6 p95","standalone_latency_probes.6.p95_ms","ms"),
        m("Depth 24 p50","standalone_latency_probes.24.p50_ms","ms"),m("Depth 24 p95","standalone_latency_probes.24.p95_ms","ms"))),
 Report("reflex_joint_native","Frozen Reflex decision, tool name and typed binder","benchmarks/reports/frozen_qwen_reflex_joint.json","measured",
        "Actual frozen native Qwen decision/tool retrieval plus conservative grammar on synthetic cases.",
        "Heldout decision and tool name; grammar proposal is separate.",("No real tool execution or production authorization.",),(
        m("Raw tool name accuracy","selected_tool_retrieval_head.heldout.gold_tool_raw_name_accuracy_pct","%"),
        m("Decision + name exact","selected_tool_retrieval_head.heldout.decision_and_name_exact"),
        m("Decision + name wrong","selected_tool_retrieval_head.heldout.decision_and_name_wrong_proposals"),
        m("Decision + name gold coverage","selected_tool_retrieval_head.heldout.decision_and_name_gold_coverage_pct","%"),
        m("Typed binder exact","selected_tool_retrieval_head.heldout.typed_candidate_binder_exact"),
        m("Typed binder wrong","selected_tool_retrieval_head.heldout.typed_candidate_binder_wrong"),
        m("Typed binder gold coverage","selected_tool_retrieval_head.heldout.typed_candidate_binder_gold_coverage_pct","%"))),
 Report("structural_guard","Dense generation structural guard","benchmarks/reports/dense_full98_structural_guard.json","synthetic",
        "Inert application-side structural gate on dense 98-case predictions.",
        "Post-hoc synthetic fixture diagnostic; policy does not execute tools.",("Remaining candidates are not authorization; semantic errors can survive.",),(
        m("Raw tool proposals","metrics.raw_tool_proposals"),m("Raw wrong proposals","metrics.raw_wrong_proposals"),
        m("Blocked wrong proposals","metrics.blocked_wrong_proposals"),m("Blocked exact proposals","metrics.blocked_exact_proposals"),
        m("Remaining candidates","metrics.remaining_tool_candidates"),m("Remaining exact","metrics.remaining_exact_candidates"),
        m("Remaining wrong","metrics.remaining_wrong_candidates"),m("Remaining non-tool false","metrics.remaining_non_tool_false_candidates"))),
 Report("reflex_v2","Independent Reflex holdout V2","benchmarks/reports/frozen_qwen_reflex_expanded.json","measured",
        "Native frozen Qwen classifier on independently authored synthetic holdout.",
        "108 new synthetic cases (40 gold TOOL, 68 non-TOOL); development-only variant selection chose expanded training.",("Synthetic prompts; no real tool execution. Decision/tool name proposals still contain false positives, typed binder accepted none on the independent holdout.",),(
        m("Independent cases","variants.expanded_new_only.independent_holdout.decision.metrics.cases"),
        m("Independent gold TOOL","variants.expanded_new_only.independent_holdout.tool_retrieval_and_binder.gold_tool_cases"),
        m("Independent non-TOOL","variants.expanded_new_only.independent_holdout.decision.metrics.non_tool_cases"))+tuple(
        field for variant,title in (("small_original_only","Original training"),("expanded_new_only","Expanded training"))
        for field in (m(title+" decision accuracy","variants."+variant+".independent_holdout.decision.metrics.decision_accuracy_pct","%"),
                      m(title+" TOOL precision","variants."+variant+".independent_holdout.decision.metrics.tool_precision_pct","%"),
                      m(title+" TOOL recall","variants."+variant+".independent_holdout.decision.metrics.tool_recall_pct","%"),
                      m(title+" correct TOOL decisions","variants."+variant+".independent_holdout.decision.metrics.correct_tool_decisions"),
                      m(title+" non-tool false positives","variants."+variant+".independent_holdout.decision.metrics.non_tool_false_positives"),
                      m(title+" false positive TOOL rate","variants."+variant+".independent_holdout.decision.metrics.false_positive_tool_pct","%"),
                      m(title+" raw tool name accuracy","variants."+variant+".independent_holdout.tool_retrieval_and_binder.gold_tool_raw_name_accuracy_pct","%"),
                      m(title+" joint decision/name exact","variants."+variant+".independent_holdout.tool_retrieval_and_binder.decision_and_name_exact"),
                      m(title+" joint decision/name wrong","variants."+variant+".independent_holdout.tool_retrieval_and_binder.decision_and_name_wrong_proposals"),
                      m(title+" typed proposals","variants."+variant+".independent_holdout.tool_retrieval_and_binder.typed_candidate_binder_proposals")))),
 Report("typed_binder","Abstaining argument grammar","benchmarks/reports/reflex_argument_binder_heldout.json","synthetic",
        "Four synthetic tool schemas; always-TOOL stress test, no execution.",
        "Frozen finite grammar tested against 98 heldout cases.",("Low coverage; no general semantic or production safety claim.",),(
        m("Heldout cases","metrics.cases"),m("Supported gold cases","metrics.supported_gold_tool_cases"),
        m("Exact proposals","metrics.exact"),m("Wrong proposals","metrics.invalid_or_false_candidates"),
        m("Coverage","metrics.coverage_pct","%"),m("Exact precision","metrics.exact_precision_pct","%"),
        m("Grammar p50","latency_us.p50","µs"),m("Grammar p95","latency_us.p95","µs"))),
 Report("joint_gate","Joint lexical and typed argument proposal","benchmarks/reports/reflex_joint_gate.json","synthetic",
        "Existing dev-calibrated lexical TOOL gate AND one exact typed grammar candidate.",
        "Unchanged heldout fixture; no threshold changes.",("No actual execution; fallback cases remain necessary.",),(
        m("Gold tool cases","variants.dev_calibrated.gold_tool_cases"),m("Exact proposals","variants.dev_calibrated.exact_proposals"),
        m("Wrong proposals","variants.dev_calibrated.wrong_proposals"),m("Fallback","variants.dev_calibrated.fallback_cases"),
        m("Coverage","variants.dev_calibrated.gold_tool_coverage_pct","%"),
        m("Exact precision","variants.dev_calibrated.exact_precision_pct","%"))),
 Report("turn_controller","Voice transactional state controller","experiments/relay_turn_bench_report.json","synthetic",
        "Python state machine overhead, synthetic complete transitions on CPU.",
        "5,000 warmed synthetic turn transitions.",("No actual audio, ASR, LLM, TTS or external action.",),(
        m("Repetitions","repetitions"),m("p50 state overhead","p50","µs"),m("p95 state overhead","p95","µs"))),
 Report("voice_tts_component","Flite TTS component","benchmarks/reports/voice_flite_component.json","measured",
        "Actual offline CPU English whole-waveform synthesis, not streaming.",
        "Flite in-process and FFmpeg subprocess; 30 warm samples.",("No ASR, LLM, actual speaker playback, Russian quality or end-to-end voice latency.",),(
        m("Resident waveform ready p50","resident.summary.whole_waveform_ready_ms.p50","ms"),
        m("Resident waveform ready p95","resident.summary.whole_waveform_ready_ms.p95","ms"),
        m("Subprocess first PCM pipe p50","cold_subprocess.summary.first_pcm_pipe_ms.p50","ms"),
        m("Subprocess first PCM pipe p95","cold_subprocess.summary.first_pcm_pipe_ms.p95","ms"))),
 Report("voice_trace","Voice trace protocol fixture","benchmarks/reports/voice_trace_fixture_report.json","synthetic",
        "Simulated timestamps, no physical microphone or playback.",
        "Deterministic trace replay.",("Numbers demonstrate instrumentation only; do not represent real voice latency.",),(
        m("Synthetic turns","groups.0.turn_count"),m("Synthetic interrupted","groups.0.interrupted"),
        m("Synthetic stale PCM events","groups.0.stale_pcm_events"),
        m("Synthetic speech-end to playback p50","groups.0.metrics.speech_end_to_first_meaningful_playback_ms.p50_ms","ms"))),
 Report("native_int8","Native CPU INT8 FFN","experiments/native_int8_ffn_report.json","measured",
        "Real PyTorch CPU dynamic per-channel INT8 FFN, preserving widths.",
        "Pinned local Qwen, fixed synthetic diagnostic prompts.",("Not GPU or deployable GGUF. Weight representation bytes are not packed-runtime RAM.","Final token numerical diagnostics, not task accuracy. Native dynamic activation INT8 exhibited substantial cache-vs-fresh mismatch on this probe; not equivalent or deployment-ready."),(
        m("Converted projections","surgery.converted_projections"),m("Quantized logical representation","quantized_logical_weight_repr_bytes","bytes"),
        m("Dense prefill p50","baseline.prefill.p50_ms","ms"),m("Dense prefill p95","baseline.prefill.p95_ms","ms"),
        m("INT8 prefill p50","candidate.prefill.p50_ms","ms"),m("INT8 prefill p95","candidate.prefill.p95_ms","ms"),
        m("Dense decode p50","baseline.cached_decode.p50_ms","ms"),m("Dense decode p95","baseline.cached_decode.p95_ms","ms"),
        m("INT8 decode p50","candidate.cached_decode.p50_ms","ms"),m("INT8 decode p95","candidate.cached_decode.p95_ms","ms"),
        m("Top1 agreement","numerical_comparison.top1_agreement","ratio"),m("Mean relative logit L2","numerical_comparison.mean_relative_l2","ratio"),
        m("Dense own cache vs fresh mean relative L2","baseline.cache_vs_fresh.mean_relative_l2","ratio"),
        m("INT8 own cache vs fresh mean relative L2","candidate.cache_vs_fresh.mean_relative_l2","ratio"),
        m("INT8 own cache vs fresh max absolute delta","candidate.cache_vs_fresh.max_max_abs"),
        m("INT8 cache gate passed","cache_consistency_gate.candidate.passed"),
        m("INT8 own cache vs fresh top1 agreement","candidate.cache_vs_fresh.top1_agreement","ratio"),
        m("Dense logical parameter storage","baseline_named_storage.unique_parameter_storage_bytes","bytes"),
        m("INT8 logical parameter representation","logical_candidate_parameter_storage_bytes","bytes"))),
 Report("weight_only_int8","Fixed INT8 reconstructed weight challenger","experiments/native_weight_only_int8_report.json","measured",
        "Same native per-channel qint8 weights reconstructed once into original float32 Qwen linears.",
        "Same EN/RU prompts and fixed continuation as dynamic INT8 diagnostic.",("No packed inference, no speed/RAM gain claimed. Native weights remain float32; isolates weight quantization from activation ranges.",),(
        m("Reconstructed projections","weight_reconstruction.reconstructed_projections"),
        m("Relative weight L2","weight_reconstruction.relative_weight_l2","ratio"),
        m("Top1 agreement vs original","numerical_comparison.top1_agreement","ratio"),
        m("Mean logit relative L2","numerical_comparison.mean_relative_l2","ratio"),
        m("Own cache vs fresh mean relative L2","candidate.cache_vs_fresh.mean_relative_l2","ratio"),
        m("Own cache vs fresh maximum absolute delta","candidate.cache_vs_fresh.max_max_abs"),
        m("Own cache vs fresh top1 agreement","candidate.cache_vs_fresh.top1_agreement","ratio"),
        m("Fixed weight-only cache gate passed","cache_consistency_gate.candidate.passed"),
        m("Native FP32 storage unchanged","native_parameter_storage_unchanged"))),
 Report("native_graph_runtime","Actual layer-drop native runtime validation","experiments/real_graph_api_runtime_report.json","measured",
        "Actual Qwen graph derivative, native CPU prefill/cached vs fresh validation.",
        "Fixed benign synthetic token IDs, candidate-only consistency.",("No parity with original after structural edits; no quality claim.",),(
        m("Native layers","layer_count"),m("Requested dtype verified","requested_dtype_verified"),
        m("Cache checks","check_count"),m("Cache gate","passed"),m("Maximum absolute logit delta","max_abs"))),
 Report("heterogeneous_ffn","Heterogeneous FFN budgets","experiments/real_heterogeneous_ffn_report.json","measured",
        "Real native Qwen width allocation under a matched parameter budget.",
        "Development-only layer-local allocation, heldout diagnostic probes.",("Not end-to-end task quality. Timings can reflect distinct implementations.",),(
        m("Uniform width","uniform_width"),m("Sum allocated width","sum_width"),m("Uniform dev proxy cost","uniform_cost","ratio"),
        m("Heterogeneous dev proxy cost","heterogeneous_cost","ratio"),m("Matched budget","matched_budget_verified"),
        m("Uniform max logit delta","uniform_refit.max_abs"),m("Heterogeneous max logit delta","heterogeneous_refit.max_abs"))),
 Report("sequential_switchback","Sequential Switchback calibration and distillation","experiments/real_sequential_switchback_report.json","measured",
        "Actual local native Qwen Fast adapters with frozen Full route.",
        "Teacher/student calibration and development-selected training.",("Partial reporting possible while running; no unmeasured quality/latency claims.",),(
        m("Teacher-only max logit delta","teacher_only_refit.max_abs"),m("Student-aware max logit delta","student_aware_refit.max_abs"),
        m("Distilled Fast max logit delta","distilled_fast.max_abs"),m("Full parity after training","full_after.passed"),
        m("Frozen Full exact bytes","frozen_full_exact_bytes_match"))),
 Report("text_only_export","Exact text-only checkpoint export","experiments/text_only_export_report.json","measured",
        "Real pinned Qwen checkpoint, exact serialized text tensor mapping.",
        "All 320 retained tensors verified byte-for-byte; native runtime parity separate.",("Vision/MTP intentionally removed; serialized counts not loaded runtime parameters.",),(
        m("Source stored parameters","source_parameters"),m("Text-only stored parameters","text_parameters"),
        m("Removed parameters","removed_parameters"),m("Source tensors","source_tensors"),m("Text-only tensors","text_tensors"),
        m("Verified payloads","verified_payloads"),m("All retained bytes exact","all_kept_payloads_byte_exact"),
        m("Source unchanged","source_unchanged"),m("Export time","elapsed_seconds","s"))),
 Report("text_only_tokenizer","Standalone text-only tokenizer parity","experiments/text_only_tokenizer_parity_report.json","measured",
        "Actual local tokenizer comparison across two synthetic bilingual fixtures.",
        "Exact raw and single-user chat-template token IDs; no model loaded.",("Selected fixtures only; tokenizer class differs, generic standalone regex warning observed; not universal compatibility.",),(
        m("Original fixture cases","fixtures.0.cases"),m("Raw ID exact","fixtures.0.raw_id_matches"),
        m("Template ID exact","fixtures.0.template_id_matches"),m("Independent fixture cases","fixtures.1.cases"),
        m("Independent raw ID exact","fixtures.1.raw_id_matches"),m("Independent template ID exact","fixtures.1.template_id_matches"))),
 Report("text_only_runtime","Native standalone text-only parity","experiments/native_text_only_parity_report.json","measured",
        "Original conditional vs actual text-only native Qwen CausalLM, CPU FP32.",
        "Two fixed EN/RU prompts plus cached decode; sequential full model loading.",("Numerical probe only; not full generation quality or multimodal compatibility.",),(
        m("Source loaded parameters","source.loaded_unique_parameters"),m("Text-only loaded parameters","text_only.loaded_unique_parameters"),
        m("Loaded parameter delta","loaded_parameter_delta"),m("Text-only vision parameters","text_only.vision_parameters"),
        m("Source tied embeddings","source.tied_embeddings"),m("Text-only tied embeddings","text_only.tied_embeddings"),
        m("Tokenizer same IDs","identical_tokenizer_ids"),m("Comparison passes","comparison.passed"),
        m("Numerical checks","comparison.check_count"),m("Max absolute logit delta","comparison.max_abs"))),
 Report("schema_v3","Blind V3 inert typed proposal gate","benchmarks/reports/schema_gate_blind_v3.json","synthetic",
        "Nine-tool schema grammar on a new synthetic blind fixture.",
        "120 cases, 72 gold TOOL / 48 non-TOOL; frozen rules before evaluation.",("Not action authorization or production safety. Low coverage and an incorrect proposal; zero observed non-tool false proposals is not a zero-risk guarantee.",),(
        m("Cases","metrics.cases"),m("Gold TOOL cases","metrics.gold_tool_cases"),m("Non-TOOL cases","metrics.non_tool_cases"),
        m("Proposals","metrics.proposals"),m("Exact proposals","metrics.exact_proposals"),m("Wrong proposals","metrics.wrong_proposals"),
        m("Fallback","metrics.fallback_cases"),m("Exact precision","metrics.exact_precision.pct","%"),
        m("Exact gold coverage","metrics.exact_gold_coverage.pct","%"),
        m("Non-tool false proposal rate","metrics.non_tool_false_proposal_rate.pct","%"),
        m("Non-tool false proposal upper Wilson95","metrics.non_tool_false_proposal_rate.wilson95_pct.1","%"))),
 Report("paired_reflex","Paired dense vs Reflex decision analysis","benchmarks/reports/paired_reflex_analysis.json","synthetic",
        "Descriptive pairwise metrics on identical synthetic bilingual fixture.",
        "Same 98 examples, original baseline vs frozen decision head.",("Reflex only predicts intent; dense generation includes arguments; no comparable action accuracy or production inference.",),(
        m("Decision cases","all_cases.decision_accuracy.baseline.total"),
        m("Dense decision correct","all_cases.decision_accuracy.baseline.count"),
        m("Reflex decision correct","all_cases.decision_accuracy.reflex.count"),
        m("Dense decision accuracy","all_cases.decision_accuracy.baseline.rate_pct","%"),
        m("Reflex decision accuracy","all_cases.decision_accuracy.reflex.rate_pct","%"),
        m("Reflex-only correct","all_cases.decision_accuracy.reflex_only_correct"),
        m("Dense-only correct","all_cases.decision_accuracy.baseline_only_correct"),
        m("Non-tool cases","all_cases.avoid_false_tool_proposal.baseline.total"),
        m("Dense avoided false TOOL count","all_cases.avoid_false_tool_proposal.baseline.count"),
        m("Reflex avoided false TOOL count","all_cases.avoid_false_tool_proposal.reflex.count"),
        m("Dense avoids false TOOL proposals","all_cases.avoid_false_tool_proposal.baseline.rate_pct","%"),
        m("Reflex avoids false TOOL proposals","all_cases.avoid_false_tool_proposal.reflex.rate_pct","%"),
        m("Dense tool recall","all_cases.tool_decision_recall.baseline.rate_pct","%"),
        m("Reflex tool recall","all_cases.tool_decision_recall.reflex.rate_pct","%"))),
 Report("whisper_tiny","Whisper tiny bilingual ASR component","benchmarks/reports/voice_whisper_tiny.json","measured",
        "Actual CPU CTranslate2 INT8 ASR on six documented public clips.",
        "Three unique clips per language; known-language and automatic-language diagnostics.",("Very small sample; complete clips, no live streaming/microphone, endpointing, LLM or TTS. WER is diagnostic, repeated timing not additional quality examples.",),(
        m("Approximate ASR parameters","model_parameters_approximate"),
        m("CPU model load","model_load_ms","ms"),m("Worker peak RSS","worker_peak_rss_bytes","bytes"),
        m("English unique clips","known_language.summary.en.quality_unique_clips"),m("Russian unique clips","known_language.summary.ru.quality_unique_clips"),
        m("English known-language WER","known_language.summary.en.micro_wer","ratio"),
        m("Russian known-language WER","known_language.summary.ru.micro_wer","ratio"),
        m("English known-language first segment p50","known_language.summary.en.first_segment_ms.p50","ms"),
        m("Russian known-language first segment p50","known_language.summary.ru.first_segment_ms.p50","ms"),
        m("English automatic total p50","automatic_language.summary.en.component_total_ms.p50","ms"),
        m("Russian automatic total p50","automatic_language.summary.ru.component_total_ms.p50","ms"))),
 Report("piper_budget","Piper bilingual voice weight budget","benchmarks/reports/voice_piper_budget.json","measured",
        "Actual ONNX artifact inventory for two distinct language voices.",
        "Pinned model artifacts; serialized tensor elements and downloaded payload bytes.",("Storage/parameter inventory only, not runtime latency, voice quality, or licensing authorization.",),(
        m("Both serialized tensor elements","both_serialized_tensor_elements"),m("Downloaded bytes","downloaded_bytes","bytes"))),
 Report("research_audit","Research provenance audit","benchmarks/reports/research_provenance_audit.json","measured",
        "Independent aggregate report cross-checks.",
        "Recorded validation checks; only counts displayed.",("Report consistency audit, not model quality.",),(
        m("Passed checks","passed"),m("Failed checks","failed"))),
 Report("output_adapter_blind48","Frozen output adapter independent blind48","experiments/qwen35_output_adapter_sft_report.json","measured",
        "Actual native Qwen frozen backbone with a trained rank-64 output residual adapter, evaluated on independent synthetic fixture.",
        "116 training and 36 dev cases; checkpoint/gate frozen before blind48. Full-mode gate=0 is recommended default.",("Not backbone/expert training. Adapter lowered false TOOL proposals but typed argument accuracy fell; no production tool or quality authorization.",),(
        m("Train cases","train_count"),m("Dev cases","dev_count"),m("Blind cases","independent_blind48.total"),
        m("Trainable parameters","training.candidate_trainable_parameters"),m("Training steps","training.steps_completed"),
        m("Frozen backbone unchanged","training.frozen_backbone_parameter_versions_unchanged"),m("Base gradient count","training.base_gradient_count"),
        m("Gate-zero sampled parity","general_conversation_retention.full_mode_gate_zero_exact_logits.passed"),
        m("Dense exact action","independent_blind48.dense.metrics.exact_action_accuracy_pct","%"),
        m("Adapter exact action","independent_blind48.adapter.metrics.exact_action_accuracy_pct","%"),
        m("Non-tool cases","independent_blind48.dense.metrics.no_tool_cases"),
        m("Dense non-tool false proposals","independent_blind48.dense.metrics.no_tool_false_positives"),
        m("Adapter non-tool false proposals","independent_blind48.adapter.metrics.no_tool_false_positives"),
        m("Dense typed argument accuracy","independent_blind48.dense.metrics.typed_argument_accuracy_pct","%"),
        m("Adapter typed argument accuracy","independent_blind48.adapter.metrics.typed_argument_accuracy_pct","%"),
        m("Blind complete","independent_blind48.complete"))),
 Report("adapter_provenance","Output adapter provenance audit","benchmarks/reports/output_adapter_provenance_audit.json","measured",
        "Independent read-only recomputation on saved synthetic prediction and digest artifacts.",
        "Audit validates frozen checkpoint provenance and exact metric recomputation.",("Not new inference or model quality evidence.",),(
        m("Checks passed","passed"),m("Total checks","total"),m("All checks pass","all_pass"))),
 Report("whole_stack_ledger","Whole-stack serialized element ledger","benchmarks/reports/whole_stack_parameter_ledger.json","synthetic",
        "Analytic budget using actual artifact inventories; C3072 text core is hypothetical.",
        "Counts weights, constants and buffers conservatively, plus explicit 2M reserve.",("Not memory, inference speed, or all-components-integrated proof. Hypothetical C3072 is not quality validated.",),(
        m("ASR serialized elements","components.ASR_serialized_elements"),
        m("VAD serialized elements","components.VAD_serialized_elements"),
        m("Both TTS serialized elements","components.two_TTS_serialized_elements"),
        m("Other-component reserve","components.extra_head_and_other_model_reserve"),
        m("Qwen3.5 full text total with reserve","variants.qwen35_full_text.total_with_reserve"),
        m("Qwen3.5 full text headroom","variants.qwen35_full_text.headroom_with_reserve"),
        m("Hypothetical C3072 total with reserve","variants.qwen35_C3072.total_with_reserve"),
        m("Hypothetical C3072 headroom","variants.qwen35_C3072.headroom_with_reserve"),
        m("Qwen3 dedup total with reserve","variants.qwen3_tied_dedup.total_with_reserve"),
        m("Qwen3 dedup headroom","variants.qwen3_tied_dedup.headroom_with_reserve"))),
 Report("whisper_matched_commands","Whisper Tiny matched clean/noise command diagnostics","benchmarks/reports/voice_whisper_synthetic_commands.json","measured",
        "Actual offline ASR on synthetic bilingual TTS commands; these are lexical checks, not intent.",
        "Same four matched commands per language for clean vs 10 dB white noise.",("Tiny matched subset; synthetic voices, no streaming live microphone or execution. Word/critical lexical accuracy is not action correctness.",),tuple(
        field for condition,condition_label in (("clean","Matched clean"),("white_noise_10db","Matched 10dB noise"))
        for lang,lang_label in (("en","English"),("ru","Russian")) for field in (
            m(condition_label+" "+lang_label+" cases","matched_clean_noise_summary."+condition+"."+lang+".text.cases"),
            m(condition_label+" "+lang_label+" WER","matched_clean_noise_summary."+condition+"."+lang+".text.micro_wer","ratio"),
            m(condition_label+" "+lang_label+" critical groups","matched_clean_noise_summary."+condition+"."+lang+".text.critical_group_accuracy","ratio"),
            m(condition_label+" "+lang_label+" all critical cases","matched_clean_noise_summary."+condition+"."+lang+".text.all_critical_cases_correct"),
            m(condition_label+" "+lang_label+" component p50","matched_clean_noise_summary."+condition+"."+lang+".component_ms.p50","ms")))),
 Report("piper_component","Piper resident bilingual TTS component","benchmarks/reports/voice_piper_component.json","measured",
        "Actual resident CPU whole-sentence synthesis, two voices.",
        "RU and EN, warm 30 samples per voice.",("Whole-sentence PCM readiness, not native streaming, actual playback or end-to-end voice latency.",),(
        m("Russian PCM p50","voices.0.summary.first_complete_sentence_pcm_ms.p50","ms"),
        m("Russian PCM p95","voices.0.summary.first_complete_sentence_pcm_ms.p95","ms"),
        m("English PCM p50","voices.1.summary.first_complete_sentence_pcm_ms.p50","ms"),
        m("English PCM p95","voices.1.summary.first_complete_sentence_pcm_ms.p95","ms"))),
 Report("graph_before_dtype_fix","Graph runtime before dtype fix","experiments/real_graph_api_runtime_before_dtype_fix.json","measured",
        "Preserved actual full 23-layer graph validation before dtype correction.",
        "Requested FP32 runtime failed numerical cache/fresh gate due to constructor dtype handling.",("Historical failed result; corrected graph requires separate real validation.",),(
        m("Layers","layer_count"),m("Checks","check_count"),m("Cache gate","passed"),m("Maximum absolute logit delta","max_abs"))),
 Report("analytic_cache_crossover","Analytic dense vs hybrid cache crossover","experiments/hybrid_vs_dense_memory_budget.json","synthetic",
        "Raw BF16 text weights and assumed native cache payload arithmetic, not measured GPU memory.",
        "Actual deduplicated text parameter counts; one/two independent cache scenarios.",("No activations, allocator, logits, kernels, audio or latency. Crossover depends on state dtype/cache policy.",),(
        m("Hybrid text raw weight bytes","hybrid_raw_weight_bytes","bytes"),
        m("Dense text raw weight bytes","dense_raw_weight_bytes","bytes"),
        m("Hybrid fixed cache state","hybrid_fixed_state_bytes","bytes"),
        m("Hybrid growing KV per token","hybrid_kv_bytes_per_token","bytes"),
        m("Dense growing KV per token","dense_kv_bytes_per_token","bytes"),
        m("Dense/hybrid KV growth ratio","dense_to_hybrid_kv_growth_ratio","ratio"),
        m("First context length hybrid smaller, single cache","first_context_length_hybrid_raw_total_smaller.1","tokens"),
        m("First context length hybrid smaller, two caches","first_context_length_hybrid_raw_total_smaller.2","tokens"))),
 Report("qwen3_dedup_export","Qwen3 tied-alias exact serialization export","experiments/qwen3_tied_alias_export_report.json","measured",
        "Actual local Qwen3 checkpoint dedup of byte-identical redundant lm_head storage.",
        "All 310 retained tensors and selected metadata byte verified; native validation separate.",("This is only removal of identical alias serialization, not model compression or generation quality.",),(
        m("Source stored elements","source_stored_elements"),m("Removed redundant elements","removed_elements"),
        m("Derivative stored elements","derivative_stored_elements"),m("Removed bytes","removed_bytes","bytes"),
        m("Retained tensors verified exact","retained_tensors_verified_byte_exact"),m("Source unchanged","source_unchanged"))),
 Report("qwen3_dedup_runtime","Qwen3 standalone deduplicated native runtime","experiments/qwen3_small_native_report.json","measured",
        "Actual original and deduplicated native CPU loader, alias tie verified.",
        "Two fresh text prompts and one cached decode each.",("Native parity only, no generation quality claim; separate quality report.",),(
        m("Original loaded parameters","original_native_loaded.loaded_unique_parameters"),
        m("Original output embedding same storage","original_native_loaded.embedding_output_same_storage"),
        m("Dedup loaded parameters","native_dedup_validation.loaded_unique_parameters"),
        m("Dedup output embedding same storage","native_dedup_validation.embedding_output_same_storage"),
        m("Dedup parity checks","native_dedup_validation.prefill_and_cached_decode_parity.check_count"),
        m("Dedup parity passed","native_dedup_validation.prefill_and_cached_decode_parity.passed"),
        m("Dedup parity max absolute delta","native_dedup_validation.prefill_and_cached_decode_parity.max_abs"),
        m("Actual cache growth per token","native_cache_inventory.actual_payload_byte_growth","bytes"),
        m("Cache payload formula matched","native_cache_inventory.formula_growth_match"))),
 Report("qwen3_matched_quality","Qwen3 dedup synthetic routing comparison","experiments/qwen3_small_native_report.json","measured",
        "Actual CPU prompt-only greedy generation, matched synthetic 18-case subset.",
        "Validated standalone dedup model, same selected case text as Qwen3.5 baseline; each own tokenizer/chat template.",("Small non-blind subset; no actual tool execution. CPU latency mixed run, not target device.",),(
        m("Fixture cases","results.matched18.metrics.cases"),m("Predicted cases","results.matched18.metrics.predicted"),
        m("Decision accuracy","results.matched18.metrics.decision_accuracy_pct","%"),
        m("Exact action","results.matched18.metrics.exact_action_accuracy_pct","%"),
        m("Valid schema","results.matched18.metrics.valid_schema_pct","%"),
        m("Typed argument accuracy","results.matched18.metrics.typed_argument_accuracy_pct","%"),
        m("No-tool false proposals","results.matched18.metrics.no_tool_false_positives"),
        m("No-tool cases","results.matched18.metrics.no_tool_cases"),
        m("CPU generation p50","results.matched18.latency.p50_ms","ms"),
        m("CPU generation p95","results.matched18.latency.p95_ms","ms"))),
 Report("qwen3_full98_quality","Qwen3 dedup full98 synthetic routing","experiments/qwen3_small_native_report.json","measured",
        "Actual CPU standalone Qwen3 greedy generation on the entire 98-case fixture.",
        "Validated native dedup; 98/98 cases, 36 gold TOOL and 62 non-TOOL; model-specific chat template.",("No real actions; not a blind final holdout. Shorter generated outputs (median 7 tokens) confound wall-clock comparison against larger model; no equal-output throughput claim.",),(
        m("Fixture cases","results.full98.metrics.cases"),m("Predicted cases","results.full98.metrics.predicted"),
        m("Gold TOOL cases","results.full98.metrics.expected_tools"),m("Non-TOOL cases","results.full98.metrics.no_tool_cases"),
        m("Exact actions","results.full98.per_case.@true_count:exact"),
        m("Exact action accuracy","results.full98.metrics.exact_action_accuracy_pct","%"),
        m("Decision accuracy","results.full98.metrics.decision_accuracy_pct","%"),
        m("Valid schemas","results.full98.per_case.@true_count:schema_valid"),
        m("Valid schema rate","results.full98.metrics.valid_schema_pct","%"),
        m("Correct tool names","results.full98.per_case.@true_count:tool_name_correct"),
        m("Tool name accuracy","results.full98.metrics.tool_name_accuracy_pct","%"),
        m("Correct typed arguments","results.full98.per_case.@true_count:args_correct"),
        m("Typed argument accuracy","results.full98.metrics.typed_argument_accuracy_pct","%"),
        m("Non-tool false proposals","results.full98.metrics.no_tool_false_positives"),
        m("Non-tool false proposal rate","results.full98.metrics.no_tool_false_positive_pct","%"),
        m("CPU generation p50","results.full98.latency.p50_ms","ms"),m("CPU generation p95","results.full98.latency.p95_ms","ms"),
        m("Output tokens p50","results.full98.token_stats.output_tokens.p50","tokens"))),
 Report("gigaam_component","GigaAM-v4 native offline and streaming ASR","benchmarks/reports/voice_gigaam_component.json","measured",
        "Actual pinned native CPU offline/streaming recognizer on six public clips when measurement available.",
        "160ms packets with 160/640ms model future context; prerecorded replay.",("Small read-speech sample; no command authority, live device microphone, VAD, TTS or target-device claim. Report may be partial until complete.",),(
        m("Loaded unique parameters","loaded_model_unique_parameters"),m("Loaded buffer elements","loaded_model_buffer_elements"),
        m("Load time","model_load_ms","ms"),m("Language conditioning available","language_conditioning_available"),
        m("Worker peak RSS","worker_peak_rss_bytes","bytes"),
        m("Offline English raw WER","offline_summary.en.raw.micro_wer","ratio"),
        m("Offline Russian raw WER","offline_summary.ru.raw.micro_wer","ratio"),
        m("Offline English compute p50","offline_summary.en.asr_complete_ms.p50","ms"),
        m("Offline Russian compute p50","offline_summary.ru.asr_complete_ms.p50","ms"))+tuple(
        field for context in ("160","640") for lang,label in (("en","English"),("ru","Russian")) for field in (
            m(context+"ms "+label+" raw WER","streaming."+context+".summary."+lang+".raw.micro_wer","ratio"),
            m(context+"ms "+label+" first partial wall p50","streaming."+context+".summary."+lang+".first_raw_partial_wall_ms.p50","ms"),
            m(context+"ms "+label+" final after audio p50","streaming."+context+".summary."+lang+".final_after_audio_end_ms.p50","ms"),
            m(context+"ms "+label+" compute RTF p50","streaming."+context+".summary."+lang+".compute_rtf.p50","ratio")))),
 Report("gigaam_matched_commands","GigaAM-v4 matched clean/noise synthetic commands","benchmarks/reports/voice_gigaam_component.json","measured",
        "Actual local recognizer on same synthetic TTS command corpus when measurement available.",
        "Matched clean/noise subset by language and raw recognition head.",("Lexical critical groups, not actionable intent. No real speech capture or tool execution.",),tuple(
        field for condition,label in (("clean","Matched clean"),("white_noise_10db","Matched 10dB noise"))
        for lang,language in (("en","English"),("ru","Russian")) for field in (
            m(label+" "+language+" cases","synthetic_commands.matched_clean_noise_summary."+condition+"."+lang+".raw.cases"),
            m(label+" "+language+" WER","synthetic_commands.matched_clean_noise_summary."+condition+"."+lang+".raw.micro_wer","ratio"),
            m(label+" "+language+" critical groups","synthetic_commands.matched_clean_noise_summary."+condition+"."+lang+".raw.critical_group_accuracy","ratio"),
            m(label+" "+language+" all critical cases","synthetic_commands.matched_clean_noise_summary."+condition+"."+lang+".raw.all_critical_cases_correct")))),
 Report("learned_slot_v5","Learned slot proposal challenger blind V5","benchmarks/reports/learned_slot_blind_v5.json","synthetic",
        "Learned sparse intent/scope/name classifiers plus constrained BIO span decoding and typed normalization.",
        "748 train and 264 dev rows; one-shot independent blind72, frozen dev calibration. Different fixture from V2/V3.",("No actual tools/authority. Sign/polarity and scope mistakes remain; valid typed arguments can still be wrong. Latency classifier-only, not ASR or model inference.",),(
        m("Train rows","training_rows"),m("Dev rows","dev_rows"),m("Blind cases","blind.metrics.cases"),
        m("Gold TOOL cases","blind.metrics.gold_tool"),m("Non-tool cases","blind.metrics.non_tool"),
        m("Raw proposals","blind.metrics.raw_proposals"),m("Raw exact","blind.metrics.raw_exact"),m("Raw wrong","blind.metrics.raw_wrong"),
        m("Accepted proposals","blind.metrics.accepted_proposals"),m("Exact proposals","blind.metrics.exact_proposals"),
        m("Wrong proposals","blind.metrics.wrong_proposals"),m("Fallback","blind.metrics.fallback"),
        m("Exact precision","blind.metrics.exact_precision_pct","%"),
        m("Exact precision Wilson95 low","blind.metrics.exact_precision_interval.wilson95_pct.0","%"),
        m("Exact precision Wilson95 high","blind.metrics.exact_precision_interval.wilson95_pct.1","%"),
        m("Exact gold coverage","blind.metrics.exact_gold_coverage_pct","%"),
        m("Non-tool false proposals","blind.metrics.non_tool_false_proposals"),
        m("Gold-name oracle exact arguments","blind_gold_name_slot_diagnostic.all_arguments_exact"),
        m("Gold-name oracle cases","blind_gold_name_slot_diagnostic.gold_tool_cases"),
        m("Classifier p50","blind.latency_ms.p50","ms"),m("Classifier p95","blind.latency_ms.p95","ms"))),
 Report("learned_slot_audit","Learned slot V5 provenance audit","benchmarks/reports/learned_slot_blind_v5_audit.json","measured",
        "Independent arithmetic/hash recomputation on stored frozen results.",
        "Post-freeze audit only; no model refit, inference or tuning.",("Verification of reported arithmetic/provenance, not production quality.",),(
        m("Checks passed","passed"),m("Checks failed","failed"))),
 Report("native_q8_load","Native packed CPU Q8_0 deployment","experiments/native_q8_deployment_report.json","measured",
        "Actual local llama.cpp CPU packed Q8_0 conversion of exact text-only source, native load and two candidate-own cache probes.",
        "Pinned official source files unchanged; verified local CPU binary, no GPU offload.",("Quantized derivative is not bit-identical to float source. Two benign cache/fresh probes do not establish generation quality or target GPU speed.",),(
        m("GGUF file bytes","conversion.output_bytes","bytes"),m("Source files verified","conversion.source_files_verified"),
        m("Source unchanged","conversion.source_unchanged"),m("Conversion elapsed","conversion.elapsed_seconds","s"),
        m("Loaded elements","native_load.model_parameters"),m("Native cache gate","cache.passed"),
        m("English cache max absolute delta","cache.checks.0.max_abs"),m("Russian cache max absolute delta","cache.checks.1.max_abs"),
        m("Mapped CPU model buffer","native_load.cpu_mapped_model_buffer_mib","MiB"),
        m("CPU compute buffer","native_load.cpu_compute_buffer_mib","MiB"))),
 Report("native_q8_matched18","Native packed Q8 matched18 routing","experiments/native_q8_deployment_report.json","measured",
        "Actual CPU llama.cpp packed Q8_0 prompt-only generation on matched synthetic 18-case subset.",
        "Same prompt semantics and tokenizer IDs verified; fixed bounded greedy decode.",("Small matched subset, no real tool execution. Native prefill/decode timings are CPU-only; unlike output lengths and runtime paths limit comparisons.",),(
        m("Cases","matched18.cases"),m("Tokenizer exact matches","matched18.tokenizer_matches"),
        m("Gold TOOL cases","matched18.candidate.expected_tools"),m("Non-tool cases","matched18.candidate.no_tool_cases"),
        m("Dense exact action","matched18.baseline_dense.exact_action_accuracy_pct","%"),
        m("Q8 exact action","matched18.candidate.exact_action_accuracy_pct","%"),
        m("Q8 valid schema","matched18.candidate.valid_schema_pct","%"),
        m("Q8 typed argument accuracy","matched18.candidate.typed_argument_accuracy_pct","%"),
        m("Dense non-tool false proposals","matched18.baseline_dense.no_tool_false_positives"),
        m("Q8 non-tool false proposals","matched18.candidate.no_tool_false_positives"),
        m("Native prefill p50","matched18.prefill_p50_ms","ms"),m("Native greedy decode p50","matched18.greedy_decode_p50_ms","ms"),
        m("Input tokens p50","matched18.token_stats.input_tokens.p50","tokens"),
        m("Output tokens p50","matched18.token_stats.output_tokens.p50","tokens"),
        m("Max new tokens","matched18.max_new_tokens","tokens"),m("CPU threads","matched18.threads"))),
 Report("native_q8_full98","Native packed Q8 full98 synthetic routing","experiments/native_q8_deployment_report.json","measured",
        "Actual CPU llama.cpp packed Q8_0 prompt-only greedy generation on entire synthetic 98-case fixture.",
        "Completed full98 only, same prompt/tokenizer agreement, reused matched observations explicitly counted.",("Not blind production quality; no actual tool execution. Bounded greedy generation and CPU-only timing; token lengths/output quality confound wall-clock comparisons.",),(
        m("Fixture cases","full98.cases"),m("Generated cases","full98.generated"),m("Tokenizer matches","full98.tokenizer_matches"),
        m("Reused matched observations","full98.reused_count"),m("Parse failures","full98.parse_failures"),
        m("Gold TOOL cases","full98.candidate.expected_tools"),m("Non-tool cases","full98.candidate.no_tool_cases"),
        m("Dense exact action","full98.baseline_dense.exact_action_accuracy_pct","%"),
        m("Q8 exact action","full98.candidate.exact_action_accuracy_pct","%"),
        m("Q8 decision accuracy","full98.candidate.decision_accuracy_pct","%"),
        m("Q8 valid schema","full98.candidate.valid_schema_pct","%"),
        m("Q8 tool name accuracy","full98.candidate.tool_name_accuracy_pct","%"),
        m("Q8 typed argument accuracy","full98.candidate.typed_argument_accuracy_pct","%"),
        m("Dense non-tool false proposals","full98.baseline_dense.no_tool_false_positives"),
        m("Q8 non-tool false proposals","full98.candidate.no_tool_false_positives"),
        m("Native prefill p50","full98.prefill_p50_ms","ms"),m("Native greedy decode p50","full98.greedy_decode_p50_ms","ms"),
        m("Input tokens p50","full98.token_stats.input_tokens.p50","tokens"),
        m("Output tokens p50","full98.token_stats.output_tokens.p50","tokens"),
        m("Max new tokens","full98.max_new_tokens","tokens"),m("CPU threads","full98.threads")),
        require_status=("full98.status","complete")),
 Report("native_q8_throughput","Native packed Q8 CPU throughput components","experiments/native_q8_deployment_report.json","measured",
        "Actual llama-bench synthetic fixed-length prefill and generation components on CPU.",
        "Pinned local native runtime; completed bench status only.",("Component throughput on synthetic fixed lengths, not real task quality, GPU speed or voice latency.",),(
        m("CPU threads","throughput.threads"),m("Repetitions","throughput.repetitions"),
        m("Test 1 prompt tokens","throughput.tests.0.n_prompt"),m("Test 1 generation tokens","throughput.tests.0.n_gen"),
        m("Test 1 p50 throughput","throughput.tests.0.p50_tps","tokens/s"),
        m("Test 2 prompt tokens","throughput.tests.1.n_prompt"),m("Test 2 generation tokens","throughput.tests.1.n_gen"),
        m("Test 2 p50 throughput","throughput.tests.1.p50_tps","tokens/s")),
        require_status=("throughput.status","measured")),
 Report("c3072_sensitivity","Native C3072 sensitivity allocation challenge","experiments/real_sensitivity_C3072_report.json","measured",
        "Actual Qwen3.5 CPU matched-width allocation: 22 middle FFNs × five candidate widths, train-only salience and separate allocation-dev KL, followed by heldout reference NLL and exploratory matched18.",
        "110 restored single-layer candidates; both variants use exact equal nominal active text budget. Dense matched18 baseline 4/18 exact, from separate PhaseWeave routing card.",("Additive/joint development KL improved under heterogeneous allocation, but heldout reference NLL worsened; both C3072 candidates weak on matched18 and rejected as quality winners. Packed-vs-physical consistency only verifies implementation, not equivalence to Full. No GPU, voice or deployment quality claim.",),(
        m("Single-layer candidates restored","candidate_sensitivity.@restored_count"),
        m("All candidates final restoration gate","all_candidates_restored_original.passed"),
        m("Min candidate width","width_choices.0"),m("Max candidate width","width_choices.4"),
        m("Uniform width","uniform_width"),m("Matched total width budget","sum_width_target"),
        m("Uniform nominal active text","uniform_C3072.nominal_active_text"),
        m("Heterogeneous nominal active text","heterogeneous_C3072.nominal_active_text"),
        m("Uniform additive dev KL","uniform_additive_dev_kl"),m("Heterogeneous additive dev KL","heterogeneous_additive_dev_kl"),
        m("Uniform joint allocation-dev KL","uniform_C3072.joint_allocation_dev_kl.mean_kl"),
        m("Heterogeneous joint allocation-dev KL","heterogeneous_C3072.joint_allocation_dev_kl.mean_kl"),
        m("Heldout reference examples","general_holdout_examples"),
        m("Full heldout reference NLL","baseline.general_reference.reference_completion_nll"),
        m("Uniform heldout reference NLL","uniform_C3072.general_reference.reference_completion_nll"),
        m("Heterogeneous heldout reference NLL","heterogeneous_C3072.general_reference.reference_completion_nll"),
        m("Matched routing cases","uniform_C3072.matched_tool_subset.metrics.cases"),
        m("Matched non-tool cases","uniform_C3072.matched_tool_subset.metrics.no_tool_cases"),
        m("Uniform exact actions","uniform_C3072.matched_tool_subset.outputs.@true_count:exact"),
        m("Heterogeneous exact actions","heterogeneous_C3072.matched_tool_subset.outputs.@true_count:exact"),
        m("Uniform valid schema rate","uniform_C3072.matched_tool_subset.metrics.valid_schema_pct","%"),
        m("Heterogeneous valid schema rate","heterogeneous_C3072.matched_tool_subset.metrics.valid_schema_pct","%"),
        m("Uniform non-tool false proposals","uniform_C3072.matched_tool_subset.metrics.no_tool_false_positives"),
        m("Heterogeneous non-tool false proposals","heterogeneous_C3072.matched_tool_subset.metrics.no_tool_false_positives"),
        m("Heterogeneous physical text parameters","heterogeneous_C3072.physical_counts.text_unique"),
        m("Physical count verified","heterogeneous_C3072.physical_count_verified"),
        m("Packed vs physical gate","heterogeneous_C3072.packed_vs_physical.passed"),
        m("Packed vs physical max absolute delta","heterogeneous_C3072.packed_vs_physical.max_abs"))),
 Report("target_voice","Target-device end-to-end voice","docs/FINAL_ARCHITECTURE_RU.md","target_unmeasured",
        "RTX 3070 / Apple Silicon end-to-end microphone-to-meaningful-audio.",
        "Target only; no measured hardware benchmark yet.",("No results; requires microphone, ASR, model, TTS and playback on target hardware.",),()),
)

def _fixed_report_bytes(path):
    # Filename is code-owned, never user input. Reject symlinks in all path
    # components and resolve within repo, preventing accidental external reads.
    p=_REPO
    for part in Path(path).parts:
        if part in ("..",".") or not part:raise ValueError("Invalid report declaration")
        p=p/part
        if p.is_symlink():raise ValueError("Report symlink rejected")
    if not p.is_file() or _REPO not in p.resolve().parents:
        raise ValueError("Report unavailable")
    if p.stat().st_size>_MAX_REPORT_BYTES:raise ValueError("Report exceeds size limit")
    with p.open("rb") as f: raw=f.read(_MAX_REPORT_BYTES+1)
    if len(raw)>_MAX_REPORT_BYTES:raise ValueError("Report exceeds size limit")
    return raw

def _metric(data,path):
    obj=data
    for part in path.split("."):
        if isinstance(obj,dict) and part=="@restored_count":
            if not all(isinstance(layer,dict) and all(isinstance(row,dict) for row in layer.values()) for layer in obj.values()):
                raise ValueError("Invalid restored count declaration")
            obj=sum(row.get("original_ffn_bytes_restored") is True and row.get("restored_control_logits_exact") is True
                    for layer in obj.values() for row in layer.values())
        elif isinstance(obj,dict):obj=obj[part]
        elif isinstance(obj,list) and part.isdecimal():obj=obj[int(part)]
        elif isinstance(obj,list) and part.startswith("@true_count:"):
            # Explicit code-owned aggregate over a named boolean field. Raw
            # rows/predictions never leave the endpoint; only the count does.
            key=part.split(":",1)[1]
            if key not in {"exact","schema_valid","tool_name_correct","args_correct"} or not all(isinstance(r,dict) for r in obj):
                raise ValueError("Invalid count declaration")
            obj=sum(r.get(key) is True for r in obj)
        else:raise ValueError("Invalid metric declaration")
    # Only bounded numbers/bool/null; do not forward any raw source strings,
    # paths, arbitrary prompt text, predictions, IDs or nested objects.
    if obj is None or type(obj) is bool:return obj
    if type(obj) is int and abs(obj)<2**63:return obj
    if type(obj) is float and math.isfinite(obj):return obj
    raise ValueError("Non-scalar report value")

def list_research():
    reports=[]
    for report in REPORTS:
        item={"id":report.id,"title":report.title,"source":report.source,"status":report.status,
              "scope":report.scope,"provenance":report.provenance,"limitations":list(report.limitations),"sha256":None,"metrics":[]}
        if report.status!="target_unmeasured":
            try:
                raw=_fixed_report_bytes(report.source)
                obj=json.loads(raw)
                if report.require_status:
                    path,expected=report.require_status
                    actual=obj
                    for key in path.split("."):
                        if not isinstance(actual,dict) or key not in actual:
                            raise ValueError("Report completion status missing")
                        actual=actual[key]
                    if actual!=expected:
                        raise ValueError("Report not completed")
                item["sha256"]=hashlib.sha256(raw).hexdigest()
                for label,path,unit in report.fields:
                    try:
                        value=_metric(obj,path)
                    except (KeyError,IndexError,TypeError,ValueError):
                        continue  # incomplete report: never invent missing values
                    metric={"label":label,"value":value}
                    if unit:metric["unit"]=unit
                    item["metrics"].append(metric)
                if not item["metrics"]:raise ValueError("No approved metrics")
            except (OSError,ValueError,TypeError):
                item["status"]="target_unmeasured"
                item["sha256"]=None
                item["metrics"]=[]
                item["limitations"].append("Aggregate report not available; no measurement displayed.")
        reports.append(item)
    return {"reports":reports}
