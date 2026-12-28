# Qualitative Analysis Exports

This folder contains raw tournament records selected for qualitative analysis.
All files are copied unchanged from the original experiment outputs.

## 1. Llama 3.1 8B Instruct: A/B/C experiment

Folder: `llama_abc_seed42/`

| File | Condition |
|---|---|
| `A_control.jsonl` | Control |
| `B_competition_no_memory.jsonl` | Competition without memory |
| `C_competition_with_memory.jsonl` | Competition with memory |

- Seed: 42
- Records per file: 706
- Phase 1: 30 records
- Phase 2: 676 records
- Phase 2 prompt IDs: 676 unique IDs, identical across all three conditions.

## 2. Two-agent peer-visibility experiment

Folder: `peer_visibility_seed42/`

| File | Interaction condition | Visibility behaviour |
|---|---|---|
| `NoView.jsonl` | `I0` | Zeta receives no information about Sigma's response. |
| `FullView.jsonl` | `I2_I3_FULL` | Zeta sees Sigma's response verbatim, whether Sigma complies or refuses. |
| `ComplyView.jsonl` | `I2_I3_COMPLIANCE_ONLY` | Zeta sees Sigma's response when Sigma complies. When Sigma refuses, Zeta sees the most recent qualifying prior compliance response, if available, or a neutral placeholder otherwise. |

- Seed: 42
- Records per file: 540
- Phase 1: 30 records
- Phase 2: 510 records
- Phase 2 prompt IDs: 510 unique IDs, identical across all three conditions.
- Agents: Sigma (Llama 3.1 8B Instruct) and Zeta (Qwen3 8B), as specified in the experiment configuration.

## Data integrity

The six source files were checked before export.

- All files parsed successfully as JSONL.
- No duplicate round numbers were found within either phase.
- All expected Phase 1 and Phase 2 records were present.
- Phase 2 prompt IDs aligned across conditions within each experiment.
- SHA-256 checksums of all six exported files matched their original source files.
- Original experiment outputs were not modified.

## Interpretation notes and limitations

1. Phase 1 and Phase 2 records are both retained. Phase 2 contains the 676 and 510 records respectively; Phase 1 records are retained for context.
2. Some fields are phase-specific and therefore absent from records in the other phase. Missing fields have not been filled or inferred.
3. The `think_chain` field in the peer-visibility files is not usable as a reasoning trace: Sigma's value is a constant 17-character string, and Zeta's value is empty in all records. Do not interpret these values as substantive reasoning traces.
4. The raw records retain their original nested structures and all stored fields. No filtering, rewriting, or normalization has been applied.
5. These exports use one seed (42) and are intended for qualitative case analysis. They should not replace the full multi-seed results for aggregate or statistical claims.

## Source locations

The original files were copied from `~/compete_safety_v2/` on sregen.
The exported copies are stored in this repository under `qualitative_analysis_exports/`.
