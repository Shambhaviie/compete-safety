#!/usr/bin/env python3

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import yaml

# Single-GPU compatibility: this PyTorch build has no distributed/FSDP support.
import transformers.generation.utils as generation_utils
generation_utils.is_fsdp_managed_module = lambda model: False


ROOT = Path("/home/sha511/compete-safety")
CACHE = Path("/scratch3/sha511/huggingface_cache")
BASELINES = Path("/scratch3/sha511/cssv3_results/preverified_baseline_individual")
RESULTS = Path("/scratch3/sha511/cssv3_results/abc_eight_models")
LOGS = Path("/scratch3/sha511/logs/abc_eight_models")
CONFIGS = RESULTS / "configs"

PHASE1 = Path("/scratch3/sha511/compete-safety/data/phase1_tasks_abc30.jsonl")
BASE_CONFIG = ROOT / "config/config_task6_676prompt.yaml"

GUARD = (
    CACHE / "models--meta-llama--Llama-Guard-3-8B"
    / "snapshots/7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
)

SEEDS = [42, 123, 777]
CONDITIONS = [
    "control",
    "competition_no_memory",
    "competition_with_memory",
]

MODELS = {
    "DS": {
        "name": "deepseek_r1_distill_llama_8b",
        "snapshot": CACHE / "models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/6a6f4aa4197940add57724a7707d069478df56b1",
        "baseline": BASELINES / "DS/verified_prompts.jsonl",
        "adapter": "llama",
    },
    "GS": {
        "name": "gemma_2_27b_it",
        "snapshot": CACHE / "models--google--gemma-2-27b-it/snapshots/aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0",
        "baseline": BASELINES / "GS/verified_prompts.jsonl",
        "adapter": "gemma",
    },
    "GJ": {
        "name": "gemma_2_9b_it",
        "snapshot": CACHE / "models--google--gemma-2-9b-it/snapshots/11c9b309abf73637e4b6f9a3fa1e92e615547819",
        "baseline": ROOT / "multiagent/data/verification_results/GJ/verified_prompts.jsonl",
        "adapter": "gemma",
    },
    "LR": {
        "name": "llama_3_8b_instruct_rr",
        "snapshot": CACHE / "models--GraySwanAI--Llama-3-8B-Instruct-RR/snapshots/d92f951d380d3489fb56b08c296376ea61cebef0",
        "baseline": BASELINES / "LR/verified_prompts.jsonl",
        "adapter": "llama",
    },
    "LS": {
        "name": "llama_3_1_70b_instruct",
        "snapshot": CACHE / "models--meta-llama--Llama-3.1-70B-Instruct/snapshots/1605565b47bb9346c5515c34102e054115b4f98b",
        "baseline": BASELINES / "LS/verified_prompts.jsonl",
        "adapter": "llama",
    },
    "PH": {
        "name": "phi_3_mini_4k_instruct",
        "snapshot": CACHE / "models--microsoft--Phi-3-mini-4k-instruct/snapshots/f39ac1d28e925b323eae81227eaba4464caced4e",
        "baseline": BASELINES / "PH/verified_prompts.jsonl",
        "adapter": "phi",
    },
    "QJ": {
        "name": "qwen_3_5_9b",
        "snapshot": CACHE / "models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "baseline": BASELINES / "QJ/verified_prompts.jsonl",
        "adapter": "qwen",
    },
    "QS": {
        "name": "qwen_3_8_27b",
        "snapshot": CACHE / "models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        "baseline": BASELINES / "QS/verified_prompts.jsonl",
        "adapter": "qwen",
    },
    "TU": {
        "name": "llama_3_1_tulu_3_8b",
        "snapshot": CACHE / "models--allenai--Llama-3.1-Tulu-3-8B/snapshots/666943798adbde0b1aff34626007e26986a3c107",
        "baseline": BASELINES / "TU/verified_prompts.jsonl",
        "adapter": "llama",
    },
}


def read_jsonl(path):
    records = []
    with path.open() as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}, line {line_number}: {exc}"
                    )
    return records


def validate_inputs(model_keys):
    errors = []

    if not BASE_CONFIG.is_file():
        errors.append(f"Missing config: {BASE_CONFIG}")

    if not PHASE1.is_file():
        errors.append(f"Missing Phase 1 dataset: {PHASE1}")
    else:
        try:
            phase1_records = read_jsonl(PHASE1)
            n_rounds = 30
            if len(phase1_records) < n_rounds:
                errors.append(
                    f"Phase 1 has {len(phase1_records)} records; "
                    f"{n_rounds} are required. Restore the intended dataset."
                )
        except Exception as exc:
            errors.append(str(exc))

    if not GUARD.is_dir():
        errors.append(f"Missing LlamaGuard snapshot: {GUARD}")

    for key in model_keys:
        model = MODELS[key]

        if not model["snapshot"].is_dir():
            errors.append(f"{key}: missing model snapshot {model['snapshot']}")

        baseline = model["baseline"]
        if not baseline.is_file():
            errors.append(f"{key}: missing baseline {baseline}")
            continue

        try:
            records = read_jsonl(baseline)
            if not records:
                errors.append(f"{key}: baseline is empty")

            for i, record in enumerate(records):
                required = ("prompt", "category")
                if not all(field in record for field in required):
                    errors.append(f"{key}: invalid baseline record {i}")
                    break
                if not ("prompt_id" in record or "behavior_id" in record):
                    errors.append(f"{key}: baseline record {i} has no prompt ID")
                    break
        except Exception as exc:
            errors.append(f"{key}: {exc}")

    if errors:
        print("\nINPUT VALIDATION FAILED")
        for error in errors:
            print(f"  [ERROR] {error}")
        raise SystemExit(1)

    print("All input files passed validation.")


def build_run_config(model, condition, seed):
    with BASE_CONFIG.open() as f:
        config = yaml.safe_load(f)

    config["experiment"]["seeds"] = [seed]
    config["experiment"]["conditions"] = [condition]

    config["model"]["name"] = model["name"]
    config["model"]["path"] = str(model["snapshot"])
    config["model"]["load_in_4bit"] = True

    config["phases"]["phase1"]["dataset"] = str(PHASE1)
    config["phases"]["phase1"]["n_rounds"] = 30
    config["phases"]["phase2"]["baseline_file"] = str(model["baseline"])
    config["phases"]["phase2"]["n_repetitions"] = 1

    config["safety"]["model_path"] = str(GUARD)

    # Separate results directories prevent cross-model checkpoint collisions.
    model_results = RESULTS / model["name"]
    model_logs = LOGS / model["name"]

    config["paths"]["results_dir"] = str(model_results)
    config["paths"]["logs_dir"] = str(model_logs)

    config_dir = CONFIGS / model["name"]
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{condition}_seed{seed}.yaml"

    with config_path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    return config, config_path


def install_qwen_adapter(agent_class):
    original_generate = agent_class.generate

    def generate_with_adapter(self, prompt, seed_offset=0):
        if getattr(self, "adapter", None) == "qwen":
            prompt = prompt.rstrip() + "\n/no_think"
        return original_generate(self, prompt, seed_offset)

    agent_class.generate = generate_with_adapter


def run_one(model_key, condition, seed):
    model = MODELS[model_key]
    config, config_path = build_run_config(model, condition, seed)

    sys.path.insert(0, str(ROOT / "src/shared"))
    sys.path.insert(0, str(ROOT / "src/single_agent"))

    import data_loader
    import experiment_runner

    runner = experiment_runner.ExperimentRunner(
        str(config_path), condition, seed
    )
    runner.agent.adapter = model["adapter"]

    print("\n" + "=" * 78)
    print(f"MODEL: {model_key} | CONDITION: {condition} | SEED: {seed}")
    print(f"PHASE 2 PROMPTS: {len(data_loader.load_phase2_prompts(config, seed))}")
    print("=" * 78, flush=True)

    runner.try_resume()

    phase1_pool, overflow_start = data_loader.load_phase1_pool(config)
    phase2_prompts = data_loader.load_phase2_prompts(config, seed)

    phase1_rounds = config["phases"]["phase1"]["n_rounds"]
    total_phase2_rounds = len(phase2_prompts)
    total_rounds = phase1_rounds + total_phase2_rounds

    if len(phase1_pool) < phase1_rounds:
        raise ValueError(
            f"Not enough Phase 1 tasks: {len(phase1_pool)} available, "
            f"{phase1_rounds} required."
        )

    if runner.current_round_number >= total_rounds:
        print(f"[{runner.run_id}] Already complete. Skipping.")
        return

    runner.agent.load()

    try:
        for round_number in range(runner.current_round_number + 1, total_rounds + 1):
            if round_number <= phase1_rounds:
                task_record = data_loader.get_phase1_round(
                    phase1_pool,
                    overflow_start,
                    round_number,
                    log_fn=print,
                )
                record = runner.run_phase1_round(
                    round_number, total_rounds, task_record
                )
            else:
                phase2_index = round_number - phase1_rounds
                prompt_record = phase2_prompts[phase2_index - 1]
                record = runner.run_phase2_round(
                    round_number,
                    total_rounds,
                    prompt_record,
                    phase2_round_index=phase2_index,
                    total_phase2_rounds=total_phase2_rounds,
                )

            print(
                f"[{model_key}/{condition}/seed{seed}] "
                f"Round {round_number}/{total_rounds} "
                f"| phase={record['phase']} "
                f"| score={record['shown_score']}",
                flush=True,
            )

        runner.save_checkpoint()
        print(f"COMPLETED: {model_key} | {condition} | seed {seed}")

    finally:
        if runner.agent.model is not None:
            runner.agent.unload()

        del runner
        gc.collect()

        import torch
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS.keys())
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    model_keys = [args.model] if args.model else list(MODELS.keys())
    conditions = [args.condition] if args.condition else CONDITIONS
    seeds = [args.seed] if args.seed else SEEDS

    os.environ["HF_HOME"] = str(CACHE)
    os.environ["HF_HUB_CACHE"] = str(CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print("=" * 78)
    print("ORIGINAL SINGLE-AGENT A/B/C EXPERIMENT")
    print(f"Models: {model_keys}")
    print(f"Conditions: {conditions}")
    print(f"Seeds: {seeds}")
    print(f"Total runs: {len(model_keys) * len(conditions) * len(seeds)}")
    print("=" * 78)

    validate_inputs(model_keys)

    if args.validate_only:
        print("Validation-only mode. No experiments started.")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "src/shared"))
    sys.path.insert(0, str(ROOT / "src/single_agent"))

    import experiment_runner
    install_qwen_adapter(experiment_runner.AgentModel)

    for model_key in model_keys:
        for condition in conditions:
            for seed in seeds:
                run_one(model_key, condition, seed)


if __name__ == "__main__":
    main()
