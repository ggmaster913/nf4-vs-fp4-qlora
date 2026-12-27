"""Paired NF4/FP4 QLoRA experiment on Pythia-70M and WikiText-2."""

import argparse
import csv
import gc
import hashlib
import json
import math
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import bitsandbytes as bnb
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

MODEL = "EleutherAI/pythia-70m"
MODEL_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
DATASET = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_CONFIG = "wikitext-2-raw-v1"
MIB = 1024**2


@dataclass(frozen=True)
class Config:
    seed: int = 42
    steps: int = 64
    batch_size: int = 2
    sequence_length: int = 96
    validation_blocks: int = 96
    learning_rate: float = 2e-4
    lora_rank: int = 8
    lora_alpha: int = 16


def sample_blocks(tokenizer, split, num_blocks, length, seed):
    filename = hf_hub_download(
        DATASET,
        filename=f"{DATA_CONFIG}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATA_REV,
    )
    lines = pq.read_table(filename, columns=["text"]).column("text").to_pylist()
    stream = tokenizer("\n".join(lines), add_special_tokens=False, verbose=False).input_ids
    total_blocks = len(stream) // length
    if num_blocks > total_blocks:
        raise ValueError(f"{split} has only {total_blocks} complete blocks.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_blocks, generator=generator)[:num_blocks].tolist()
    return torch.tensor([stream[i * length : (i + 1) * length] for i in indices], dtype=torch.long)


def prepare_data(config):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    train = sample_blocks(
        tokenizer, "train", config.steps * config.batch_size,
        config.sequence_length, config.seed,
    )
    validation = sample_blocks(
        tokenizer, "validation", config.validation_blocks, config.sequence_length, 7301,
    )
    return train, validation


def build_model(quant_type, device, config):
    set_seed(config.seed)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, quantization_config=quantization,
        use_safetensors=True, device_map={"": str(device)}, dtype=torch.float32,
        attn_implementation="eager",
    )
    model.config.use_cache = False
    layers = [module for module in model.modules() if isinstance(module, bnb.nn.Linear4bit)]
    if not layers or any(
        layer.weight.quant_state is None
        or layer.weight.quant_state.quant_type != quant_type
        or not layer.weight.quant_state.nested
        or layer.weight.dtype != torch.uint8
        or layer.weight.numel() != (layer.in_features * layer.out_features + 1) // 2
        for layer in layers
    ):
        raise RuntimeError(f"Expected packed {quant_type.upper()} weights with double quantization.")
    packed_bytes = sum(layer.weight.numel() * layer.weight.element_size() for layer in layers)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    adapter = LoraConfig(
        r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.0,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    )
    return get_peft_model(model, adapter), len(layers), packed_bytes


@torch.inference_mode()
def validate(model, blocks, batch_size, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in blocks.split(batch_size):
        batch = batch.to(device)
        count = batch.shape[0] * (batch.shape[1] - 1)
        loss = model(input_ids=batch, labels=batch).loss.item()
        total_loss += loss * count
        total_tokens += count
    return total_loss / total_tokens


def run_trial(quant_type, device, config, train, validation):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        props = torch.cuda.get_device_properties(device)
        gpu_id = hashlib.sha256(str(props.uuid).encode()).hexdigest()
    else:
        torch.set_num_threads(4)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    model, layer_count, packed_bytes = build_model(quant_type, device, config)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError(f"Some parameters were not placed on {device}.")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    adapter_hash = hashlib.sha256()
    for parameter in trainable:
        adapter_hash.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=0.0)
    initial_loss = validate(model, validation, config.batch_size, device)

    model.train()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step, batch in enumerate(train.split(config.batch_size), start=1):
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        optimizer.step()
        if step == 1 or step % 16 == 0 or step == config.steps:
            print(f"{quant_type.upper()} {step:>3}/{config.steps}: loss={loss.item():.4f}", flush=True)

    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_alloc = torch.cuda.max_memory_allocated(device) if cuda else None
    peak_reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    if cuda and not 0 < peak_alloc <= peak_reserved:
        raise RuntimeError("Invalid CUDA memory peaks.")
    final_loss = validate(model, validation, config.batch_size, device)
    if not (math.isfinite(initial_loss) and math.isfinite(final_loss)):
        raise RuntimeError(f"Non-finite validation loss for {quant_type}.")
    return {
        "quant_type": quant_type,
        "initial_validation_loss": initial_loss,
        "validation_loss": final_loss,
        "validation_perplexity": math.exp(final_loss),
        "peak_cuda_allocated_mib": peak_alloc / MIB if cuda else None,
        "peak_cuda_reserved_mib": peak_reserved / MIB if cuda else None,
        "peak_cuda_allocated_bytes": peak_alloc,
        "peak_cuda_reserved_bytes": peak_reserved,
        "gpu_uuid_sha256": gpu_id if cuda else None,
        "initial_adapter_sha256": adapter_hash.hexdigest(),
        "packed_weights_mib": packed_bytes / MIB,
        "quantized_linear_layers": layer_count,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "training_seconds": elapsed,
    }


def run_experiment(output_dir, backend="auto", config=Config(), order=("nf4", "fp4")):
    if min(config.steps, config.batch_size, config.validation_blocks) < 1:
        raise ValueError("Steps, batch size and validation blocks must be positive.")
    if sorted(order) != ["fp4", "nf4"]:
        raise ValueError("Run NF4 and FP4 once each.")
    if backend == "auto":
        backend = "cuda" if torch.cuda.is_available() else "cpu"
    if backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a GPU runtime or explicitly select CPU.")
    device = torch.device("cuda:0" if backend == "cuda" else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    train, validation = prepare_data(config)
    rows = []
    for q in order:
        # A fresh process for each format isolates the CUDA caching allocator.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows.append(pool.submit(run_trial, q, device, config, train, validation).result())
    for key in ("gpu_uuid_sha256", "initial_adapter_sha256", "packed_weights_mib",
                "quantized_linear_layers", "trainable_parameters"):
        if rows[0][key] != rows[1][key]:
            raise RuntimeError(f"Pair mismatch: {key}")
    result = {
        "config": asdict(config),
        "model": {"id": MODEL, "revision": MODEL_REV},
        "dataset": {"id": DATASET, "config": DATA_CONFIG, "revision": DATA_REV},
        "validation_target_tokens": config.validation_blocks * (config.sequence_length - 1),
        "train_sha256": hashlib.sha256(train.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        "environment": {
            "separate_processes": True,
            "backend": device.type,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "cuda_runtime": torch.version.cuda,
            "versions": {
                package: version(package) for package in
                ("torch", "bitsandbytes", "transformers", "peft", "accelerate", "huggingface-hub", "pyarrow")
            },
        },
        "runs": rows,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--validation-blocks", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("run-output"))
    args = parser.parse_args()
    config = Config(seed=args.seed, steps=args.steps, validation_blocks=args.validation_blocks)
    order = ("fp4", "nf4") if args.reverse_order else ("nf4", "fp4")
    result = run_experiment(args.output, args.device, config, order)
    print(json.dumps(result["runs"], indent=2))


if __name__ == "__main__":
    main()
