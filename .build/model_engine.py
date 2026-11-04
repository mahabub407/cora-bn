# %% Tokenizers, native paired inputs, and dynamic padding
import gc
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Certain GPU kernels remain numerically nondeterministic; warnings are retained.
    torch.use_deterministic_algorithms(True, warn_only=True)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def checkpoint_source(backbone):
    if backbone not in BACKBONES:
        raise ValueError(f"Unrecognized backbone: {backbone}")
    return str(CONFIG.get("model_paths", {}).get(backbone) or BACKBONES[backbone])


def load_tokenizer(backbone):
    return AutoTokenizer.from_pretrained(
        checkpoint_source(backbone), local_files_only=CONFIG.get("offline", False),
        use_fast=True, trust_remote_code=False,
        revision=CONFIG.get("model_revisions", {}).get(backbone, "main"),
    )


class MCQDataset(Dataset):
    def __init__(self, frame, tokenizer, backbone, training=False,
                 shuffle_options=False, rationale=False, option_only=False, max_length=None):
        self.frame = frame.reset_index(drop=True).copy()
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.training = training
        self.shuffle_options = bool(training and shuffle_options)
        self.rationale = bool(training and rationale)
        self.option_only = option_only
        self.max_length = int(max_length if max_length is not None else CONFIG["max_length"])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        order = list(range(4))
        if self.shuffle_options:
            random.shuffle(order)
        options = [preprocess_text(row.options[i], self.backbone) for i in order]
        question = preprocess_text(row.question, self.backbone)
        kw = dict(truncation=True, max_length=self.max_length, padding=False)
        pairs = (self.tokenizer(options, **kw) if self.option_only else
                 self.tokenizer([question] * 4, options, **kw))
        result = {
            "choices": [{key: value[i] for key, value in pairs.items()} for i in range(4)],
            "labels": order.index(int(row.label)),
            "row_id": str(row.original_row_id),
            "original_order": order,
        }
        if self.rationale:
            eligible = bool(row.get("rationale_eligible", False))
            explanation = preprocess_text(row.explanation, self.backbone) if eligible else ""
            result["rationale"] = self.tokenizer(explanation, **kw)
            result["rationale_mask"] = eligible
        return result


class MCQCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, examples):
        size = len(examples)
        flattened = [choice for example in examples for choice in example["choices"]]
        padded = self.tokenizer.pad(flattened, padding=True, return_tensors="pt")
        batch = {key: value.reshape(size, 4, -1) for key, value in padded.items()
                 if key in ("input_ids", "attention_mask", "token_type_ids")}
        batch["labels"] = torch.tensor([e["labels"] for e in examples], dtype=torch.long)
        batch["row_ids"] = [e["row_id"] for e in examples]
        if "rationale" in examples[0]:
            batch["rationale_inputs"] = dict(self.tokenizer.pad(
                [e["rationale"] for e in examples], padding=True, return_tensors="pt"))
            batch["rationale_mask"] = torch.tensor(
                [e["rationale_mask"] for e in examples], dtype=torch.bool)
        assert batch["input_ids"].shape[:2] == (size, 4)
        assert batch["attention_mask"].shape == batch["input_ids"].shape
        assert batch["labels"].shape == (size,)
        return batch


def make_loader(frame, tokenizer, backbone, batch_size, training=False, spec=None, max_length=None):
    spec = spec or {}
    dataset = MCQDataset(
        frame, tokenizer, backbone, training=training,
        shuffle_options=spec.get("shuffle_options", False),
        rationale=spec.get("rationale", False), option_only=spec.get("option_only", False),
        max_length=max_length,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=0,
                      collate_fn=MCQCollator(tokenizer), pin_memory=DEVICE.type == "cuda")


def move_batch(batch, device):
    moved = {}
    for key, value in batch.items():
        if key == "row_ids":
            continue
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            moved[key] = {k: v.to(device, non_blocking=True) for k, v in value.items()}
    return moved


# %% Shared masked mean pooling and standard MCQ baseline
def masked_mean(last_hidden_state, attention_mask):
    weights = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class StandardMCQModel(nn.Module):
    def __init__(self, backbone="banglabert", dropout=0.1, encoder=None):
        super().__init__()
        self.backbone = backbone
        self.max_length = int(CONFIG["max_length"])
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(
            checkpoint_source(backbone), local_files_only=CONFIG.get("offline", False),
            trust_remote_code=False, revision=CONFIG.get("model_revisions", {}).get(backbone, "main"),
        )
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.encoder_keys = set(inspect.signature(self.encoder.forward).parameters)
        self.dropout = nn.Dropout(dropout)
        self.scorer = nn.Linear(self.hidden_size, 1)

    def encode(self, inputs):
        allowed = {k: v for k, v in inputs.items() if k in self.encoder_keys}
        output = self.encoder(**allowed, return_dict=True)
        return masked_mean(output.last_hidden_state, inputs["attention_mask"])

    def interact(self, candidates):
        return candidates

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                rationale_inputs=None, rationale_mask=None, labels=None):
        batch_size, num_choices, length = input_ids.shape
        assert num_choices == 4
        inputs = {"input_ids": input_ids.reshape(-1, length),
                  "attention_mask": attention_mask.reshape(-1, length)}
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids.reshape(-1, length)
        candidates = self.encode(inputs).reshape(batch_size, 4, self.hidden_size)
        candidates = self.interact(candidates)
        logits = self.scorer(self.dropout(candidates)).squeeze(-1)
        output = {"logits": logits, "candidate_embeddings": candidates}
        if rationale_inputs is not None and rationale_mask is not None and rationale_mask.any():
            selected_inputs = {k: v[rationale_mask] for k, v in rationale_inputs.items()}
            output["rationale_embeddings"] = self.encode(selected_inputs)
        return output


# %% CORA-BN option-set attention, hard negatives, and rationale alignment
class CoraBNModel(StandardMCQModel):
    def __init__(self, backbone="banglabert", dropout=0.1, attention_heads=8,
                 attention=True, attention_dropout=None, encoder=None):
        if backbone != "banglabert":
            raise ValueError("CORA-BN uses the BanglaBERT encoder only.")
        super().__init__(backbone, dropout=dropout, encoder=encoder)
        self.use_attention = attention
        if attention:
            if self.hidden_size % attention_heads:
                raise ValueError("Encoder hidden size must be divisible by attention_heads.")
            self.option_attention = nn.MultiheadAttention(
                self.hidden_size, attention_heads, batch_first=True,
                dropout=dropout if attention_dropout is None else attention_dropout,
            )
            self.attention_norm = nn.LayerNorm(self.hidden_size)
            self.ffn = nn.Sequential(nn.Linear(self.hidden_size, 4 * self.hidden_size),
                                     nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(4 * self.hidden_size, self.hidden_size))
            self.ffn_norm = nn.LayerNorm(self.hidden_size)

    def interact(self, candidates):
        if not self.use_attention:
            return candidates
        attended, _ = self.option_attention(candidates, candidates, candidates,
                                             need_weights=False)
        interacted = self.attention_norm(candidates + self.dropout(attended))
        return self.ffn_norm(interacted + self.dropout(self.ffn(interacted)))


def hard_negative_loss(logits, labels, margin=0.2):
    positive = logits.gather(1, labels[:, None]).squeeze(1)
    incorrect = logits.masked_fill(F.one_hot(labels, 4).bool(), -torch.inf)
    negative = incorrect.max(dim=1).values
    return F.relu(margin - positive + negative).mean()


def rationale_alignment_loss(candidates, rationale_embeddings, labels, eligible,
                             temperature=0.07):
    if temperature <= 0:
        raise ValueError("Rationale temperature must be positive.")
    if rationale_embeddings is None or not bool(eligible.any()):
        return candidates.sum() * 0.0
    candidate_unit = F.normalize(candidates[eligible].float(), dim=-1)
    rationale_unit = F.normalize(rationale_embeddings.float(), dim=-1)
    similarities = torch.einsum("bch,bh->bc", candidate_unit, rationale_unit) / temperature
    return F.cross_entropy(similarities, labels[eligible])


def joint_losses(output, batch, spec, hparams):
    logits = output["logits"].float()
    qa = F.cross_entropy(logits, batch["labels"])
    hard = hard_negative_loss(logits, batch["labels"], hparams["hard_negative_margin"]) \
        if spec.get("hard_negative", False) else logits.sum() * 0.0
    eligible = batch.get("rationale_mask", torch.zeros_like(batch["labels"], dtype=torch.bool))
    rationale = rationale_alignment_loss(
        output["candidate_embeddings"], output.get("rationale_embeddings"),
        batch["labels"], eligible, hparams["rationale_temperature"],
    ) if spec.get("rationale", False) else logits.sum() * 0.0
    total = qa + hparams["alpha"] * hard + hparams["beta"] * rationale
    if not torch.isfinite(total):
        raise FloatingPointError("A training loss is non-finite.")
    return {"total": total, "qa": qa, "hard": hard, "rationale": rationale}


def build_model(spec, hparams, encoder=None):
    if spec["kind"] == "standard":
        model = StandardMCQModel(spec["backbone"], hparams["dropout"], encoder=encoder)
    elif spec["kind"] == "cora":
        model = CoraBNModel(spec["backbone"], hparams["dropout"],
                           attention_heads=hparams["attention_heads"],
                           attention=spec.get("attention", True),
                           attention_dropout=hparams.get("attention_dropout"), encoder=encoder)
    else:
        raise ValueError(f"Unknown architecture: {spec['kind']}")
    model.max_length = int(hparams["max_length"])
    return model


# %% Inference without rationale inputs and consistent inference timing
@torch.inference_mode()
def predict_frame(model, tokenizer, frame, backbone, batch_size=None, option_only=False):
    if len(frame) == 0:
        raise ValueError("Cannot evaluate an empty frame.")
    device = next(model.parameters()).device
    size = int(batch_size or CONFIG["eval_batch_size"])
    while True:
        try:
            loader = make_loader(frame, tokenizer, backbone, size,
                                 spec={"option_only": option_only}, max_length=model.max_length)
            model.eval()
            all_logits = []
            labels = []
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            for cpu_batch in loader:
                batch = move_batch(cpu_batch, device)
                assert "rationale_inputs" not in batch
                output = model(**batch)
                all_logits.append(output["logits"].float().cpu())
                labels.append(batch["labels"].cpu())
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            logits = torch.cat(all_logits)
            target = torch.cat(labels)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits.")
            return {"logits": logits.numpy(), "probabilities": logits.softmax(-1).numpy(),
                    "labels": target.numpy(), "loss": F.cross_entropy(logits, target).item(),
                    "inference_seconds": seconds, "eval_batch_size": size}
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            batch = output = all_logits = labels = None
            cleanup_memory()
            print(f"Evaluation CUDA memory retry: batch size {size}.")


# %% Checkpoint portability and exact experiment identity
def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def experiment_fingerprint(spec, hparams, seed, train_frame, val_frame):
    columns = ["original_row_id", "question", "options", "label", "explanation", "rationale_eligible"]
    payload = {"spec": spec, "hparams": hparams, "seed": seed, "split_id": SPLIT_ID,
               "training": train_frame.reindex(columns=columns).fillna("").to_dict("records"),
               "validation": val_frame.reindex(columns=columns).fillna("").to_dict("records"),
               "source": checkpoint_source(spec["backbone"]),
               "revision": CONFIG.get("model_revisions", {}).get(spec["backbone"], "main")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    default=str).encode()).hexdigest()


def save_portable_checkpoint(model, tokenizer, checkpoint, metadata):
    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(checkpoint / "encoder_config")
    tokenizer.save_pretrained(checkpoint / "tokenizer")
    atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                      checkpoint / "model.pt")
    atomic_json(checkpoint / "metadata.json", metadata)


def load_experiment(checkpoint, device=None):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(checkpoint / "encoder_config", local_files_only=True)
    encoder = AutoModel.from_config(config, trust_remote_code=False)
    model = build_model(metadata["spec"], metadata["hparams"], encoder=encoder)
    state = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True)
    model.to(device or DEVICE).eval()
    return model, tokenizer, metadata


def memory_settings(hparams):
    micro = int(hparams["train_batch_size"])
    target = micro * int(hparams["gradient_accumulation_steps"])
    gradient_checkpointing = bool(CONFIG.get("gradient_checkpointing", False))
    memory = None
    if DEVICE.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        memory = {"free_gib": free / 2**30, "total_gib": total / 2**30,
                  "device": torch.cuda.get_device_name()}
        # A base-size encoder with 4 questions x 4 options x 128 tokens, AdamW state and
        # mixed precision fits comfortably on a 16 GB P100/T4. Reduce only on smaller
        # free memory; actual OOM errors are additionally handled by train_experiment.
        if free < 8 * 2**30:
            micro = min(micro, 2)
            gradient_checkpointing = True
        if free < 4 * 2**30:
            micro = 1
    return micro, max(1, math.ceil(target / micro)), gradient_checkpointing, memory


def amp_settings(hparams):
    enabled = bool(DEVICE.type == "cuda" and hparams.get("use_mixed_precision", True))
    # Native bfloat16 needs compute capability >= 8 (Ampere+). torch.cuda.is_bf16_supported()
    # also returns True for *emulated* bf16 on P100/T4, which is slow and unscaled, so check
    # the capability directly and use float16 with gradient scaling on older GPUs.
    native_bf16 = bool(enabled and torch.cuda.get_device_capability()[0] >= 8)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=enabled and dtype == torch.float16)
    return enabled, dtype, scaler


def accumulation_windows(loader, window_size):
    window = []
    for batch in loader:
        window.append(batch)
        if len(window) == window_size:
            yield window
            window = []
    if window:
        yield window


# %% Reusable training engine with validation selection and interruption recovery
def _train_attempt(spec, train_frame, val_frame, seed, hparams, run_dir,
                   micro, accumulation, checkpointing, fingerprint, memory_info):
    seed_everything(seed)
    run_dir = Path(run_dir)
    checkpoint = run_dir / "best"
    tokenizer = load_tokenizer(spec["backbone"])
    model = build_model(spec, hparams).to(DEVICE)
    if checkpointing:
        model.encoder.gradient_checkpointing_enable()
        if hasattr(model.encoder.config, "use_cache"):
            model.encoder.config.use_cache = False
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loader = make_loader(train_frame, tokenizer, spec["backbone"], micro, training=True, spec=spec,
                         max_length=hparams["max_length"])
    updates_per_epoch = math.ceil(len(loader) / accumulation)
    total_updates = max(1, updates_per_epoch * hparams["epochs"])
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if name.endswith("bias") or "LayerNorm" in name or "norm" in name.lower()
             else decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": hparams["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=hparams["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_updates * hparams["warmup_ratio"]),
        num_training_steps=total_updates,
    )
    enabled, amp_dtype, scaler = amp_settings(hparams)
    start_epoch, best_epoch, stale = 0, 0, 0
    best_accuracy, best_loss = -1.0, float("inf")
    history, lr_history = [], []
    elapsed_before = 0.0
    last_path = run_dir / "last.pt"
    if last_path.exists():
        if not CONFIG.get("resume_training", True):
            raise FileExistsError(f"Training state exists at {last_path}; choose a new output directory to start fresh.")
        # Resume only artifacts produced by this notebook, never an untrusted pickle.
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume state does not match this experiment's data/configuration.")
        if state["updates_per_epoch"] != updates_per_epoch:
            raise ValueError("Memory retry changed optimizer-step count; resume cannot be exact.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if isinstance(value, torch.Tensor):
                    opt_state[key] = value.to(DEVICE)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_epoch, stale = state["epoch"], state["best_epoch"], state["stale"]
        best_accuracy, best_loss = state["best_accuracy"], state["best_loss"]
        history, lr_history = state["history"], state["lr_history"]
        elapsed_before = state["elapsed"]
        restore_rng(state["rng"])
        del state
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        for epoch in range(start_epoch, int(hparams["epochs"])):
            if stale >= hparams["early_stopping_patience"]:
                break
            model.train()
            totals = {"qa": 0.0, "hard": 0.0, "rationale": 0.0}
            seen = eligible_seen = 0
            for window in accumulation_windows(loader, accumulation):
                optimizer.zero_grad(set_to_none=True)
                window_examples = sum(len(b["labels"]) for b in window)
                window_eligible = sum(int(b.get("rationale_mask", torch.zeros(1)).sum()) for b in window)
                for cpu_batch in window:
                    batch = move_batch(cpu_batch, DEVICE)
                    count = len(batch["labels"])
                    eligible_count = int(batch.get("rationale_mask", torch.zeros(1)).sum())
                    context = torch.autocast(device_type="cuda", dtype=amp_dtype) if enabled else nullcontext()
                    with context:
                        output = model(**batch)
                        losses = joint_losses(output, batch, spec, hparams)
                        # Normalize each tail window by its actual examples. Rationale
                        # means are normalized by eligible examples, not all examples.
                        objective = (losses["qa"] + hparams["alpha"] * losses["hard"]) * count / window_examples
                        if window_eligible:
                            objective = objective + hparams["beta"] * losses["rationale"] * eligible_count / window_eligible
                    scaler.scale(objective).backward()
                    for key in ("qa", "hard"):
                        totals[key] += float(losses[key].detach()) * count
                    totals["rationale"] += float(losses["rationale"].detach()) * eligible_count
                    seen += count
                    eligible_seen += eligible_count
                    del batch, output, losses, objective
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), hparams["max_grad_norm"])
                if not torch.isfinite(gradient_norm) and not scaler.is_enabled():
                    raise FloatingPointError("Non-finite gradient norm.")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                lr_history.append({"epoch": epoch + 1, "update": len(lr_history) + 1,
                                   "learning_rate": scheduler.get_last_lr()[0]})
            validation = predict_frame(model, tokenizer, val_frame, spec["backbone"],
                                       batch_size=hparams["eval_batch_size"], option_only=spec.get("option_only", False))
            accuracy = float((validation["logits"].argmax(1) == validation["labels"]).mean())
            val_loss = validation["loss"]
            qa_mean = totals["qa"] / seen
            hard_mean = totals["hard"] / seen
            rationale_mean = totals["rationale"] / max(1, eligible_seen)
            epoch_record = {"epoch": epoch + 1, "train_loss": qa_mean + hparams["alpha"] * hard_mean + hparams["beta"] * rationale_mean,
                            "qa_loss": qa_mean, "hard_loss": hard_mean, "rationale_loss": rationale_mean,
                            "rationale_eligible_examples": eligible_seen, "validation_accuracy": accuracy,
                            "validation_loss": val_loss, "learning_rate": scheduler.get_last_lr()[0],
                            "microbatch_size": micro, "gradient_accumulation_steps": accumulation}
            history.append(epoch_record)
            improved = accuracy > best_accuracy or (accuracy == best_accuracy and val_loss < best_loss)
            if improved:
                best_accuracy, best_loss, best_epoch, stale = accuracy, val_loss, epoch + 1, 0
                metadata = {"spec": spec, "hparams": hparams, "seed": seed, "split_id": SPLIT_ID,
                            "fingerprint": fingerprint, "best_epoch": best_epoch,
                            "validation_accuracy": best_accuracy, "validation_loss": best_loss,
                            "preprocessing": {"backbone": spec["backbone"],
                                              "normalizer": "csebuetnlp/normalizer" if spec["backbone"] == "banglabert" else "Unicode NFC and whitespace",
                                              "max_length": hparams["max_length"]},
                            "source": checkpoint_source(spec["backbone"]),
                            "requested_revision": CONFIG.get("model_revisions", {}).get(spec["backbone"], "main"),
                            "resolved_revision": getattr(model.encoder.config, "_commit_hash", None),
                            "run_mode": CONFIG["run_mode"]}
                save_portable_checkpoint(model, tokenizer, checkpoint, metadata)
            else:
                stale += 1
            elapsed = elapsed_before + time.perf_counter() - started
            atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                              "rng": rng_state(), "epoch": epoch + 1, "best_epoch": best_epoch,
                              "stale": stale, "best_accuracy": best_accuracy, "best_loss": best_loss,
                              "history": history, "lr_history": lr_history, "elapsed": elapsed,
                              "fingerprint": fingerprint, "updates_per_epoch": updates_per_epoch}, last_path)
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            pd.DataFrame(lr_history).to_csv(run_dir / "learning_rate_history.csv", index=False)
            print(f"{spec['id']} seed {seed}, epoch {epoch + 1}: val accuracy {accuracy:.4f}, val loss {val_loss:.4f}")
        elapsed = elapsed_before + time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else 0.0
        # Compare the selected model before/after a portable disk restoration.
        model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=DEVICE, weights_only=True))
        probe = val_frame.iloc[:min(2, len(val_frame))]
        before = predict_frame(model, tokenizer, probe, spec["backbone"], batch_size=1,
                               option_only=spec.get("option_only", False))["logits"]
        # Parameter groups and the final loop variable also retain GPU parameters.
        # Release every reference before allocating the restored model.
        del model, optimizer, scheduler, scaler
        decay = no_decay = parameter = None
        cleanup_memory()
        restored, restored_tokenizer, metadata = load_experiment(checkpoint)
        after = predict_frame(restored, restored_tokenizer, probe, spec["backbone"], batch_size=1,
                              option_only=spec.get("option_only", False))["logits"]
        np.testing.assert_allclose(before, after, rtol=2e-5, atol=2e-5)
        del restored, restored_tokenizer
        cleanup_memory()
        result = {"checkpoint": str(checkpoint), "best_epoch": best_epoch,
                  "validation_accuracy": best_accuracy, "validation_loss": best_loss,
                  "training_seconds": elapsed, "trainable_parameters": parameter_count,
                  "peak_gpu_memory_mb": peak, "history": history, "seed": seed, "spec": spec,
                  "hparams": hparams, "fingerprint": fingerprint, "split_id": SPLIT_ID,
                  "reload_max_abs_logit_difference": float(np.max(np.abs(before - after))),
                  "microbatch_size": micro, "gradient_accumulation_steps": accumulation,
                  "gradient_checkpointing": checkpointing, "memory_info": memory_info,
                  "training_precision": str(amp_dtype).removeprefix("torch.") if enabled else "float32"}
        result["retain_checkpoint"] = bool(CONFIG.get("save_checkpoints", True))
        atomic_json(run_dir / "completed.json", result)
        if not CONFIG.get("keep_resume_state", False):
            last_path.unlink(missing_ok=True)
        return result
    finally:
        model = optimizer = scheduler = scaler = None
        decay = no_decay = None
        cleanup_memory()


def train_experiment(spec, train_frame, val_frame, seed, hparams, run_dir):
    hparams = {**CONFIG, **hparams}
    attention_dropout = hparams.get("attention_dropout", hparams["dropout"])
    # JSON identity contains training settings, not an imported resume location.
    hparams = {key: hparams[key] for key in (
        "max_length", "train_batch_size", "eval_batch_size", "gradient_accumulation_steps",
        "learning_rate", "weight_decay", "epochs", "warmup_ratio", "max_grad_norm",
        "dropout", "early_stopping_patience", "attention_heads", "hard_negative_margin",
        "alpha", "beta", "rationale_temperature", "use_mixed_precision")}
    hparams["attention_dropout"] = attention_dropout
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if len(train_frame) == 0 or len(val_frame) == 0:
        raise ValueError("Training and validation frames must be non-empty.")
    if set(train_frame.group_id).intersection(val_frame.group_id):
        raise AssertionError("A question group overlaps training and validation.")
    fingerprint = experiment_fingerprint(spec, hparams, seed, train_frame, val_frame)
    completed_path = run_dir / "completed.json"
    if completed_path.exists():
        if not CONFIG.get("resume_completed", True):
            raise FileExistsError(f"Completed experiment exists at {run_dir}; choose a new output directory to retrain.")
        result = json.loads(completed_path.read_text(encoding="utf-8"))
        if result["fingerprint"] != fingerprint:
            raise ValueError(f"Completed experiment configuration mismatch at {run_dir}.")
        # Imported artifact trees can move; repair only this known relative location.
        result["checkpoint"] = str(run_dir / "best")
        if not (Path(result["checkpoint"]) / "model.pt").exists():
            raise FileNotFoundError("Completed metrics exist, but the selected model is missing.")
        print(f"Using completed experiment: {spec['id']}, seed {seed}.")
        return result
    micro, accumulation, checkpointing, memory_info = memory_settings(hparams)
    effective = micro * accumulation
    oom_attempts = []
    while True:
        try:
            result = _train_attempt(spec, train_frame, val_frame, seed, hparams, run_dir,
                                    micro, accumulation, checkpointing, fingerprint, memory_info)
            result["oom_retries"] = oom_attempts
            atomic_json(completed_path, result)
            return result
        except torch.cuda.OutOfMemoryError as error:
            oom_attempts.append({"microbatch_size": micro, "message": str(error)})
            atomic_json(run_dir / "oom_retries.json", oom_attempts)
            error.__traceback__ = None
            cleanup_memory()
            if micro == 1:
                raise RuntimeError("CUDA memory exhausted at microbatch 1 with checkpointing. Use a larger GPU or reduce CONFIG['max_length'] explicitly.") from error
            micro = max(1, micro // 2)
            accumulation = max(1, math.ceil(effective / micro))
            checkpointing = True
            print(f"CUDA memory retry from saved epoch: microbatch {micro}, accumulation {accumulation}.")


# %% Offline architecture and loss tests using tiny random selected-family encoders
def run_architecture_tests():
    from transformers import BertConfig, DistilBertConfig, ElectraConfig
    from transformers import BertTokenizerFast

    seed_everything(101)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, previous_threads))
    test_device = DEVICE
    configurations = {
        "banglabert": ElectraConfig(vocab_size=40, embedding_size=24, hidden_size=32,
                                    num_hidden_layers=1, num_attention_heads=4, intermediate_size=48),
        "mbert": BertConfig(vocab_size=40, hidden_size=32, num_hidden_layers=1,
                            num_attention_heads=4, intermediate_size=48),
        "distilbert": DistilBertConfig(vocab_size=40, dim=32, n_layers=1, n_heads=4,
                                      hidden_dim=48),
    }
    reports = []
    try:
        for backbone, configuration in configurations.items():
            kinds = ("standard", "cora") if backbone == "banglabert" else ("standard",)
            for kind in kinds:
                spec = {"id": f"test_{backbone}_{kind}", "backbone": backbone, "kind": kind,
                        "attention": True, "hard_negative": kind == "cora", "rationale": kind == "cora"}
                hp = {**CONFIG, "dropout": 0.0, "attention_heads": 4}
                model = build_model(spec, hp, encoder=AutoModel.from_config(configuration)).to(test_device)
                ids = torch.randint(5, 40, (2, 4, 9), device=test_device)
                mask = torch.ones_like(ids)
                mask[:, :, -2:] = 0
                labels = torch.tensor([1, 3], device=test_device)
                batch = {"input_ids": ids, "attention_mask": mask, "token_type_ids": torch.zeros_like(ids),
                         "labels": labels, "rationale_mask": torch.tensor([True, False], device=test_device),
                         "rationale_inputs": {"input_ids": ids[:, 0], "attention_mask": mask[:, 0]}}
                model.train()
                output = model(**batch)
                assert output["logits"].shape == (2, 4)
                loss = joint_losses(output, batch, spec, hp)
                torch.testing.assert_close(loss["qa"], F.cross_entropy(output["logits"].float(), labels))
                loss["total"].backward()
                assert model.scorer.weight.grad is not None
                assert torch.isfinite(model.scorer.weight.grad).all()
                assert any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in model.encoder.parameters())
                if kind == "cora":
                    assert model.option_attention.in_proj_weight.grad is not None
                model.eval()
                with torch.inference_mode():
                    plain = {k: batch[k] for k in ("input_ids", "attention_mask", "token_type_ids")}
                    reference = model(**plain)["logits"]
                    permutation = torch.tensor([2, 0, 3, 1], device=test_device)
                    changed = model(**{k: v[:, permutation] for k, v in plain.items()})["logits"]
                    difference = float((changed - reference[:, permutation]).abs().max())
                    torch.testing.assert_close(changed, reference[:, permutation], rtol=2e-5, atol=2e-5)
                    changed_masked = ids.clone()
                    changed_masked[:, :, -2:] = 7
                    padding_logits = model(input_ids=changed_masked, attention_mask=mask)["logits"]
                    torch.testing.assert_close(reference, padding_logits, rtol=2e-5, atol=2e-5)
                reports.append({"model": f"{backbone}_{kind}", "forward_backward": "passed",
                                "permutation_max_difference": difference, "device": str(test_device),
                                "weights": "tiny random test-only configuration"})
                del model, output, loss, reference, changed
        logits = torch.tensor([[1., 3., 2., 0.], [0., 1., 2., 3.]], requires_grad=True, device=test_device)
        target = torch.tensor([1, 0], device=test_device)
        expected_hard = torch.tensor((0.0 + 3.2) / 2, device=test_device)
        torch.testing.assert_close(hard_negative_loss(logits, target), expected_hard)
        hard_negative_loss(logits, target).backward()
        assert logits.grad[1, 0] < 0 and logits.grad[1, 3] > 0
        candidates = torch.randn(2, 4, 8, requires_grad=True, device=test_device)
        no_eligible = torch.zeros(2, dtype=torch.bool, device=test_device)
        empty_loss = rationale_alignment_loss(candidates, None, target, no_eligible)
        assert empty_loss.item() == 0 and empty_loss.requires_grad
        empty_loss.backward()
        assert candidates.grad.abs().sum() == 0
        candidates.grad.zero_()
        one_eligible = torch.tensor([True, False], device=test_device)
        rationale = torch.randn(1, 8, requires_grad=True, device=test_device)
        rationale_alignment_loss(candidates, rationale, target, one_eligible).backward()
        assert candidates.grad[0].abs().sum() > 0 and candidates.grad[1].abs().sum() == 0
        for permutation in itertools.permutations(range(4)):
            for label in range(4):
                assert permutation[permutation.index(label)] == label
        # Real Hugging Face tokenizer + dynamic collator + portable checkpoint roundtrip.
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "কেন", "গরম", "পানি", "বরফ"]
            vocabulary += [f"token{i}" for i in range(40 - len(vocabulary))]
            (temporary / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(temporary / "vocab.txt"), do_lower_case=False)
            frame = pd.DataFrame([{"original_row_id": "synthetic_1", "question": "পানি কেন গরম",
                                   "options": ["পানি", "বরফ", "গরম", "কেন"], "label": 1,
                                   "category": "Physical", "group_id": "synthetic_1",
                                   "explanation": "পানি বরফ", "rationale_eligible": True}])
            dataset = MCQDataset(frame, tokenizer, "mbert", training=True, rationale=True)
            collated = MCQCollator(tokenizer)([dataset[0]])
            assert collated["input_ids"].shape[:2] == (1, 4)
            assert collated["labels"].tolist() == [1]
            inference_dataset = MCQDataset(frame, tokenizer, "mbert", training=False, rationale=True)
            assert "rationale" not in inference_dataset[0]
            test_spec = {"id": "tiny_roundtrip", "kind": "standard", "backbone": "mbert"}
            hp = {**CONFIG, "dropout": 0.0}
            model = build_model(test_spec, hp, AutoModel.from_config(configurations["mbert"])).to(test_device).eval()
            first = predict_frame(model, tokenizer, frame, "mbert")["logits"]
            metadata = {"spec": test_spec, "hparams": hp, "test_only": True}
            save_portable_checkpoint(model, tokenizer, temporary / "saved", metadata)
            restored, restored_tokenizer, _ = load_experiment(temporary / "saved", device=test_device)
            second = predict_frame(restored, restored_tokenizer, frame, "mbert")["logits"]
            np.testing.assert_allclose(first, second, rtol=2e-5, atol=2e-5)
            assert restored.max_length == hp["max_length"]
            limited = MCQDataset(frame, tokenizer, "mbert", max_length=5)[0]
            assert max(len(choice["input_ids"]) for choice in limited["choices"]) <= 5
            reports.append({"test": "native_tokenizer_dynamic_collation_portable_reload", "status": "passed",
                            "max_logit_difference": float(np.max(np.abs(first - second)))})
            del model, restored
    finally:
        torch.set_num_threads(previous_threads)
        cleanup_memory()
    return {"status": "passed", "device": str(test_device), "tests": reports,
            "scope": "tiny random selected-family architecture tests, not pretrained research training"}
