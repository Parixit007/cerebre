"""Dataclass configs loaded from YAML."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 1536  # defaults = Cerebre 700M (configs/model_p7.yaml)
    n_layers: int = 24
    n_heads: int = 12
    ffn_mult: float = 8 / 3
    ffn_multiple_of: int = 64
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    gradient_checkpointing: bool = False
    head_fp32: bool = True  # output head matmul in fp32; False = autocast dtype (bf16 on TPU, fp16 tensor cores)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def ffn_hidden(self) -> int:
        h = int(self.d_model * self.ffn_mult)
        m = self.ffn_multiple_of
        return ((h + m - 1) // m) * m


@dataclass
class DiffusionConfig:
    t_eps: float = 1e-3           # t ~ U(eps, 1)
    loss_weighting: str = "elbo"  # "elbo" (1/t, established) or "none" (experimental)
    eos_fill_weight: float = 0.3  # SFT: loss weight on EOS tokens that pad the response canvas
    prompt_drop_prob: float = 0.1  # SFT: replace prompt with MASK for classifier-free guidance
    random_length_prob: float = 0.01  # pretraining: LLaDA-style random-length batches


@dataclass
class TrainConfig:
    run_name: str = "pretrain_p7"
    stage: str = "pretrain"  # "pretrain" or "sft"
    data_dir: str = "data/tokens/pretrain"
    out_dir: str = "runs"
    seed: int = 1234
    micro_batch: int = 8
    seq_len: int = 512
    grad_accum: int = 32
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    total_steps: int = 16000
    decay_frac: float = 0.15       # WSD: final fraction of steps used for linear decay
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ema_on_host: bool = False         # TPU: keep the EMA weights in host RAM on the main process only
    ema_every: int = 1                 # update the EMA every N steps (decay applied N times)
    precision: str = "bf16"        # "bf16" (Mac/Ampere), "fp16" (T4/P100, uses loss scaling) or "fp32"
    compile: bool | str = False    # False | "model" | "blocks" (torch.compile each block; CUDA only)
    eval_every: int = 250
    eval_batches: int = 16
    ckpt_every_minutes: float = 30.0
    snapshot_every_steps: int = 2000  # fp16 EMA weight snapshots for checkpoint comparison
    log_every: int = 10
    mps_high_watermark: float = 0.0  # 0 = leave default; set via env before torch import
    max_memory_gb: float = 10.0
    init_from: str = ""              # SFT: path to pretrained checkpoint
    sample_every: int = 1000
    sample_prompts: list[str] = field(default_factory=list)
    tokenizer: str = "data/tokenizer/tokenizer.json"
    data_mix: dict = field(default_factory=lambda: {"fineweb_edu": 0.55, "enwiki": 0.33, "simplewiki": 0.12})
    sft_train: str = "data/sft/train.jsonl"
    sft_val: str = "data/sft/val.jsonl"
    tokens_per_micro: int = 2048     # SFT: micro-batch = tokens_per_micro // bucket_length
    early_stop_patience: int = 0     # evals without val improvement before stopping (0 = off)
    # Duty cycle for training on a laptop GPU (scripts/train.py): cap busy time and rest periodically.
    gpu_duty: float = 0.5            # fraction of wall time the GPU may be busy while working
    work_minutes: float = 15.0
    rest_minutes: float = 5.0
    # Temperature guard (hottest SoC die sensor): pause at temp_pause_c, resume at temp_resume_c.
    temp_pause_c: float = 90.0
    temp_resume_c: float = 65.0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:10]


def _merge(dc, d: dict):
    names = {f.name for f in dataclasses.fields(dc)}
    for k, v in (d or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key {type(dc).__name__}.{k}")
        setattr(dc, k, v)
    return dc


def load_config(*paths: str | Path) -> Config:
    """Load and merge YAML files left to right (later files override earlier)."""
    cfg = Config()
    for p in paths:
        d = yaml.safe_load(Path(p).read_text()) or {}
        _merge(cfg.model, d.get("model"))
        _merge(cfg.diffusion, d.get("diffusion"))
        _merge(cfg.train, d.get("train"))
    return cfg


def config_from_dict(d: dict) -> Config:
    cfg = Config()
    _merge(cfg.model, d.get("model"))
    _merge(cfg.diffusion, d.get("diffusion"))
    _merge(cfg.train, d.get("train"))
    return cfg
