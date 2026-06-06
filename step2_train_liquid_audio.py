"""
step2_train_liquid_audio.py  –  Fine-tune LFM2.5-Audio-1.5B (backbone only, Japanese TTS)

HOW THE TRAINING LOOP WORKS (verified from lfm2_audio.py source):
  - LFM2AudioModel has NO forward() — only generate_sequential / generate_interleaved
  - LFM2AudioChatMapper → LFM2AudioTrainingSample fields:
      text (1, L_text), audio_in (128, T_mel), audio_in_lens (N,),
      audio_out (C, T_a), modality_flag (1, L_total), supervision_mask (1, L_total)
  - model._prefill(**fields) → in_emb (1, L_total, D)
  - model.lfm(inputs_embeds=in_emb) → hidden (1, L_total, D)
  - NLL loss over supervised positions, split by modality_flag

Setup:
    pip install liquid-audio datasets huggingface_hub soundfile wandb torchaudio
    pip install flash-attn --no-build-isolation  # optional

    WANDB_API_KEY=... HF_TOKEN=hf_xxx python step2_train_liquid_audio.py \
        --dataset your-username/ja-tts-dataset \
        --push_to_hub your-username/lfm2-audio-japanese \
        --wandb_project lfm2-audio-ja-tts
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, login as hf_login
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor
from liquid_audio.data.mapper import LFM2AudioChatMapper
from liquid_audio.data.types import AudioSegment, ChatMessage, TextSegment
from liquid_audio.utils import LFMModality


HF_REPO = "LiquidAI/LFM2.5-Audio-1.5B-JP"

# Freeze everything except model.lfm (the LFM2 backbone we want to train)
FREEZE_PATTERNS = [
    "conformer",
    "audio_adapter",
    "depthformer",
    "depth_linear",
    "depth_embeddings",
    "audio_embedding",
]


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------
class WandbLogger:
    def __init__(self, enabled, project, name, config):
        self.enabled = enabled
        if not enabled:
            return
        try:
            import wandb
            self.wandb = wandb
            wandb.init(project=project, name=name, config=config)
            print(f"  [W&B] {wandb.run.url}\n")
        except ImportError:
            print("  [W&B] not installed – disabled.")
            self.enabled = False

    def log(self, metrics, step=None):
        if self.enabled:
            self.wandb.log(metrics, step=step)

    def log_summary(self, metrics):
        if self.enabled:
            for k, v in metrics.items():
                self.wandb.run.summary[k] = v

    def watch(self, model, log_freq=100):
        if self.enabled:
            self.wandb.watch(model, log="gradients", log_freq=log_freq)

    def finish(self):
        if self.enabled:
            self.wandb.finish()


# ---------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------
def apply_freeze(model: LFM2AudioModel) -> dict:
    print("  Named top-level children:")
    for child_name, child_module in model.named_children():
        freeze = any(pat in child_name for pat in FREEZE_PATTERNS)
        print(f"    {child_name:45s}  {'[FREEZE]' if freeze else '[TRAIN] '}")
        if freeze:
            for p in child_module.parameters():
                p.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable : {trainable:>12,}  ({100*trainable/total:.1f}%)")
    print(f"  Frozen    : {total-trainable:>12,}")
    print(f"  Total     : {total:>12,}\n")
    return {"params_trainable": trainable, "params_frozen": total - trainable, "params_total": total}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TTSDataset(Dataset):
    def __init__(self, hf_dataset, mapper: LFM2AudioChatMapper):
        self.data   = hf_dataset
        self.mapper = mapper

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        try:
            audio_bytes = row.get("target_audio")
            if not audio_bytes:
                return None
            system_prompt = row.get("system_prompt") or \
                "Perform TTS in Japanese. Use a natural Japanese female voice."
            input_text = row.get("input_text") or row.get("target_text", "")
            if not input_text.strip():
                return None

            messages = [
                ChatMessage(role="system",    content=[TextSegment(text=system_prompt)]),
                ChatMessage(role="user",      content=[TextSegment(text=input_text)]),
                ChatMessage(role="assistant", content=[AudioSegment(audio=audio_bytes)]),
            ]
            return self.mapper(messages)   # → LFM2AudioTrainingSample

        except Exception:
            print(f"  [Dataset skip idx={idx}]")
            traceback.print_exc()
            return None


def collate_fn(batch):
    return [b for b in batch if b is not None]


# ---------------------------------------------------------------------------
# Loss
#
# _prefill() signature (from lfm2_audio.py source):
#   text, audio_in, audio_in_lens, audio_out, modality_flag
#
# supervision_mask: True at positions the model should predict (assistant tokens).
# Standard causal LM: hidden[t] predicts token[t+1], so we shift by 1.
#
# For TTS (no audio input), all supervised positions are AUDIO_OUT.
# The audio token targets live in audio_out (C, T_a).
# We map each supervised global position → its local index within audio_out
# using a cumulative count of AUDIO_OUT positions in modality_flag.
# ---------------------------------------------------------------------------
def compute_loss(model: LFM2AudioModel, sample: Any,
                 device: torch.device, codebooks: int = 1) -> torch.Tensor:

    fields = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in dataclasses.asdict(sample).items()
    }

    text          = fields["text"]             # (1, L_text)
    audio_in      = fields["audio_in"]         # (128, T_mel)  – empty for TTS
    audio_in_lens = fields["audio_in_lens"]    # (N,)          – empty for TTS
    audio_out     = fields["audio_out"]        # (C, T_a)
    modality_flag = fields["modality_flag"]    # (1, L_total)
    sup_mask      = fields["supervision_mask"] # (1, L_total) bool

    # 1. Build unified input embeddings
    in_emb = model._prefill(
        text=text, audio_in=audio_in, audio_in_lens=audio_in_lens,
        audio_out=audio_out, modality_flag=modality_flag,
    )  # (1, L_total, D)

    # 2. Run backbone (no KV cache – full sequence for training)
    lfm_out = model.lfm(inputs_embeds=in_emb, use_cache=False)
    hidden  = lfm_out.last_hidden_state  # (1, L_total, D)

    # 3. Identify supervised positions and their shifted hidden states
    sup_flat = sup_mask[0]                                        # (L_total,)
    mod_flat = modality_flag[0]                                   # (L_total,)

    tgt_pos = sup_flat.nonzero(as_tuple=True)[0]                  # global indices of targets
    if tgt_pos.numel() == 0:
        return hidden.new_tensor(0.0, requires_grad=True)

    # hidden at position i-1 predicts the token at position i
    src_pos = (tgt_pos - 1).clamp(min=0)
    h_pred  = hidden[0, src_pos]                                  # (N_sup, D)
    sup_mod = mod_flat[tgt_pos]                                   # (N_sup,) modalities

    losses: list[torch.Tensor] = []

    # 4a. Text supervised positions
    is_text = sup_mod == int(LFMModality.TEXT)
    if is_text.any():
        h_text      = h_pred[is_text]                             # (N_t, D)
        tgt_pos_t   = tgt_pos[is_text]                            # (N_t,) global
        # local index within the text-token sequence:
        # cumsum of TEXT flags gives rank of each position among text tokens
        text_cumsum = (mod_flat == int(LFMModality.TEXT)).cumsum(0)  # (L,)
        local_t     = text_cumsum[tgt_pos_t] - 1                 # (N_t,)
        target_ids  = text[0, local_t]                            # (N_t,)
        logits      = F.linear(h_text, model.lfm.embed_tokens.weight)
        losses.append(F.cross_entropy(logits, target_ids))

    # 4b. Audio supervised positions
    is_audio = sup_mod == int(LFMModality.AUDIO_OUT)
    if is_audio.any():
        h_audio     = h_pred[is_audio]                            # (N_a, D)
        tgt_pos_a   = tgt_pos[is_audio]                           # (N_a,) global
        # local index within audio_out time axis
        audio_cumsum = (mod_flat == int(LFMModality.AUDIO_OUT)).cumsum(0)  # (L,)
        local_a      = audio_cumsum[tgt_pos_a] - 1               # (N_a,)

        for cb in range(min(codebooks, audio_out.shape[0])):
            target_ids = audio_out[cb, local_a]                   # (N_a,)
            # audio_embedding is SharedEmbedding over all codebooks concatenated.
            # Codebook cb occupies rows [cb*vocab_size : (cb+1)*vocab_size].
            vocab = model.audio_vocab_size
            w = model.audio_embedding.embedding.weight[cb * vocab:(cb + 1) * vocab]
            logits = F.linear(h_audio, w)                         # (N_a, vocab)
            losses.append(F.cross_entropy(logits, target_ids))

    if not losses:
        return hidden.new_tensor(0.0, requires_grad=True)

    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, dataset, device, codebooks, max_samples=64):
    model.eval()
    total, count = 0.0, 0
    for idx in range(min(max_samples, len(dataset))):
        sample = dataset[idx]
        if sample is None:
            continue
        try:
            loss   = compute_loss(model, sample, device, codebooks=codebooks)
            total += loss.item()
            count += 1
        except Exception:
            print(f"  [Val skip idx={idx}]")
            traceback.print_exc()
    model.train()
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(model, processor, path, metadata=None):
    path.mkdir(parents=True, exist_ok=True)
    lfm_state = {k: v for k, v in model.state_dict().items() if k.startswith("lfm.")}
    torch.save(lfm_state, path / "lfm_state.pt")
    # processor has no save_pretrained — load from base repo at inference time
    # Save the base repo name so the README knows where to load from
    # Save model conf as JSON (model.conf, not model.config)
    import json
    conf_dict = vars(model.conf) if hasattr(model, "conf") else {}
    with open(path / "model_conf.json", "w") as f:
        json.dump({k: v for k, v in conf_dict.items() if isinstance(v, (int, float, str, bool, list))}, f, indent=2)
    meta_str = "\n".join(f"- {k}: {v}" for k, v in metadata.items()) if metadata else ""
    (path / "README.md").write_text(
        "# LFM2.5-Audio fine-tuned: Japanese TTS\n\n"
        "Base: `LiquidAI/LFM2.5-Audio-1.5B`  Trained: lfm.* backbone only.\n\n"
        + (f"## Metadata\n{meta_str}\n\n" if meta_str else "")
        + "## Load\n```python\nfrom liquid_audio import LFM2AudioModel, LFM2AudioProcessor\n"
        "import torch\nbase='LiquidAI/LFM2.5-Audio-1.5B'\n"
        "processor=LFM2AudioProcessor.from_pretrained(base)\n"
        "model=LFM2AudioModel.from_pretrained(base)\n"
        "model.load_state_dict(torch.load('lfm_state.pt',map_location='cpu'),strict=False)\n```\n"
    )
    print(f"  [Saved] {path}  ({len(lfm_state)} tensors)")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] {device}")
    if device.type == "cuda":
        print(f"         {torch.cuda.get_device_name(0)}"
              f"  VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB")

    if args.token:
        hf_login(token=args.token, add_to_git_credential=False)
        print("  [HF] Logged in")

    print(f"\n[Load] {HF_REPO} ...")
    processor = LFM2AudioProcessor.from_pretrained(HF_REPO, device=device).eval()
    model     = LFM2AudioModel.from_pretrained(HF_REPO, device=device).to(dtype=torch.bfloat16)

    print("\n[Freeze]")
    param_counts = apply_freeze(model)
    model.train()

    # The mapper must produce audio_out with shape[0] == model.codebooks to
    # satisfy the assert inside model._prefill(). args.codebooks only controls
    # how many codebooks contribute to the loss (passed to compute_loss).
    mapper = LFM2AudioChatMapper(processor, codebooks=model.codebooks)

    print(f"[Data] {args.dataset}")
    raw      = load_dataset(args.dataset)
    train_ds = TTSDataset(raw["train"],      mapper)
    val_ds   = TTSDataset(raw["validation"], mapper)
    print(f"  train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer  = AdamW(trainable_params, lr=args.lr,
                       weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_steps = args.epochs * max(len(train_loader) // args.grad_accum, 1)
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    logger = WandbLogger(
        enabled = args.wandb_project is not None,
        project = args.wandb_project or "lfm2-audio-ja-tts",
        name    = args.wandb_run_name or f"backbone-lr{args.lr}-ep{args.epochs}",
        config  = {"base_model": HF_REPO, "dataset": args.dataset,
                   "epochs": args.epochs, "lr": args.lr, "codebooks": args.codebooks,
                   "grad_accum": args.grad_accum, **param_counts},
    )
    logger.watch(model, log_freq=args.log_every)

    print(f"\n[Train] epochs={args.epochs}  lr={args.lr}  "
          f"grad_accum={args.grad_accum}  steps≈{total_steps}\n")

    output_dir    = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_step   = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_steps = 0.0, 0
        accum = torch.tensor(0.0, device=device)
        optimizer.zero_grad()
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            for sample in batch:
                try:
                    loss = compute_loss(model, sample, device, codebooks=args.codebooks)
                    (loss / args.grad_accum).backward()
                    accum = accum + loss.detach() / args.grad_accum
                except Exception:
                    print("  [Skip sample]")
                    traceback.print_exc()
                    continue

            if (batch_idx + 1) % args.grad_accum == 0 or batch_idx == len(train_loader) - 1:
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                step_loss    = accum.item() * args.grad_accum
                ep_loss     += step_loss
                ep_steps    += 1
                accum        = torch.tensor(0.0, device=device)
                current_lr   = scheduler.get_last_lr()[0]

                logger.log({"train/loss": step_loss, "train/grad_norm": grad_norm,
                            "train/lr": current_lr, "train/epoch": epoch}, step=global_step)

                if global_step % args.log_every == 0:
                    print(f"  ep={epoch}/{args.epochs}  step={global_step}"
                          f"  loss={step_loss:.4f}  gnorm={grad_norm:.3f}"
                          f"  lr={current_lr:.2e}  t={time.time()-t0:.0f}s")

        avg_train = ep_loss / max(ep_steps, 1)
        val_loss  = evaluate(model, val_ds, device, args.codebooks, args.val_samples)
        is_best   = val_loss < best_val_loss

        logger.log({"epoch/train_loss": avg_train, "epoch/val_loss": val_loss,
                    "epoch/epoch": epoch}, step=global_step)
        print(f"\nEpoch {epoch}  train={avg_train:.4f}  val={val_loss:.4f}"
              + ("  ← best" if is_best else "") + "\n")

        ckpt_meta = {"epoch": epoch, "global_step": global_step,
                     "train_loss": f"{avg_train:.4f}", "val_loss": f"{val_loss:.4f}"}
        save_checkpoint(model, processor, output_dir / f"checkpoint-epoch{epoch}", ckpt_meta)

        if is_best:
            best_val_loss = val_loss
            save_checkpoint(model, processor, output_dir / "best", ckpt_meta)
            logger.log_summary({"best_val_loss": best_val_loss, "best_epoch": epoch})
            print(f"  *** New best val={best_val_loss:.4f} ***\n")

    logger.finish()

    if args.push_to_hub:
        print(f"\n[Push] → {args.push_to_hub}")
        api = HfApi(token=args.token)
        api.create_repo(args.push_to_hub, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(output_dir / "best"), repo_id=args.push_to_hub,
            repo_type="model",
            commit_message="Fine-tuned LFM2 backbone (Japanese TTS, backbone-only)",
        )
        print(f"[Done] https://huggingface.co/{args.push_to_hub}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",        required=True)
    p.add_argument("--token",          default=os.environ.get("HF_TOKEN"))
    p.add_argument("--output_dir",     default="./lfm2-audio-ja-tts")
    p.add_argument("--push_to_hub",    default=None)
    p.add_argument("--epochs",         type=int,   default=3)
    p.add_argument("--lr",             type=float, default=2e-5)
    p.add_argument("--weight_decay",   type=float, default=0.01)
    p.add_argument("--grad_accum",     type=int,   default=8)
    p.add_argument("--grad_clip",      type=float, default=1.0)
    p.add_argument("--codebooks",      type=int,   default=1,
                   help="Mimi codebooks in loss (1=semantic, up to 8)")
    p.add_argument("--val_samples",    type=int,   default=64)
    p.add_argument("--log_every",      type=int,   default=50)
    p.add_argument("--wandb_project",  default=None)
    p.add_argument("--wandb_run_name", default=None)
    args = p.parse_args()

    print("=" * 60)
    print("  LFM2.5-Audio  |  Japanese TTS  |  Backbone-only fine-tune")
    print("=" * 60)
    for k, v in vars(args).items():
        if k != "token":
            print(f"  {k:<20} {v}")
    print("=" * 60)
    train(args)


if __name__ == "__main__":
    main()
