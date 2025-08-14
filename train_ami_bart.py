# train_ami_bart.py
"""
Author: Fengkai Liu
Date: 2025-08-12
Description: Fine-tune BART on AMI Query-based Meeting Summarization Corpus for summarization.
This script prepares the AMI and QMSum dataset, trains a BART model, and evaluates it using ROUGE scores.
I asked ChatGPT to refined the comments and improved the code’s structure and style.
"""
import os, json, argparse, statistics
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.amp import GradScaler, autocast
from transformers import (
    BartForConditionalGeneration,
    BartTokenizerFast,
    get_linear_schedule_with_warmup,
)
from rouge_score import rouge_scorer

# ---------- Dataset ----------
class SummDataset(Dataset):
    """
    Custom PyTorch Dataset for summarization tasks.
    Loads source-target pairs from a JSONL file and tokenizes them
    for use with a Hugging Face model.
    """
    def __init__(self, path, tokenizer, max_src=1024, max_tgt=256):
        # Each line in JSONL is expected to be: {"src": "...", "tgt": "..."}
        with open(path, encoding="utf-8") as f:
            self.items = [json.loads(l) for l in f]
        self.tok = tokenizer
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        """
        Tokenize a single example into:
        - input_ids, attention_mask for source
        - labels for target (PAD tokens masked to -100 for loss calculation)
        """
        ex = self.items[i]
        src = self.tok(
            ex["src"], max_length=self.max_src, truncation=True,
            padding="max_length", return_tensors="pt"
        )
        tgt = self.tok(
            ex["tgt"], max_length=self.max_tgt, truncation=True,
            padding="max_length", return_tensors="pt"
        )
        labels = tgt.input_ids.squeeze()
        # Mask padding so that loss ignores PAD positions
        labels[labels == self.tok.pad_token_id] = -100
        return {
            "input_ids": src.input_ids.squeeze(),
            "attention_mask": src.attention_mask.squeeze(),
            "labels": labels
        }

# ---------- Robust HF -> jsonl ----------
def ensure_jsonl_from_hf(dataset_name: str, out_path: str, force_rewrite: bool = False):
    """
    Utility: Load a Hugging Face dataset and write it to a JSONL file in src/tgt format.
    If the file exists and is non-empty, skip unless force_rewrite=True.
    """
    from datasets import load_dataset
    out = Path(out_path)
    if out.exists() and out.stat().st_size > 0 and not force_rewrite:
        print(f"[data] Found non-empty {out}; skip rewriting. Use --force_rewrite to regenerate.")
        return

    print(f"[data] Loading HF dataset: {dataset_name}")
    ds = load_dataset(dataset_name)
    splits = [k for k in ["train", "validation", "test"] if k in ds] or list(ds.keys())
    print("[data] available splits:", splits)

    # Known field name pairs for common summarization datasets
    candidate_pairs = [
        ("dialogue", "summary"), ("Dialog", "Summary"), ("Dialogue", "Summaries"),
        ("transcript", "summary"), ("document", "summary"), ("text", "summary"),
        ("article", "summary"), ("src", "tgt"), ("source", "target")
    ]

    def lower_keys(d):
        # Create a mapping from lowercase to original keys to allow case-insensitive matching
        return {k.lower(): k for k in d.keys()}

    def pick_by_candidates(keys_map):
        # Prefer known field pairs if both exist
        for s, t in candidate_pairs:
            if s.lower() in keys_map and t.lower() in keys_map:
                return keys_map[s.lower()], keys_map[t.lower()]
        return None

    def auto_detect_fields(dset, max_probe=200):
        """
        Fallback: detect source and target fields by average string length.
        The longest field is assumed to be the source, and the second-longest is the target.
        """
        lens = {}
        n = 0
        for ex in dset:
            n += 1
            for k, v in ex.items():
                if isinstance(v, str):
                    lens.setdefault(k, []).append(len(v.strip()))
            if n >= max_probe:
                break
        stats = [(k, statistics.mean(v)) for k, v in lens.items() if len(v) >= 5]
        if not stats:
            return None
        stats.sort(key=lambda x: x[1], reverse=True)
        if len(stats) >= 2:
            return stats[0][0], stats[1][0]
        return None

    out.parent.mkdir(parents=True, exist_ok=True)
    cnt = 0
    with out.open("w", encoding="utf-8") as fw:
        for split in splits:
            dset = ds[split]
            sample = next(iter(dset))
            keys_map = lower_keys(sample)
            pair = pick_by_candidates(keys_map) or auto_detect_fields(dset)
            if not pair:
                print(f"[data][{split}] cannot detect fields; skip.")
                continue
            s_key, t_key = pair
            print(f"[data][{split}] use fields -> SRC='{s_key}', TGT='{t_key}'")
            for ex in dset:
                s = (ex.get(s_key) or "").strip()
                t = (ex.get(t_key) or "").strip()
                if s and t:
                    fw.write(json.dumps({"src": s, "tgt": t}, ensure_ascii=False) + "\n")
                    cnt += 1

    if cnt == 0:
        ex0 = next(iter(ds[splits[0]]))
        print("[debug] sample keys:", list(ex0.keys()))
        raise RuntimeError(f"[data] Wrote 0 examples to {out}. Could not match fields.")
    print(f"[data] Wrote {cnt} examples -> {out.resolve()}")

# ---------- Decoding helpers ----------
def generate_with_strategy(model, tok, enc_inputs, strategy, args):
    """
    Generate text from the model using different decoding strategies:
    - beam search
    - diverse beam search
    - nucleus (top-p) sampling
    """
    if strategy == "beam":
        return model.generate(
            **enc_inputs, num_beams=args.num_beams, max_length=args.max_tgt,
            min_length=int(args.max_tgt * args.min_len_ratio),
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
            repetition_penalty=args.repetition_penalty, early_stopping=True
        )
    elif strategy == "diverse_beam":
        return model.generate(
            **enc_inputs, num_beams=args.num_beams, num_beam_groups=args.num_beam_groups,
            diversity_penalty=args.diversity_penalty, max_length=args.max_tgt,
            min_length=int(args.max_tgt * args.min_len_ratio),
            length_penalty=args.length_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
            repetition_penalty=args.repetition_penalty, early_stopping=True
        )
    elif strategy == "nucleus":
        return model.generate(
            **enc_inputs, do_sample=True, top_p=args.top_p, top_k=args.top_k,
            temperature=args.temperature, max_length=args.max_tgt,
            min_length=int(args.max_tgt * args.min_len_ratio),
            no_repeat_ngram_size=args.no_repeat_ngram,
            repetition_penalty=args.repetition_penalty, early_stopping=True
        )
    else:
        raise ValueError(f"Unknown decode strategy: {strategy}")

# ---------- ROUGE ----------
def compute_rouge(model, tok, pairs: List[Dict], device, args) -> Dict[str, float]:
    """
    Compute ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-Lsum) for a set of src/tgt pairs.
    Generation is done on the fly using the current model weights.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)
    model.eval()
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeLsum": 0.0}
    with torch.no_grad():
        for ex in pairs:
            enc = tok(
                ex["src"], max_length=args.max_src, truncation=True,
                padding=True, return_tensors="pt"
            ).to(device)
            gen = generate_with_strategy(model, tok, enc, args.decode, args)
            hyp = tok.decode(gen[0], skip_special_tokens=True)
            ref = ex["tgt"]
            s = scorer.score(ref, hyp)
            for k in agg:
                agg[k] += s[k].fmeasure
    n = max(1, len(pairs))
    for k in agg:
        agg[k] /= n
    return agg

# ---------- Plot LR ----------
def plot_lr_curve(lrs: List[float], out_png: str):
    """
    Save a plot of the learning rate schedule over training steps.
    This is optional; if matplotlib is unavailable, the function silently skips.
    """
    try:
        import matplotlib.pyplot as plt
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        plt.figure()
        plt.plot(lrs)
        plt.xlabel("Step")
        plt.ylabel("Learning Rate")
        plt.title("LR Schedule")
        plt.tight_layout()
        plt.savefig(out_png, dpi=180)
        print(f"[plot] Saved LR curve -> {out_png}")
    except Exception as e:
        print(f"[plot] Skip plotting: {e}")

# ---------- Early Stopping ----------
class EarlyStopping:
    """
    Stop training if the monitored metric does not improve for 'patience' evaluations.
    Supports 'min' mode (e.g., loss) and 'max' mode (e.g., ROUGE).
    """
    def __init__(self, patience=2, min_delta=0.0, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = None
        self.count = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """
        Update early stopping state with a new validation metric value.
        Returns True if training should stop.
        """
        if self.best is None:
            self.best = value
            return False
        improve = (value < self.best - self.min_delta) if self.mode == "min" else (value > self.best + self.min_delta)
        if improve:
            self.best = value
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.should_stop = True
        return self.should_stop

# ---------- Label Smoothing ----------
def xent_with_label_smoothing(logits, labels, ignore_index=-100, smoothing=0.0):
    """
    Cross-entropy loss with optional label smoothing.
    Ignores positions where label == ignore_index.
    """
    if smoothing <= 0:
        return torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=ignore_index
        )
    vocab = logits.size(-1)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)  # [B, T, V]
    labels = labels.view(-1)  # [B*T]
    ignore = labels.eq(ignore_index)

    # Weight for the true label when smoothing is applied
    smooth_pos = 1.0 - smoothing

    # Log-likelihood of the true (gold) token
    ll_true = log_probs.view(-1, vocab).gather(1, labels.clamp_min(0).unsqueeze(1)).squeeze(1)
    loss_true = -ll_true[~ignore].mean() * smooth_pos

    # Uniform expectation over the vocabulary (approximation term)
    loss_all = -(
        log_probs.view(-1, vocab).logsumexp(dim=-1)
        - torch.log(torch.tensor(vocab, device=log_probs.device))
    )[~ignore].mean() * smoothing

    return loss_true + loss_all

# ---------- Train ----------
def train(args):
    """
    Main training loop for fine-tuning BART on summarization datasets.
    Handles:
    - Data loading and materialization from HF to JSONL
    - Model/tokenizer setup
    - Optimizer & LR scheduler
    - Mixed-precision training (optional)
    - Validation with ROUGE
    - Early stopping
    - Checkpointing (best/last)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] Device: {device}")
    if device.type == "cuda":
        print(f"[env] GPU: {torch.cuda.get_device_name(0)} | CUDA={torch.version.cuda}")

    # Ensure dataset is available in JSONL format
    ensure_jsonl_from_hf(args.dataset, args.data_jsonl, force_rewrite=args.force_rewrite)

    # Load model & tokenizer
    tok = BartTokenizerFast.from_pretrained(args.model)
    model = BartForConditionalGeneration.from_pretrained(args.model)
    # Optionally override dropout values (useful for regularization on small datasets)
    if args.dropout is not None:
        model.config.dropout = args.dropout
    if args.attn_dropout is not None:
        model.config.attention_dropout = args.attn_dropout
    model.to(device)

    # Prepare datasets & loaders
    full_ds = SummDataset(args.data_jsonl, tok, max_src=args.max_src, max_tgt=args.max_tgt)
    n_total = len(full_ds)
    if n_total == 0:
        raise RuntimeError("Empty dataset.")
    n_val = max(1, int(n_total * args.val_ratio))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    print(f"[data] train={n_train}, val={n_val}, steps/epoch={len(train_loader)}")

    # Optimizer, scheduler, and AMP scaler
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    sch = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=int(0.06 * total_steps),
        num_training_steps=total_steps
    )
    scaler = GradScaler('cuda', enabled=args.fp16)
    lr_history: List[float] = []

    # Early stopping configuration
    metric_mode = "max" if args.metric.lower() != "loss" else "min"
    es = EarlyStopping(patience=args.patience, min_delta=args.min_delta, mode=metric_mode)
    best_metric = None
    best_dir = Path(args.save_dir) / "best"
    last_dir = Path(args.save_dir) / "last"
    best_dir.mkdir(parents=True, exist_ok=True)
    last_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for ep in range(args.epochs):
        # === Training loop ===
        model.train()
        running = 0.0
        opt.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            with autocast('cuda', enabled=args.fp16):
                labels_masked = batch["labels"].to(device)  # [B, T_tgt]
                # Prepare decoder inputs from labels (teacher forcing)
                dec_in = model.prepare_decoder_input_ids_from_labels(labels_masked)
                out = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    decoder_input_ids=dec_in,
                    use_cache=False
                )
                logits = out.logits  # [B, T_tgt, V]
                # Use custom CE with (optional) label smoothing; divide for gradient accumulation
                loss = xent_with_label_smoothing(
                    logits, labels_masked, ignore_index=-100,
                    smoothing=max(0.0, args.label_smoothing)
                ) / max(1, args.accum_steps)

            # Backprop with AMP
            scaler.scale(loss).backward()

            if step % args.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sch.step()
                lr_history.append(sch.get_last_lr()[0])

            running += loss.item() * max(1, args.accum_steps)
            global_step += 1
            if step % 50 == 0:
                print(f"[train] epoch {ep} step {step}/{len(train_loader)} loss {running/50:.4f}")
                running = 0.0

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                labels_masked = batch["labels"].to(device)
                dec_in = model.prepare_decoder_input_ids_from_labels(labels_masked)
                out = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    decoder_input_ids=dec_in,
                    use_cache=False
                )
                logits = out.logits
                vloss = xent_with_label_smoothing(
                    logits, labels_masked, ignore_index=-100,
                    smoothing=max(0.0, args.label_smoothing)
                )
                val_loss += vloss.item()
        val_loss /= max(1, len(val_loader))

        # Compute ROUGE on a subset of validation set for quick signal
        val_pairs = [full_ds.items[idx] for idx in val_ds.indices[: min(128, len(val_ds))]]
        rouge = compute_rouge(model, tok, val_pairs, device, args)
        print(f"[val] epoch {ep} loss={val_loss:.4f} | R1={rouge['rouge1']:.4f} R2={rouge['rouge2']:.4f} RL={rouge['rougeLsum']:.4f}")

        # Save last and (if improved) best model checkpoints
        model.save_pretrained(last_dir)
        tok.save_pretrained(last_dir)
        current_metric = val_loss if args.metric.lower() == "loss" else rouge["rougeLsum"]
        better = (best_metric is None) or \
                 ((metric_mode == "min" and current_metric < (best_metric - args.min_delta)) or
                  (metric_mode == "max" and current_metric > (best_metric + args.min_delta)))
        if better:
            best_metric = current_metric
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            print(f"[save] New best ({args.metric}={best_metric:.4f}) -> {best_dir}")

        # Early stopping check
        if es.step(current_metric):
            print(f"[early-stop] Stop at epoch {ep} (best {args.metric}={es.best:.4f})")
            break

    # Plot learning rate curve
    plot_lr_curve(lr_history, str(Path(args.save_dir) / "plots" / "lr_curve.png"))

    # ---- Demo: generate from the first example in dataset ----
    demo = full_ds[0]
    with torch.no_grad():
        enc = {
            "input_ids": demo["input_ids"].unsqueeze(0).to(device),
            "attention_mask": demo["attention_mask"].unsqueeze(0).to(device)
        }
        gen = generate_with_strategy(model, tok, enc, args.decode, args)
    print("[demo]", tok.decode(gen[0], skip_special_tokens=True))
    print(f"[done] Best checkpoint: {best_dir} | Last checkpoint: {last_dir}")

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser()
    # data/model
    p.add_argument("--dataset", type=str, default="TanveerAman/AMI-Corpus-Text-Summarization",
                   help="HF dataset name to materialize into src/tgt JSONL if needed")
    p.add_argument("--data_jsonl", type=str, default="./data/ami_pairs.jsonl",
                   help="Path to src/tgt JSONL file for training/validation")
    p.add_argument("--model", type=str, default="facebook/bart-base",
                   help="Pretrained model name or local path")
    p.add_argument("--save_dir", type=str, default="./checkpoints/bart-base",
                   help="Directory to save checkpoints: best/ and last/")

    # training
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max_src", type=int, default=1024, help="Max source token length")
    p.add_argument("--max_tgt", type=int, default=256, help="Max target token length")
    p.add_argument("--fp16", action="store_true", help="Use mixed precision (AMP)")
    p.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio")
    p.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing factor")
    p.add_argument("--dropout", type=float, default=None, help="Override model dropout if set")
    p.add_argument("--attn_dropout", type=float, default=None, help="Override attention dropout if set")

    # decoding
    p.add_argument("--decode", type=str, default="beam", choices=["beam", "diverse_beam", "nucleus"],
                   help="Decoding strategy used for validation/demo generation")
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--num_beam_groups", type=int, default=4)
    p.add_argument("--diversity_penalty", type=float, default=0.3)
    p.add_argument("--length_penalty", type=float, default=1.2)
    p.add_argument("--no_repeat_ngram", type=int, default=4)
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--min_len_ratio", type=float, default=0.4, help="Min length as ratio of max_tgt")
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.9)

    # early stopping & metric
    p.add_argument("--metric", type=str, default="rougeL", choices=["loss", "rougeL"],
                   help="Which metric defines 'best' model")
    p.add_argument("--patience", type=int, default=2, help="Early stopping patience")
    p.add_argument("--min_delta", type=float, default=0.002, help="Minimum improvement to reset patience")

    # data materialization
    p.add_argument("--force_rewrite", action="store_true",
                   help="Regenerate JSONL from HF dataset even if file exists")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
