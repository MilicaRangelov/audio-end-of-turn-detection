#!/usr/bin/env python
"""Train the end-of-turn model, gated.

Gate A  --gate A   Overfit ~100 windows with everything unfrozen. Tests only
                   that tensors, labels and the optimiser are wired correctly.
                   PASS: training accuracy reaches ~100%. If it cannot, the
                   labels are misaligned with the audio - fix that first.

Gate B  --gate B   Encoder frozen, only the linear head trains. Fast, and the
                   most informative run of the project: it measures how much
                   end-of-turn information the pretrained ASR encoder already
                   carries. PASS: validation clearly above chance per language.
                   If it is near chance, the thesis premise is wrong.

Gate C  --gate C   Full fine-tuning, lower learning rate on the encoder.
                   PASS: beats Gate B on validation.

Usage:
    python scripts/train.py --gate A --train data/cache/train-s
    python scripts/train.py --gate B --train data/cache/train-s --val data/cache/val
    python scripts/train.py --gate C --train data/cache/train-s --val data/cache/val --epochs 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.augment import random_noise_gate, random_tail_swap  # noqa: E402
from eot.dataset import open_datasets  # noqa: E402
from eot.losses import training_loss  # noqa: E402
from eot.metrics import HEADER, evaluate  # noqa: E402
from eot.model import EotModel  # noqa: E402

WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"

GATE_DEFAULTS = {
    #        epochs  limit  freeze  head_lr  enc_lr
    "A": dict(epochs=40, limit=100, freeze=False, head_lr=1e-3, encoder_lr=1e-4),
    "B": dict(epochs=3, limit=None, freeze=True, head_lr=1e-3, encoder_lr=0.0),
    "C": dict(epochs=5, limit=None, freeze=False, head_lr=1e-4, encoder_lr=1e-5),
}


def run_eval(model, loader, dataset, device, amp_dtype) -> tuple[dict, float]:
    model.eval()
    logits, labels, rows = [], [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        for mel, y, r in loader:
            logits.append(model(mel.to(device, non_blocking=True)).float().cpu())
            labels.append(y)
            rows.append(r)
    logits = torch.cat(logits).numpy()
    labels = torch.cat(labels).numpy().astype(bool)
    rows = torch.cat(rows).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    # Always plain BCE, whatever --loss trains with, so val loss stays comparable across runs.
    loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels.astype(np.float32))))
    groups = {"language": dataset.column("language")[rows]}
    if len(getattr(dataset, "caches", [])) > 1:
        groups["corpus"] = dataset.column("corpus")[rows]
    result = evaluate(labels, probs, groups=groups)
    return result, loss


def print_result(result, title: str) -> None:
    print(f"\n{title}")
    print(HEADER)
    print("-" * len(HEADER))
    print(result.row("ALL"))
    for key, res in sorted(result.groups.items()):
        print(res.row(key.split("=", 1)[1]))
    print(f"threshold@5%FN {result.threshold_at_5_fn:.3f}   AUC-ROC {result.auc_roc:.4f}   ECE {result.ece:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", choices=list(GATE_DEFAULTS), required=True)
    parser.add_argument("--train", required=True, nargs="+", metavar="CACHE",
                        help="one or more training cache dirs")
    parser.add_argument("--val", default=None, nargs="+", metavar="CACHE",
                        help="one or more validation cache dirs")
    parser.add_argument("--mix", type=float, nargs="+", metavar="SHARE", default=None,
                        help="target batch share per training cache, e.g. --mix 0.6 0.4. "
                             "Without it each corpus contributes in proportion to its size, "
                             "so a small corpus barely affects the gradient.")
    parser.add_argument("--epoch-size", type=int, default=None,
                        help="samples drawn per epoch when --mix is used "
                             "(default: total rows across caches)")
    parser.add_argument("--out", default=None, help="run dir (default runs/gate-<X>-<timestamp>)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, help="use only the first N training rows")
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select", choices=["auc_pr", "fp_at_5_fn", "val_loss"],
                        default="fp_at_5_fn",
                        help="which validation metric picks best.pt. FP at 5 pct FN is the "
                             "deployment operating point and is the default; AUC-PR "
                             "averages over all thresholds and can disagree with it.")
    parser.add_argument("--select-groups", nargs="+", default=None, metavar="GROUP",
                        help="pick best.pt by the MEAN of the --select metric over these validation groups "
                             "(names as in val_by_language, e.g. ami-dev et-val2) instead of over all "
                             "validation windows pooled, where the 46k Scicom val windows dominate")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="also keep epoch-NN.pt for every epoch")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recompute encoder activations in backward: same maths, less GPU memory, slower")
    parser.add_argument("--gate-p", type=float, default=0.0,
                        help="share of training windows given a simulated noise-suppression gate "
                             "(eot.augment). Without it the model calls ~90%% of pauses 'end' on "
                             "gated audio (Scicom val, 20 dB gate: AUC 0.932 -> 0.677)")
    parser.add_argument("--gate-gap", type=float, nargs=2, default=[0.5, 1.0], metavar=("LO", "HI"),
                        help="gate depth range below the loudest frame, normalised units (0.5 = 20 dB, 1.0 = 40 dB)")
    parser.add_argument("--tail-swap-p", type=float, default=0.0,
                        help="share of training windows whose last 200 ms are swapped with the tail of another "
                             "random window of the batch (any label; eot.augment.random_tail_swap). Removes the "
                             "'quiet tail = end' shortcut measured by scripts/tail_shortcut.py")
    parser.add_argument("--loss", choices=["bce", "wbce", "pauc"], default="bce",
                        help="training loss (eot.losses): bce = plain; wbce = pauses weighted by --pause-weight; "
                             "pauc = BCE + --pauc-weight x pairwise hinge between the hardest --pauc-frac of ends "
                             "and all pauses in the batch (targets FP@5%%FN)")
    parser.add_argument("--pause-weight", type=float, default=2.0, help="wbce: weight of pause windows (ends = 1)")
    parser.add_argument("--pauc-weight", type=float, default=1.0, help="pauc: weight of the pairwise term")
    parser.add_argument("--pauc-frac", type=float, default=0.2,
                        help="pauc: share of the lowest-scoring ends per batch used in the pairs")
    parser.add_argument("--pauc-margin", type=float, default=1.0, help="pauc: hinge margin in logits")
    parser.add_argument("--whisper", default=str(WHISPER))
    args = parser.parse_args()

    cfg = dict(GATE_DEFAULTS[args.gate])
    for k in ("epochs", "limit", "head_lr", "encoder_lr"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None if args.no_amp or device.type != "cuda" else torch.bfloat16
    out = Path(args.out) if args.out else REPO_ROOT / "runs" / f"gate-{args.gate}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    train_ds = open_datasets(args.train)
    weights = train_ds.mixture_weights(args.mix)

    if cfg["limit"]:
        # Gate A only: a small fixed slice, so sampling and mixing do not apply.
        from torch.utils.data import Subset

        train_loader = DataLoader(Subset(train_ds, range(min(cfg["limit"], len(train_ds)))),
                                  batch_size=args.batch, shuffle=True, pin_memory=True)
    elif weights is not None:
        epoch_size = args.epoch_size or len(train_ds)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), num_samples=epoch_size, replacement=True
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                  drop_last=False, pin_memory=True)

    val_ds = val_loader = None
    if args.val:
        val_ds = open_datasets(args.val)
        val_loader = DataLoader(val_ds, batch_size=args.batch * 2, shuffle=False, pin_memory=True)

    model = EotModel(args.whisper, freeze_encoder=cfg["freeze"]).to(device)
    if args.grad_checkpoint:
        model.encoder.gradient_checkpointing_enable()
        print("gradient checkpointing: on (encoder)")
    optimiser = torch.optim.AdamW(model.parameter_groups(cfg["head_lr"], cfg["encoder_lr"]), weight_decay=0.01)
    steps = cfg["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=[g["lr"] for g in optimiser.param_groups], total_steps=max(steps, 1), pct_start=0.1
    )

    gate_gen = torch.Generator().manual_seed(args.seed)
    print(f"gate {args.gate}: {cfg}")
    if args.loss == "wbce":
        print(f"loss: weighted BCE, pause weight {args.pause_weight:g}")
    elif args.loss == "pauc":
        print(f"loss: BCE + {args.pauc_weight:g} x pAUC hinge (hardest {args.pauc_frac:.0%} of ends, "
              f"margin {args.pauc_margin:g})")
    if args.tail_swap_p:
        print(f"augmentation: tail swap on {args.tail_swap_p:.0%} of training windows (last 200 ms)")
    if args.gate_p:
        print(f"augmentation: noise gate on {args.gate_p:.0%} of training windows, "
              f"depth {args.gate_gap[0]:g}-{args.gate_gap[1]:g}")
    print(f"train: {train_ds.describe()}")
    if args.mix:
        print(f"  mixed to shares {list(args.mix)} over {len(train_loader) * args.batch:,} "
              f"samples per epoch (with replacement)")
    if val_ds is not None:
        print(f"val:   {val_ds.describe()}")
    print(f"train rows {len(train_ds):,}  val rows {len(val_ds) if val_ds else 0:,}  "
          f"trainable params {model.trainable_parameters():,}  device {device}  amp {amp_dtype}")
    print(f"run dir {out}\n")

    history = []
    best_key, best_val = None, -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        if cfg["freeze"]:
            model.encoder.eval()
        t0 = time.time()
        total_loss = total_correct = total_n = 0
        for mel, y, _ in train_loader:
            mel = mel.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if args.tail_swap_p:  # before the gate: a swapped tail can then be gated like real audio
                mel = random_tail_swap(mel, args.tail_swap_p, generator=gate_gen)
            if args.gate_p:
                mel = random_noise_gate(mel, args.gate_p, *args.gate_gap, generator=gate_gen)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(mel)
            loss = training_loss(logits.float(), y, args.loss, pause_weight=args.pause_weight,
                                 pauc_weight=args.pauc_weight, pauc_frac=args.pauc_frac,
                                 pauc_margin=args.pauc_margin)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            total_loss += loss.item() * y.numel()
            total_correct += ((logits.float() >= 0) == (y >= 0.5)).sum().item()
            total_n += y.numel()

        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_n,
            "train_acc": total_correct / total_n,
            "seconds": time.time() - t0,
        }
        line = f"epoch {epoch:>3}  loss {record['train_loss']:.4f}  acc {record['train_acc'] * 100:6.2f}%  {record['seconds']:.0f}s"
        if device.type == "cuda":
            record["peak_gpu_gb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 3
            line += f"  peak GPU {record['peak_gpu_gb']:.1f} GB"

        if val_loader is not None:
            result, val_loss = run_eval(model, val_loader, val_ds, device, amp_dtype)
            record.update(val_loss=val_loss, val_acc=result.accuracy, val_auc_pr=result.auc_pr,
                          val_fp_at_5_fn=result.fp_at_5_fn,
                          val_by_language={k.split("=", 1)[1]: {"acc": v.accuracy, "auc_pr": v.auc_pr, "fp_at_5_fn": v.fp_at_5_fn}
                                           for k, v in result.groups.items()})
            line += f"  | val loss {val_loss:.4f}  acc {result.accuracy * 100:6.2f}%  AUC-PR {result.auc_pr:.4f}  FP@5FN {result.fp_at_5_fn * 100:.2f}%"
            # Higher is better for auc_pr; lower is better for the other two, so negate.
            if args.select_groups:
                if args.select == "val_loss":
                    raise SystemExit("--select-groups works with --select auc_pr or fp_at_5_fn only")
                by_name = {k.split("=", 1)[1]: v for k, v in result.groups.items()}
                missing = [g for g in args.select_groups if g not in by_name]
                if missing:
                    raise SystemExit(f"--select-groups: no validation group {missing}; have {sorted(by_name)}")
                values = [getattr(by_name[g], args.select) for g in args.select_groups]
                mean = float(np.mean(values))
                score = mean if args.select == "auc_pr" else -mean
                record["select_score"] = mean
                line += f"  | select {args.select} mean({' '.join(args.select_groups)}) {mean * 100:.2f}%"
            elif args.select == "auc_pr":
                score = result.auc_pr
            elif args.select == "fp_at_5_fn":
                score = -result.fp_at_5_fn
            else:
                score = -val_loss
            if args.save_every_epoch:
                torch.save({"model": model.state_dict(), "config": cfg, "whisper": Path(args.whisper).name, "epoch": epoch},
                           out / f"epoch-{epoch:02d}.pt")
            if score > best_val:
                best_val, best_key = score, epoch
                torch.save({"model": model.state_dict(), "config": cfg, "whisper": Path(args.whisper).name, "epoch": epoch}, out / "best.pt")
                print_result(result, f"validation after epoch {epoch} (new best)")
        print(line, flush=True)
        history.append(record)

    torch.save({"model": model.state_dict(), "config": cfg, "whisper": Path(args.whisper).name, "epoch": cfg["epochs"]}, out / "last.pt")
    (out / "history.json").write_text(json.dumps({"gate": args.gate, "config": cfg, "args": vars(args), "history": history}, indent=2), encoding="utf-8")

    final_train_acc = history[-1]["train_acc"]
    print("\n" + "=" * 60)
    if args.gate == "A":
        ok = final_train_acc >= 0.99
        print(f"GATE A {'PASS' if ok else 'FAIL'}: final training accuracy {final_train_acc * 100:.1f}% "
              f"({'>=' if ok else '<'} 99%)")
        if not ok:
            print("  -> labels or tensors are misaligned; do not proceed to Gate B.")
    elif val_loader is not None:
        # `best_val` is the selection score, which is negated for the
        # lower-is-better metrics, so report the metric's own value.
        shown = best_val if args.select == "auc_pr" else -best_val
        note = {"auc_pr": "chance = ~0.5", "fp_at_5_fn": "lower is better",
                "val_loss": "lower is better"}[args.select]
        if args.select_groups:
            note += f"; mean over {' '.join(args.select_groups)}"
        print(f"GATE {args.gate}: best validation {args.select} {shown:.4f} "
              f"at epoch {best_key}  ({note})")
    print(f"artifacts: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
