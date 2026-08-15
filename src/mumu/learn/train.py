"""Training entry point. Designed to run unmodified on a Kaggle GPU.

    python -m mumu.learn.train --synthetic --epochs 5 --out /kaggle/working/duration.pt
    python -m mumu.learn.train --data /kaggle/input/asl-durations/train.jsonl --epochs 40

No local GPU is assumed. Device selection is automatic and every default runs
acceptably on CPU, so the loop can be smoke-tested locally before it consumes a
Kaggle session.

Two habits worth keeping:

* Always run the ``--beta 0`` control. If mean predicted duration collapses when
  the synchronisation term is switched on, the loss has found a degenerate
  optimum. It is the most valuable diagnostic here.
* Read the diagnostics, not the loss. A falling sync loss with a rising mean lag
  means the tolerance ran away, and the loss alone will not show it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from .contract import CheckpointContract, save_checkpoint
from .dataset import DurationDataset, build_vocab, collate, synthesise
from .losses import SyncLossConfig, total_loss
from .model import DurationHead

__all__ = ["train", "build_arg_parser"]


def _device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_epoch(
    model: DurationHead,
    loader: DataLoader,
    config: SyncLossConfig,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    totals: dict[str, float] = {}
    batches = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(training):
            durations = model(batch["gloss_ids"])
            loss, diagnostics = total_loss(
                durations=durations,
                target_durations=batch["durations"],
                available_at=batch["available_at"],
                mask=batch["mask"],
                config=config,
            )

        if training:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        mask_sum = batch["mask"].sum().clamp(min=1.0)
        diagnostics["duration_mean"] = (durations * batch["mask"]).sum() / mask_sum
        for key, value in diagnostics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        batches += 1

    return {k: v / max(batches, 1) for k, v in totals.items()}


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    device = _device(args.device)
    print(f"device: {device}")

    if args.synthetic:
        examples = synthesise(count=args.synthetic_count, seed=args.seed)
        trained_on = f"synthetic smoke test (n={args.synthetic_count}, seed={args.seed})"
        print(
            "WARNING: training on synthetic data. This validates the loop only. "
            "The resulting checkpoint says nothing about sign language."
        )
        vocab = build_vocab(examples)
        dataset = DurationDataset(examples, vocab)
    else:
        dataset = DurationDataset.from_jsonl(args.data)
        vocab = dataset.vocab
        trained_on = str(args.data)

    print(f"examples: {len(dataset)}   vocab: {len(vocab)}")

    val_size = max(1, int(len(dataset) * args.val_fraction))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate)

    model = DurationHead(
        vocab_size=len(vocab) + 1,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
    ).to(device)

    config = SyncLossConfig(
        tau_0=args.tau_0, gamma=args.gamma, alpha=args.alpha, beta=args.beta
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nloss weights: alpha={config.alpha} beta={config.beta}")
    if config.beta == 0:
        print("beta=0: this is the control run. Compare duration_mean against a beta>0 run.")

    print(
        f"\n{'epoch':>5} {'train':>9} {'val':>9} {'L_dur':>8} {'L_sync':>8} "
        f"{'lag':>7} {'tau':>6} {'queue':>6} {'d_mean':>7}\n"
    )

    best = float("inf")
    best_path = Path(args.out)
    history: list[dict[str, float]] = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        train_stats = _run_epoch(model, train_loader, config, device, optimizer)
        val_stats = _run_epoch(model, val_loader, config, device)
        scheduler.step()

        print(
            f"{epoch:5d} {train_stats['loss_total']:9.4f} {val_stats['loss_total']:9.4f} "
            f"{val_stats['loss_duration']:8.4f} {val_stats['loss_sync']:8.4f} "
            f"{val_stats['lag_mean']:6.2f}s {val_stats['tau_mean']:5.2f}s "
            f"{val_stats['queue_mean']:6.2f} {val_stats['duration_mean']:6.3f}s"
        )
        history.append({"epoch": epoch, **{f"val_{k}": v for k, v in val_stats.items()}})

        if val_stats["loss_total"] < best:
            best = val_stats["loss_total"]
            save_checkpoint(
                best_path,
                model,
                CheckpointContract(
                    vocab=vocab,
                    embed_dim=args.embed_dim,
                    hidden_dim=args.hidden_dim,
                    num_layers=args.num_layers,
                    dropout=args.dropout,
                    trained_on=trained_on,
                    notes=args.notes,
                ),
                metrics={"best_val_loss": best, "epoch": epoch, **val_stats},
            )

    elapsed = time.time() - started
    print(f"\nbest val loss {best:.4f}   {elapsed:.1f}s   checkpoint: {best_path}")

    history_path = best_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"history: {history_path}")

    final = history[-1]
    if final["val_duration_mean"] < 0.2:
        print(
            "\nWARNING: mean predicted duration has collapsed towards the floor. "
            "This is the degenerate optimum: the sync term is being minimised "
            "by predicting near-instant signs. Lower beta, raise alpha, and "
            "compare against a --beta 0 run."
        )
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the sign duration head.")

    data = p.add_argument_group("data")
    data.add_argument("--data", help="training JSONL; see mumu.learn.dataset for the schema")
    data.add_argument("--synthetic", action="store_true", help="smoke test on generated data")
    data.add_argument("--synthetic-count", type=int, default=2000)
    data.add_argument("--val-fraction", type=float, default=0.15)

    model = p.add_argument_group("model")
    model.add_argument("--embed-dim", type=int, default=64)
    model.add_argument("--hidden-dim", type=int, default=128)
    model.add_argument("--num-layers", type=int, default=2)
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument(
        "--bidirectional",
        action="store_true",
        help="see the whole segment; valid when segments are translated before emission",
    )

    loss = p.add_argument_group("loss")
    loss.add_argument("--alpha", type=float, default=0.3, help="duration weight")
    loss.add_argument("--beta", type=float, default=0.5, help="sync weight; 0 = control run")
    loss.add_argument("--tau-0", dest="tau_0", type=float, default=2.0)
    loss.add_argument("--gamma", type=float, default=0.3)

    opt = p.add_argument_group("optimisation")
    opt.add_argument("--epochs", type=int, default=20)
    opt.add_argument("--batch-size", type=int, default=32)
    opt.add_argument("--lr", type=float, default=3e-4)
    opt.add_argument("--weight-decay", type=float, default=0.01)
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    p.add_argument("--out", default="checkpoints/duration.pt")
    p.add_argument("--notes", default="", help="recorded in the checkpoint contract")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.synthetic and not args.data:
        print("give --data PATH, or --synthetic to smoke-test the loop")
        return 2
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
