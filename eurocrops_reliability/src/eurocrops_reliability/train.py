"""Train the supervised-transfer Transformer baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from eurocrops_reliability.data import (
    PackedEuroCropsDataset,
    collate_variable_length,
    make_class_mapping,
)
from eurocrops_reliability.metrics import (
    apply_prior_adjustment,
    classification_metrics,
    fit_prior_adjustment,
    fit_temperature,
)
from eurocrops_reliability.model import SmallTemporalTransformer
from eurocrops_reliability.splits import class_id, load_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(
    packed_root: Path,
    files: Sequence[str],
    mapping: dict[int, int],
    batch_size: int,
    workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = PackedEuroCropsDataset(packed_root, files, mapping)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        collate_fn=collate_variable_length,
    )


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, Any]:
    return {
        "data": batch["data"].to(device, non_blocking=True),  # type: ignore[union-attr]
        "dates": batch["dates"].to(device, non_blocking=True),  # type: ignore[union-attr]
        "ndvi": batch["ndvi"].to(device, non_blocking=True),  # type: ignore[union-attr]
        "padding_mask": batch["padding_mask"].to(device, non_blocking=True),  # type: ignore[union-attr]
        "targets": batch["targets"].to(device, non_blocking=True),  # type: ignore[union-attr]
        "filenames": batch["filenames"],
    }


def train_epoch(
    model: SmallTemporalTransformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(batch["data"], batch["dates"], batch["padding_mask"])
        loss = criterion(logits, batch["targets"])
        loss.backward()
        optimizer.step()
        count = len(batch["targets"])
        total_loss += float(loss.detach()) * count
        total_samples += count
    return total_loss / max(total_samples, 1)


class BalancedSoftmaxLoss(nn.Module):
    """Balanced Softmax for long-tailed training distributions."""

    def __init__(self, counts: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("log_counts", counts.to(torch.float32).log())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.log_counts, targets)


class FocalCrossEntropyLoss(nn.Module):
    """Multi-class focal loss without an additional class-frequency factor."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"focal gamma must be non-negative, got {gamma}")
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=1)
        target_log_probabilities = log_probabilities.gather(
            1, targets.unsqueeze(1)
        ).squeeze(1)
        target_probabilities = target_log_probabilities.exp()
        return (
            -(1.0 - target_probabilities).pow(self.gamma)
            * target_log_probabilities
        ).mean()


class DirichletPriorAugmentedLoss(nn.Module):
    """Apply symmetric Dirichlet prior augmentation to one training batch."""

    def __init__(
        self,
        base_loss: nn.Module,
        num_classes: int,
        alpha: float,
        tau: float,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"DirPA requires at least two classes, got {num_classes}")
        if alpha <= 0:
            raise ValueError(f"DirPA alpha must be positive, got {alpha}")
        if tau <= 0:
            raise ValueError(f"DirPA tau must be positive, got {tau}")
        self.base_loss = base_loss
        self.num_classes = num_classes
        self.alpha = float(alpha)
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError(
                "DirPA logits must have shape (batch, num_classes), got "
                f"{tuple(logits.shape)}"
            )
        concentration = logits.new_full((self.num_classes,), self.alpha)
        pseudo_prior = torch.distributions.Dirichlet(concentration).sample()
        log_prior = pseudo_prior.clamp_min(torch.finfo(logits.dtype).tiny).log()
        return self.base_loss(logits + self.tau * log_prior, targets)


def normalized_class_prototypes(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average and L2-normalize one embedding prototype per target class."""
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {tuple(embeddings.shape)}")
    if targets.ndim != 1 or len(targets) != len(embeddings):
        raise ValueError("targets must be a 1-D tensor aligned with embeddings")
    sums = embeddings.new_zeros((num_classes, embeddings.shape[1]))
    counts = torch.zeros(num_classes, dtype=torch.long, device=embeddings.device)
    sums.index_add_(0, targets, embeddings)
    counts.index_add_(0, targets, torch.ones_like(targets, dtype=torch.long))
    if torch.any(counts == 0):
        missing = torch.where(counts == 0)[0].tolist()
        raise ValueError(f"Cannot initialize prototypes for missing classes {missing}")
    prototypes = sums / counts.to(embeddings.dtype).unsqueeze(1)
    norms = prototypes.norm(dim=1)
    if torch.any(norms == 0):
        invalid = torch.where(norms == 0)[0].tolist()
        raise ValueError(f"Zero-norm class prototypes at indices {invalid}")
    return F.normalize(prototypes, dim=1), counts


@torch.inference_mode()
def initialize_classifier_from_target_prototypes(
    model: SmallTemporalTransformer,
    loader: DataLoader,
    device: torch.device,
) -> list[int]:
    """Initialize the reset target head from source-encoder target prototypes."""
    model.eval()
    embedding_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        _, embeddings = model(batch["data"], batch["dates"], batch["padding_mask"])
        embedding_parts.append(embeddings)
        target_parts.append(batch["targets"])
    prototypes, counts = normalized_class_prototypes(
        torch.cat(embedding_parts),
        torch.cat(target_parts),
        model.num_classes,
    )
    reference_norm = model.classifier.weight.norm(dim=1).mean().clamp_min(1e-8)
    model.classifier.weight.copy_(prototypes * reference_norm)
    if model.classifier.bias is not None:
        model.classifier.bias.zero_()
    return counts.cpu().tolist()


def make_classification_loss(
    loss_name: str,
    files: Sequence[str],
    mapping: dict[int, int],
    device: torch.device,
    effective_number_beta: float = 0.9999,
    focal_gamma: float = 2.0,
    dirpa_alpha: float | None = None,
    dirpa_tau: float | None = None,
) -> tuple[nn.Module, list[int], list[float] | None]:
    """Build the target loss and return auditable class-count metadata."""
    counts = torch.zeros(len(mapping), dtype=torch.long)
    for filename in files:
        counts[mapping[class_id(filename)]] += 1
    if torch.any(counts == 0):
        missing = torch.where(counts == 0)[0].tolist()
        raise ValueError(f"Target training split has no samples for class indices {missing}")

    if loss_name == "cross_entropy":
        weights = None
        criterion: nn.Module = nn.CrossEntropyLoss()
    elif loss_name == "inverse_sqrt":
        weights = counts.to(torch.float32).rsqrt()
        weights /= weights.mean()
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    elif loss_name == "effective_number":
        if not 0 <= effective_number_beta < 1:
            raise ValueError(
                "effective-number beta must be in [0, 1), "
                f"got {effective_number_beta}"
            )
        float_counts = counts.to(torch.float32)
        weights = (1.0 - effective_number_beta) / (
            1.0 - torch.pow(effective_number_beta, float_counts)
        )
        weights /= weights.mean()
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    elif loss_name == "balanced_softmax":
        weights = None
        criterion = BalancedSoftmaxLoss(counts.to(device))
    elif loss_name == "focal":
        weights = None
        criterion = FocalCrossEntropyLoss(focal_gamma).to(device)
    else:
        raise ValueError(f"Unsupported classification loss: {loss_name}")

    if (dirpa_alpha is None) != (dirpa_tau is None):
        raise ValueError("DirPA alpha and tau must be provided together")
    if dirpa_alpha is not None and dirpa_tau is not None:
        criterion = DirichletPriorAugmentedLoss(
            criterion,
            len(mapping),
            dirpa_alpha,
            dirpa_tau,
        ).to(device)

    return (
        criterion,
        counts.tolist(),
        weights.tolist() if weights is not None else None,
    )


@torch.inference_mode()
def predict(
    model: SmallTemporalTransformer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    logits_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    peak_day_parts: list[np.ndarray] = []
    filenames: list[str] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        logits, _ = model(batch["data"], batch["dates"], batch["padding_mask"])
        masked_ndvi = batch["ndvi"].masked_fill(batch["padding_mask"], float("-inf"))
        peak_indices = masked_ndvi.argmax(dim=1, keepdim=True)
        peak_days = batch["dates"].gather(1, peak_indices).squeeze(1)
        logits_parts.append(logits.cpu().numpy())
        target_parts.append(batch["targets"].cpu().numpy())
        peak_day_parts.append(peak_days.cpu().numpy())
        filenames.extend(batch["filenames"])
    return {
        "logits": np.concatenate(logits_parts),
        "targets": np.concatenate(target_parts),
        "peak_days": np.concatenate(peak_day_parts),
        "filenames": filenames,
    }


def fit_stage(
    stage_name: str,
    model: SmallTemporalTransformer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    patience: int,
    weight_decay: float,
    criterion: nn.Module | None = None,
    min_epochs: int = 0,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float]]]:
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if patience <= 0:
        raise ValueError(f"patience must be positive, got {patience}")
    if not 0 <= min_epochs <= epochs:
        raise ValueError(
            f"min_epochs must be in [0, epochs], got {min_epochs} for {epochs} epochs"
        )
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        validation = predict(model, validation_loader, device)
        metrics = classification_metrics(validation["logits"], validation["targets"])
        record = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            **metrics,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"{stage_name} epoch={epoch} loss={train_loss:.5f} "
            f"val_macro_f1={metrics['macro_f1']:.5f} val_ece={metrics['ece']:.5f}",
            flush=True,
        )
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch >= min_epochs and stale_epochs >= patience:
            print(f"{stage_name} early stopping at epoch {epoch}.", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"{stage_name} produced no checkpoint")
    model.load_state_dict(best_state)
    return best_state, history


def save_predictions(path: Path, predictions: dict[str, object]) -> None:
    np.savez_compressed(
        path,
        logits=predictions["logits"],
        targets=predictions["targets"],
        peak_days=predictions["peak_days"],
        filenames=np.asarray(predictions["filenames"], dtype=str),
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.seed)
    device = torch.device(args.device)

    source = load_split(args.source_split)
    target = load_split(args.target_split)
    required_source = {"train", "val"}
    required_target = {"train", "val", "test"}
    if not required_source <= set(source):
        raise ValueError(f"Source split must include {sorted(required_source)}")
    if not required_target <= set(target):
        raise ValueError(f"Target split must include {sorted(required_target)}")

    source_mapping = make_class_mapping(source["train"] + source["val"])
    target_mapping = make_class_mapping(target["train"] + target["val"] + target["test"])
    model = SmallTemporalTransformer(num_classes=len(source_mapping)).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.source_checkpoint is None:
        source_train = make_loader(
            args.packed_root,
            source["train"],
            source_mapping,
            args.batch_size,
            args.workers,
            True,
        )
        source_val = make_loader(
            args.packed_root,
            source["val"],
            source_mapping,
            args.eval_batch_size,
            args.workers,
            False,
        )
        source_state, source_history = fit_stage(
            "source",
            model,
            source_train,
            source_val,
            device,
            args.source_epochs,
            args.source_lr,
            args.source_patience,
            args.weight_decay,
        )
        torch.save(source_state, args.output_dir / "source_best.pt")
    else:
        source_state = torch.load(
            args.source_checkpoint,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(source_state, strict=True)
        source_history = []

    model.reset_classifier(len(target_mapping))
    target_train = make_loader(
        args.packed_root, target["train"], target_mapping, args.batch_size, args.workers, True
    )
    target_val = make_loader(
        args.packed_root, target["val"], target_mapping, args.eval_batch_size, args.workers, False
    )
    target_test = make_loader(
        args.packed_root, target["test"], target_mapping, args.eval_batch_size, args.workers, False
    )
    target_head_init_counts: list[int] | None = None
    if args.target_head_init == "prototype":
        target_head_init_counts = initialize_classifier_from_target_prototypes(
            model,
            target_train,
            device,
        )
    target_criterion, target_class_counts, target_class_weights = make_classification_loss(
        args.target_loss,
        target["train"],
        target_mapping,
        device,
        effective_number_beta=args.effective_number_beta,
        focal_gamma=args.focal_gamma,
        dirpa_alpha=args.dirpa_alpha,
        dirpa_tau=args.dirpa_tau,
    )
    target_state, target_history = fit_stage(
        "target",
        model,
        target_train,
        target_val,
        device,
        args.target_epochs,
        args.target_lr,
        args.target_patience,
        args.weight_decay,
        target_criterion,
        args.target_min_epochs,
    )
    torch.save(target_state, args.output_dir / "target_best.pt")

    validation = predict(model, target_val, device)
    test = predict(model, target_test, device)
    temperature = fit_temperature(validation["logits"], validation["targets"])
    uncalibrated = classification_metrics(test["logits"], test["targets"])
    calibrated = classification_metrics(test["logits"] / temperature, test["targets"])
    prior_adjustment_strength: float | None = None
    prior_adjustment_temperature: float | None = None
    prior_adjusted_uncalibrated: dict[str, float] | None = None
    prior_adjusted_calibrated: dict[str, float] | None = None
    if args.prior_adjustment == "validation_nll":
        if args.prior_adjustment_max < 0:
            raise ValueError("prior_adjustment_max must be non-negative")
        if args.prior_adjustment_steps < 1:
            raise ValueError("prior_adjustment_steps must be positive")
        strengths = np.linspace(
            0.0,
            args.prior_adjustment_max,
            args.prior_adjustment_steps,
        )
        prior_adjustment_strength, prior_adjustment_temperature = fit_prior_adjustment(
            validation["logits"],
            validation["targets"],
            np.asarray(target_class_counts),
            strengths,
        )
        prior_adjusted_test_logits = apply_prior_adjustment(
            test["logits"],
            np.asarray(target_class_counts),
            prior_adjustment_strength,
        )
        prior_adjusted_uncalibrated = classification_metrics(
            prior_adjusted_test_logits,
            test["targets"],
        )
        prior_adjusted_calibrated = classification_metrics(
            prior_adjusted_test_logits / prior_adjustment_temperature,
            test["targets"],
        )
    save_predictions(args.output_dir / "validation_predictions.npz", validation)
    save_predictions(args.output_dir / "test_predictions.npz", test)

    result: dict[str, object] = {
        "seed": args.seed,
        "device": str(device),
        "source_checkpoint": (
            str(args.source_checkpoint) if args.source_checkpoint is not None else None
        ),
        "source_classes": len(source_mapping),
        "target_classes": len(target_mapping),
        "target_train_samples": len(target["train"]),
        "target_val_samples": len(target["val"]),
        "target_test_samples": len(target["test"]),
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "workers": args.workers,
        "target_loss": args.target_loss,
        "target_head_init": args.target_head_init,
        "target_head_init_counts": target_head_init_counts,
        "target_epochs": args.target_epochs,
        "target_min_epochs": args.target_min_epochs,
        "target_patience": args.target_patience,
        "effective_number_beta": args.effective_number_beta,
        "focal_gamma": args.focal_gamma,
        "dirpa_enabled": args.dirpa_alpha is not None,
        "dirpa_alpha": args.dirpa_alpha,
        "dirpa_tau": args.dirpa_tau,
        "target_class_counts": target_class_counts,
        "target_class_weights": target_class_weights,
        "temperature": temperature,
        "test_uncalibrated": uncalibrated,
        "test_calibrated": calibrated,
        "prior_adjustment": args.prior_adjustment,
        "prior_adjustment_max": args.prior_adjustment_max,
        "prior_adjustment_steps": args.prior_adjustment_steps,
        "prior_adjustment_strength": prior_adjustment_strength,
        "prior_adjustment_temperature": prior_adjustment_temperature,
        "test_prior_adjusted_uncalibrated": prior_adjusted_uncalibrated,
        "test_prior_adjusted_calibrated": prior_adjusted_calibrated,
        "source_history": source_history,
        "target_history": target_history,
        "source_class_mapping": {str(key): value for key, value in source_mapping.items()},
        "target_class_mapping": {str(key): value for key, value in target_mapping.items()},
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help="Reuse a previously trained source checkpoint instead of pretraining again.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source-epochs", type=int, default=150)
    parser.add_argument("--target-epochs", type=int, default=300)
    parser.add_argument("--source-patience", type=int, default=15)
    parser.add_argument("--target-min-epochs", type=int, default=150)
    parser.add_argument("--target-patience", type=int, default=50)
    parser.add_argument("--source-lr", type=float, default=1e-5)
    parser.add_argument("--target-lr", type=float, default=1e-5)
    parser.add_argument(
        "--target-head-init",
        choices=("random", "prototype"),
        default="random",
        help=(
            "Initialize the reset target classifier randomly or from class means "
            "computed with the frozen source-pretrained encoder before fine-tuning."
        ),
    )
    parser.add_argument(
        "--target-loss",
        choices=(
            "cross_entropy",
            "inverse_sqrt",
            "effective_number",
            "balanced_softmax",
            "focal",
        ),
        default="cross_entropy",
        help="Loss used only for target-domain fine-tuning.",
    )
    parser.add_argument("--effective-number-beta", type=float, default=0.9999)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--dirpa-alpha",
        type=float,
        help=(
            "Enable symmetric Dirichlet Prior Augmentation with this positive "
            "concentration; --dirpa-tau is then also required."
        ),
    )
    parser.add_argument(
        "--dirpa-tau",
        type=float,
        help=(
            "Positive multiplier for the sampled DirPA log-prior; "
            "--dirpa-alpha is then also required."
        ),
    )
    parser.add_argument(
        "--prior-adjustment",
        choices=("none", "validation_nll"),
        default="none",
        help=(
            "Optionally select a non-negative log training-prior correction and "
            "temperature using only validation negative log likelihood."
        ),
    )
    parser.add_argument("--prior-adjustment-max", type=float, default=3.0)
    parser.add_argument("--prior-adjustment-steps", type=int, default=61)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "temperature",
                    "test_uncalibrated",
                    "test_calibrated",
                    "prior_adjustment_strength",
                    "prior_adjustment_temperature",
                    "test_prior_adjusted_calibrated",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
