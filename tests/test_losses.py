"""Tests for the differentiable synchronisation loss.

Skipped locally when torch is absent. Run these on Kaggle before training: they
encode the four corrections that make the loss trainable, each of which fails
silently in the naive formulation.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mumu.learn.dataset import DurationExample, build_vocab, collate, synthesise  # noqa: E402
from mumu.learn.losses import (  # noqa: E402
    SyncLossConfig,
    duration_loss,
    emission_schedule,
    sync_loss,
    total_loss,
)
from mumu.learn.model import DurationHead  # noqa: E402


def tensor(values) -> "torch.Tensor":
    return torch.tensor(values, dtype=torch.float32)


class TestEmissionSchedule:
    def test_respects_causality(self) -> None:
        """A sign cannot finish before its content was spoken.

        A plain cumulative sum fails this outright.
        """
        durations = tensor([[0.5, 0.5, 0.5]])
        available = tensor([[10.0, 10.0, 10.0]])
        mask = torch.ones(1, 3)

        ends = emission_schedule(durations, available, mask)
        assert ends[0, 0].item() == pytest.approx(10.5)
        assert (ends >= available).all()

    def test_serial_articulation(self) -> None:
        durations = tensor([[1.0, 1.0, 1.0]])
        available = tensor([[0.0, 0.0, 0.0]])
        ends = emission_schedule(durations, available, torch.ones(1, 3))

        assert ends[0].tolist() == pytest.approx([1.0, 2.0, 3.0])

    def test_padding_does_not_advance_the_cursor(self) -> None:
        durations = tensor([[1.0, 1.0, 99.0]])
        available = tensor([[0.0, 0.0, 0.0]])
        mask = tensor([[1.0, 1.0, 0.0]])

        ends = emission_schedule(durations, available, mask)
        assert ends[0, 1].item() == pytest.approx(2.0)
        assert ends[0, 2].item() == pytest.approx(2.0)

    def test_differentiable(self) -> None:
        durations = tensor([[0.5, 0.5]]).requires_grad_(True)
        ends = emission_schedule(durations, tensor([[0.0, 0.0]]), torch.ones(1, 2))
        ends.sum().backward()

        assert durations.grad is not None
        assert torch.isfinite(durations.grad).all()
        assert (durations.grad != 0).any()


class TestSyncLoss:
    def test_zero_when_inside_tolerance(self) -> None:
        durations = tensor([[0.2, 0.2]])
        available = tensor([[0.0, 1.0]])
        loss, _ = sync_loss(
            durations, available, torch.ones(1, 2), SyncLossConfig(tau_0=2.0)
        )
        assert loss.item() == pytest.approx(0.0)

    def test_positive_when_lagging(self) -> None:
        durations = tensor([[5.0, 5.0]])
        available = tensor([[0.0, 0.1]])
        loss, diagnostics = sync_loss(
            durations, available, torch.ones(1, 2), SyncLossConfig(tau_0=0.5, gamma=0.0)
        )

        assert loss.item() > 0
        assert diagnostics["lag_mean"].item() > 0.5

    def test_tolerance_does_not_run_away(self) -> None:
        """The defect that made the original sync term vanish.

        A buffer counter of ``cumsum(d > 0)`` is the position index, so tau
        grows without bound and the penalty goes to zero regardless of lag. Here
        tau must stay bounded by tau_max over a long sequence.
        """
        length = 60
        durations = torch.full((1, length), 0.5)
        available = torch.arange(length, dtype=torch.float32).unsqueeze(0) * 0.1
        config = SyncLossConfig(tau_0=2.0, gamma=0.3, tau_max=8.0)

        _, diagnostics = sync_loss(durations, available, torch.ones(1, length), config)
        assert diagnostics["tau_mean"].item() <= config.tau_max + 1e-6

    def test_queue_depth_is_bounded_not_monotonic(self) -> None:
        """Occupancy must reflect a real queue, not a running total."""
        length = 40
        durations = torch.full((1, length), 0.1)
        available = torch.arange(length, dtype=torch.float32).unsqueeze(0)
        _, diagnostics = sync_loss(
            durations, available, torch.ones(1, length), SyncLossConfig()
        )
        # Signing far faster than speech means the queue never builds up.
        assert diagnostics["queue_mean"].item() < 3.0

    def test_padding_is_masked_out(self) -> None:
        durations = tensor([[0.2, 0.2, 50.0]])
        available = tensor([[0.0, 1.0, 0.0]])
        config = SyncLossConfig(tau_0=2.0)

        masked, _ = sync_loss(durations, available, tensor([[1.0, 1.0, 0.0]]), config)
        unmasked, _ = sync_loss(durations, available, torch.ones(1, 3), config)

        assert masked.item() == pytest.approx(0.0)
        assert unmasked.item() > 0


class TestDegenerateOptimum:
    """The failure mode that made the original loss untrainable.

    With unconstrained durations, the cheapest way to minimise a lag penalty is
    to predict zero-length signs. Positivity is therefore enforced by the model's
    parameterisation, not by hoping a competing term wins.
    """

    def test_model_output_is_always_positive(self) -> None:
        model = DurationHead(vocab_size=50)
        for scale in (-100.0, 0.0, 100.0):
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.fill_(scale)
            out = model(torch.randint(1, 50, (4, 10)))
            assert (out >= model.min_duration).all()
            assert torch.isfinite(out).all()

    def test_optimising_sync_alone_cannot_reach_zero_duration(self) -> None:
        model = DurationHead(vocab_size=20, min_duration=0.12)
        optimiser = torch.optim.Adam(model.parameters(), lr=0.1)
        ids = torch.randint(1, 20, (8, 12))
        available = torch.arange(12, dtype=torch.float32).repeat(8, 1) * 0.05
        mask = torch.ones(8, 12)
        config = SyncLossConfig(tau_0=0.0, gamma=0.0, alpha=0.0, beta=1.0)

        for _ in range(150):
            loss, _ = sync_loss(model(ids), available, mask, config)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        assert (model(ids) >= 0.12 - 1e-6).all()

    def test_duration_term_anchors_predictions(self) -> None:
        """With alpha > 0 the model tracks real durations rather than collapsing."""
        model = DurationHead(vocab_size=20)
        optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
        ids = torch.randint(1, 20, (8, 10))
        targets = torch.full((8, 10), 0.8)
        available = torch.arange(10, dtype=torch.float32).repeat(8, 1) * 0.05
        mask = torch.ones(8, 10)
        config = SyncLossConfig(tau_0=2.0, alpha=1.0, beta=0.5)

        for _ in range(300):
            loss, _ = total_loss(model(ids), targets, available, mask, config)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        assert model(ids).mean().item() == pytest.approx(0.8, abs=0.15)


class TestDurationLoss:
    def test_zero_on_exact_match(self) -> None:
        values = tensor([[0.5, 0.7]])
        assert duration_loss(values, values, torch.ones(1, 2)).item() == pytest.approx(0.0)

    def test_log_space_is_scale_relative(self) -> None:
        """0.2s of error on a short sign should cost more than on a long one."""
        mask = torch.ones(1, 1)
        short = duration_loss(tensor([[0.5]]), tensor([[0.3]]), mask)
        long = duration_loss(tensor([[2.2]]), tensor([[2.0]]), mask)
        assert short.item() > long.item()

    def test_masked(self) -> None:
        predicted = tensor([[0.5, 99.0]])
        target = tensor([[0.5, 0.5]])
        assert duration_loss(predicted, target, tensor([[1.0, 0.0]])).item() == pytest.approx(0.0)


class TestDataset:
    def test_collate_pads_and_masks(self) -> None:
        examples = [
            DurationExample(["A", "B"], [0.5, 0.5], [0.0, 0.3]),
            DurationExample(["C"], [0.4], [0.0]),
        ]
        vocab = build_vocab(examples)
        from mumu.learn.dataset import DurationDataset

        dataset = DurationDataset(examples, vocab)
        batch = collate([dataset[0], dataset[1]])

        assert batch["gloss_ids"].shape == (2, 2)
        assert batch["mask"].tolist() == [[1.0, 1.0], [1.0, 0.0]]

    def test_ragged_example_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="ragged"):
            DurationExample(["A", "B"], [0.5], [0.0, 0.3])

    def test_non_positive_duration_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            DurationExample(["A"], [0.0], [0.0])

    def test_synthetic_data_is_learnable(self) -> None:
        """The synthetic generator must contain real signal.

        Random features against real targets are unlearnable in principle, so
        a flat loss curve could never distinguish a broken training loop from a
        hard problem. This asserts the generator does not have that property.
        """
        examples = synthesise(count=400, vocab_size=30, seed=1)
        vocab = build_vocab(examples)
        from torch.utils.data import DataLoader

        from mumu.learn.dataset import DurationDataset

        loader = DataLoader(
            DurationDataset(examples, vocab), batch_size=32, shuffle=True, collate_fn=collate
        )
        model = DurationHead(vocab_size=len(vocab) + 1)
        optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

        first = last = None
        for epoch in range(12):
            epoch_loss = 0.0
            batches = 0
            for batch in loader:
                loss = duration_loss(
                    model(batch["gloss_ids"]), batch["durations"], batch["mask"]
                )
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item()
                batches += 1
            mean = epoch_loss / batches
            first = mean if epoch == 0 else first
            last = mean

        assert last < first * 0.7, f"loss did not fall: {first:.4f} -> {last:.4f}"
