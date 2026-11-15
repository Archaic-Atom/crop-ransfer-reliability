import pytest

torch = pytest.importorskip("torch")

from eurocrops_reliability.model import SmallTemporalTransformer


def test_model_forward_and_head_reset() -> None:
    model = SmallTemporalTransformer(num_classes=3)
    data = torch.rand(2, 5, 12)
    dates = torch.tensor([[0, 20, 40, 60, 80], [10, 30, 50, 0, 0]])
    mask = torch.tensor([[False] * 5, [False, False, False, True, True]])
    logits, embedding = model(data, dates, mask)
    assert logits.shape == (2, 3)
    assert embedding.shape == (2, 128)
    model.reset_classifier(7)
    logits, _ = model(data, dates, mask)
    assert logits.shape == (2, 7)

