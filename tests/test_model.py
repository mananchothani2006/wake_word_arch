"""Unit tests for WakeWordCNN architecture and audio collate pipeline."""

import torch

from train import WakeWordCNN, collate_fn


def test_collate_fn_pads_and_truncates_to_consistent_spectrogram():
    short_wave = torch.randn(1, 8000)
    long_wave = torch.randn(1, 24000)
    silent_wave = torch.zeros(1, 16000)

    specs, targets = collate_fn([(short_wave, 1), (long_wave, 0), (silent_wave, 0)])

    assert specs.shape == (3, 1, 128, 81)
    assert targets.tolist() == [1, 0, 0]
    assert torch.isfinite(specs).all()


def test_wakeword_cnn_forward_shape_and_determinism():
    model = WakeWordCNN()
    model.eval()

    x = torch.randn(4, 1, 128, 81)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)

    assert out1.shape == (4, 2)
    assert torch.isfinite(out1).all()
    assert torch.allclose(out1, out2)
