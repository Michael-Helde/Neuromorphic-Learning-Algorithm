"""Reproduce the equalized speech comparison using two local Speech Commands WAVs."""

import numpy as np

from .inputs import audio_vectors, cochleogram, joint_quantize
from .model import readout, simulate

TRAIN_STARTS = (11000, 7900, 7200, 7500, 7700, 8200, 8600, 9000, 12400, 13500)
TEST_CENTERS = (11500, 8600, 7700, 8000, 8200, 8700, 9100, 9500, 12900, 14000)


def equalize_levels(windows):
    """Map each quantized feature to its empirical cumulative probability."""
    counts = np.bincount(windows.ravel(), minlength=16)
    return (counts.cumsum() / windows.size)[windows]


def equalized_speech_scores(training_wav, test_wav):
    """Return the five-cycle scores against the five displayed templates, in training order."""
    starts = [i for center in TEST_CENTERS for i in range(center - 10, center + 10, 2)]
    train = audio_vectors(cochleogram(training_wav, channels=25), TRAIN_STARTS, step=20)
    test = audio_vectors(cochleogram(test_wav, channels=25), starts, step=20)
    train, test = joint_quantize(equalize_levels(train), equalize_levels(test))
    # The histogram uses all 100 test windows. The figure shows only the first window.
    gamma = simulate(train, test[:1], deferred=True, seed=1)
    return readout(gamma, len(train), deferred=True)[0, :, :5].round(2)
