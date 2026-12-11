"""Independent audio runs found in March_Dimitrov, outside the manuscript panels."""
import numpy as np

from .inputs import audio_vectors, cochleogram, corrupt, historical_pca, joint_quantize, LEVELS
from .model import readout, simulate

SINGLE_YES_STARTS = [7200,7500,7700,7900,8200,8600,9000,11000,12400,13500]


def single_yes(wav, saved=None, seed=2026):
    """Rerun the one-utterance 200-column experiment from its identified WAV."""
    train = audio_vectors(cochleogram(wav, upper_hz=15000), SINGLE_YES_STARTS)
    if saved is None:
        test = corrupt(train, LEVELS, 5, 15, seed)
    else:
        with np.load(saved, allow_pickle=False) as data:
            original, scores = data["gammaCode"], data["sMatrix"]
        if original.shape != (650, 200) or scores.shape != (550,10):
            raise ValueError("Expected the 110-test archive, not the 550-test sweep.")
        if not np.array_equal(train, original[:100:10]):
            raise ValueError("WAV windows disagree with the saved clean input encodings.")
        # Before recurrent inhibition, the first-cycle phase encodes the input
        # level one-to-one. This recovers the historical random test draws.
        test = original[100::5]
        if not np.array_equal(test, test.astype(int)):
            raise ValueError("Expected integer first-cycle phase codes.")
        test = test.astype(int)
    gamma = simulate(train, test)
    matrix = np.asarray([round(float(v), 2) for v in readout(gamma,10).flat]).reshape(-1,10)
    if saved is not None:
        np.testing.assert_array_equal(gamma,original)
        np.testing.assert_array_equal(matrix,scores)
    return gamma,matrix


def two_recording_pca(train_wav, test_wav):
    """Two yes recordings, two reference windows and 20 neighboring test windows."""
    train_indices = [11000,7900]
    test_indices = [i for center in [11500,8600] for i in range(center-10,center+10,2)]
    train = audio_vectors(cochleogram(train_wav, channels=25), train_indices, step=20)
    test = audio_vectors(cochleogram(test_wav, channels=25), test_indices, step=20)
    train,test = joint_quantize(*historical_pca(test,train,test))
    gamma = simulate(train,test,deferred=True)
    return gamma, readout(gamma,2,deferred=True)
