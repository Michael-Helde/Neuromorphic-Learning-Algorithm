"""Study inputs. All third-party data stay on the user's machine."""
import hashlib
import io
import pickle
import random
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter, sosfilt
from sklearn.datasets import load_digits
from scipy.linalg import svd
from sklearn.utils.extmath import svd_flip

ODORS = ["Toluene", "Benzene", "Methane", "Carbon Monoxide", "Ammonia", "Acetone",
         "Acetaldehyde", "Methanol", "Butanol", "Ethylene"]
DIGIT_PCA = [0, 2, 4, 5, 7, 9]
WINDOWS = {"Yes": [2000, 3000, 4000, 5000, 8000], "No": [2000, 3000, 4000, 4500, 6000]}
LEVELS = np.arange(0, 1.1, 0.1)


def odor_vectors(path):
    """Read the two specific protocol-0 objects distributed by ModelDB."""
    payload = Path(path).read_bytes().replace(b"\r\n", b"\n")
    expected = "f4d56f97b43e658851e600ec6d535d938d981fdcfc6ce9930679ba7c032eb929"
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Expected the original ModelDB 261864 data/multiOdorTest.pi file.")
    stream = io.BytesIO(payload)
    return tuple(np.asarray(pickle.load(stream, encoding="latin1"), dtype=int) for _ in range(2))


def corrupt(train, levels, replicates, ceiling, seed):
    """Archive order is class, replicate, occlusion level, channel."""
    rng = random.Random(seed)
    tests = []
    for vector in train:
        for _ in range(replicates):
            for fraction in levels:
                sample = vector.copy()
                selected = rng.sample(range(len(vector)), int(fraction * len(vector)))
                for index in sorted(selected):
                    sample[index] = rng.randint(0, ceiling)
                tests.append(sample)
    return np.asarray(tests)


def quantize(block, low, high):
    if high == low:
        return np.zeros_like(block, dtype=int)
    return np.rint((block-low) * (15.0/(high-low))).clip(0, 15).astype(int)


def joint_quantize(train, test):
    low, high = min(train.min(), test.min()), max(train.max(), test.max())
    return quantize(train, low, high), quantize(test, low, high)


def digits(pca=False):
    data = load_digits()
    values = data.data
    labels = DIGIT_PCA if pca else list(range(10))
    if pca:
        values, = historical_pca(values, values)
    first = [values[data.target == label][0] for label in labels]
    return np.asarray(first).astype(int) // 4 * 4


def historical_pca(fit, *blocks):
    """Full, unwhitened PCA with the older scikit-learn U-based sign convention."""
    center = fit.mean(axis=0)
    left, _, axes = svd(fit - center, full_matrices=False)
    _, axes = svd_flip(left, axes, u_based_decision=True)
    return tuple((block - center) @ axes.T for block in blocks)


def odor_pca(train, test):
    # The equalized arrays are displayed in the archive. The cell that
    # switches the simulator inputs to those arrays has no execution count.
    return joint_quantize(*historical_pca(test, train, test))


def digit_pca_tests(train, seed):
    tests = corrupt(train, [0.2], 5, 16, seed)
    # First test shown in the checkpoint's input preview (cell 10).
    # These zero-based channel replacements precede quantization and simulation.
    tests[0] = train[0]
    tests[0, [2,5,7,8,17,20,29,34,36,37,42,50]] = [7,7,13,5,6,4,14,16,16,9,7,12]
    return tests


def cochleogram(path, upper_hz=7000, channels=20):
    """Slaney's four biquads, Brian2Hears ERB spacing and 10-Hz envelope filter."""
    rate, pcm = wavfile.read(path)
    if rate != 16000 or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected a mono 16 kHz, 16-bit PCM Speech Commands WAV.")
    signal = pcm.astype(float) / 32768
    offset = 9.26449 * 24.7
    centers = np.geomspace(50+offset, upper_hz+offset, channels)-offset
    signs = np.sqrt(3 + 2**1.5), np.sqrt(3 - 2**1.5)
    alpha = 2*np.pi*10/rate
    channels = []
    for hz in centers:
        angle = 2*np.pi*hz/rate
        radius = np.exp(-2*np.pi*1.019*(24.7+hz/9.26449)/rate)
        denominator = [1, -2*radius*np.cos(angle), radius**2]
        sections = []
        for sign in [signs[0], -signs[0], signs[1], -signs[1]]:
            b1 = -radius * (np.cos(angle) + sign*np.sin(angle))
            sections.append([1., b1, 0., *denominator])
        sections = np.asarray(sections)
        # Unit gain at each center frequency, as in the reference filterbank.
        z = np.exp(-1j*angle)
        gain = abs(np.prod((1+sections[:, 1]*z) / (1+denominator[1]*z+denominator[2]*z*z)))
        sections[0, :3] /= gain
        envelope = lfilter([alpha], [1, alpha-1], abs(sosfilt(sections, signal)))
        channels.append(np.log(abs(envelope)+0.01))
    spect = np.asarray(channels)
    return spect + spect.min()


def audio_vectors(spect, starts, step=10):
    rows = []
    for start in starts:
        block = spect[:, start:start+100:step]
        if block.shape[1] != len(range(0,100,step)):
            raise ValueError(f"Recording is too short for the window beginning at {start}.")
        rows.append(quantize(block, block.min(), block.max()).ravel())
    return np.asarray(rows)
