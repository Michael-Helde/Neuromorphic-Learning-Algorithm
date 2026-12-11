"""Five-cycle external plexiform layer simulation and schedule-aware readout."""
import ctypes
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _engine():
    source = Path(__file__).with_name("network.cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    folder = Path(".epl-build").resolve()
    folder.mkdir(exist_ok=True)
    suffix = ".dll" if os.name == "nt" else ".so"
    target = folder / ("network-" + digest + suffix)
    if not target.exists():
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            binary = Path(tmp) / target.name
            subprocess.run([*compiler, "-std=c++17", "-O2", *flags, str(source),
                            "-o", str(binary)], check=True)
            os.replace(binary, target)
    fn = ctypes.CDLL(str(target)).simulate_epl
    array = np.ctypeslib.ndpointer
    integers = array(dtype=np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int] * 4 + [array(dtype=np.uint8, flags="C_CONTIGUOUS"),
                                        integers, integers, integers]
    fn.restype = None
    return fn


def reference_simulate(train, test, deferred=False, seed=1):
    """Original Python implementation, including the archived sniff reset."""
    from .reference.epl import EPL
    from .reference.OSN import OSN_encoding

    n, width = train.shape
    original_rng = np.random.get_state()
    try:
        np.random.seed(seed)
        net = EPL(width, width*5*n, 5)
    finally:
        np.random.set_state(original_rng)

    def sniff(vector, learn):
        sensor = OSN_encoding(vector)
        for _ in range(200):
            net.update(sensor, int(learn))
        net.reset()

    for vector in train:
        sniff(vector, True)
        net.GClayer.invokeNeurogenesis()
        if not deferred:
            sniff(vector, False)
    if deferred:
        for vector in train:
            sniff(vector, False)
    for vector in test:
        sniff(vector, False)
    return np.asarray(net.gammaCode, dtype=np.int32)


def simulate(train, test, *, deferred=False, seed=1):
    """Return all gamma rows, including learning and clean reference sniffs."""
    train, test = map(np.asarray, (train, test))
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
            or min(train.shape) == 0 or len(test) == 0):
        raise ValueError("Expected nonempty training and test matrices with equal width.")
    for block in (train, test):
        if not np.issubdtype(block.dtype, np.integer) or block.min() < 0 or block.max() > 15:
            raise ValueError("EPL inputs must be integers in [0, 15].")
    n, width = train.shape
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        return reference_simulate(train, test, deferred, seed)
    rng = np.random.RandomState(seed)  # archived legacy MT19937 connectivity
    mask = np.empty((n * width * 5, width * 4), dtype=np.uint8)
    for start in range(0, len(mask), 64):
        rows = mask[start:start+64]
        rows[:] = rng.random_sample(rows.shape) < 0.2
    codes = np.zeros(((2*n+len(test))*5, width), dtype=np.int32)
    _engine()(width, n, len(test), deferred, mask, np.ascontiguousarray(train, np.int32),
              np.ascontiguousarray(test, np.int32), codes)
    return codes


def readout(gamma, classes, deferred=False):
    """Unrounded Jaccard over (MC index, phase) pairs, including silent cells."""
    gamma = np.asarray(gamma)
    if gamma.ndim != 2 or classes < 1 or len(gamma) < 10*classes or len(gamma) % 5:
        raise ValueError("Invalid five-cycle gamma-code array or reference count.")
    end = 10 * classes
    indices = (np.arange(classes)*5 + 5*classes+4 if deferred
               else np.arange(classes)*10+9)
    templates = gamma[indices]
    test = gamma[end:].reshape(-1, 5, gamma.shape[1])
    same = np.stack([(test == reference).sum(axis=-1) for reference in templates], axis=-1)
    return same / (2*gamma.shape[1] - same)
