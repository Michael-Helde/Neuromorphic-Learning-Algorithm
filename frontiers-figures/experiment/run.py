"""Generate numerical results before plotting, with explicit test identities."""
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn

from . import inputs
from .model import readout, simulate


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment(out, name, train, test, labels, levels, replicates, deferred, model_seed):
    codes = simulate(train, test, deferred=deferred, seed=model_seed)
    classes = len(train)
    exact = readout(codes, classes, deferred).reshape(classes, replicates, len(levels), 5, classes)
    # Python round, used by both original readouts, is applied to each individual score.
    rounded = np.fromiter((round(float(x), 2) for x in exact.flat), float).reshape(exact.shape)
    np.savez_compressed(out / (name+".npz"), gammaCode=codes, sMatrix=rounded.reshape(-1, classes),
                        labels=labels, levels=levels, replicates=replicates, deferred=deferred)
    return codes[10*classes:].reshape(classes, replicates, len(levels), 5, -1), exact, rounded


def run(out, *, odor_file=None, yes_wav=None, no_wav=None, noise_seed=2026, model_seed=1):
    """Run each available modality into a new directory. Return generated figure tables."""
    out = Path(out)
    if bool(yes_wav) != bool(no_wav):
        raise ValueError("Supply both manuscript WAV paths to run the two-utterance experiment.")
    for path in (odor_file, yes_wav, no_wav):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output folder to avoid mixing experiments: {out}")
    tables = {k: [] for k in ["figure2_similarity", "figure2_raster_similarity",
                               "figure3_occlusion_sweep", "figure3_per_stimulus"]}
    rasters, spectra = {}, {}
    manifest = dict(noise_seed=noise_seed, model_seed=model_seed, python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                    input_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                                  for k,v in dict(odor=odor_file, yes=yes_wav, no=no_wav).items() if v},
                    protocols={})

    def compute(modality, rep, train, tests, labels, levels, replicates, deferred, columns,
                panel_level, highlight=None, words=None):
        name = modality.lower()+"_"+rep.lower()
        codes, exact, rounded = experiment(out, name, train, tests, labels, levels,
                                           replicates, deferred, model_seed)
        level = next(i for i,p in enumerate(levels) if np.isclose(p,panel_level))
        manifest["protocols"][name] = dict(classes=len(train), channels=train.shape[1],
                                           replicates=replicates, levels=list(levels),
                                           replay="deferred" if deferred else "immediate",
                                           figure2_occlusion=panel_level)
        for col in columns:
            for cycle, score in enumerate(rounded[0,0,level,:,col], start=1):
                tables["figure2_similarity"].append(dict(modality=modality, representation=rep,
                    template=str(labels[col]), gamma_cycle=cycle, similarity=score))
        if highlight is None:
            return
        rasters[modality] = codes[0,0,level]
        for cycle,score in enumerate(rounded[0,0,level,:,0], start=1):
            tables["figure2_raster_similarity"].append(dict(modality=modality, gamma_cycle=cycle,
                                                            similarity=score))
        targets = np.stack([exact[c,:,:,-1,c] for c in range(len(train))])
        for p, score in zip(levels, targets.mean(axis=(0,1))):
            tables["figure3_occlusion_sweep"].append(dict(modality=modality,
                proportion_occluded=round(float(p), 2), mean_similarity=score))
        selected = next(i for i,p in enumerate(levels) if np.isclose(p,highlight))
        order = sorted(range(len(labels)), key=labels.__getitem__) if modality == "Odors" else range(len(labels))
        for c in order:
            tables["figure3_per_stimulus"].append(dict(modality=modality, stimulus=str(labels[c]),
                utterance=words[c] if words else "", proportion_occluded=highlight,
                similarity=rounded[c,0,selected,-1,c]))

    levels = inputs.LEVELS
    if odor_file:
        train, historical = inputs.odor_vectors(odor_file)
        cols = [0,4,5,1,2]
        compute("Odors","Original",train,inputs.corrupt(train,levels,5,15,noise_seed),
                inputs.ODORS,levels,5,False,cols,0.4,0.6)
        a,b = inputs.odor_pca(train,historical)
        compute("Odors","PCA",a,b,inputs.ODORS,[0.6],10,True,cols,0.6)
    train = inputs.digits()
    a,b = inputs.joint_quantize(train, inputs.corrupt(train,levels,5,16,noise_seed))
    compute("Images","Original",a,b,list(range(10)),levels,5,False,[0,2,4,5,7],0.4,0.4)
    train = inputs.digits(pca=True)
    a,b = inputs.joint_quantize(train,inputs.digit_pca_tests(train,noise_seed))
    compute("Images","PCA",a,b,inputs.DIGIT_PCA,[0.2],5,False,range(5),0.2)
    if yes_wav:
        words = [w for w in inputs.WINDOWS for _ in inputs.WINDOWS[w]]
        labels = sum(inputs.WINDOWS.values(), [])
        for word, filename in zip(inputs.WINDOWS, [yes_wav, no_wav]):
            spectra[word] = inputs.cochleogram(filename)
        train = np.concatenate([inputs.audio_vectors(spectra[w], starts)
                                for w,starts in inputs.WINDOWS.items()])
        compute("Audio","Original",train,inputs.corrupt(train,levels,5,15,noise_seed),
                labels,levels,5,False,range(5),0.4,0.5,words)
    for key,rows in tables.items():
        write_csv(out / (key+".csv"),rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return tables, rasters, spectra
