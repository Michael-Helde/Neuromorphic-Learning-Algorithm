"""Recover publishable non-PCA scores from a local copy of the authors' ZIP."""
import argparse
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from matplotlib import colormaps
from PIL import Image

from .archive_audio import SINGLE_YES_STARTS
from .inputs import digit_pca_tests, digits
from .model import readout
from .run import write_csv


def archive_bars(cell, output, colors, count, upper):
    """Measure the unobscured height of each bar against the saved axis frame."""
    png = cell["outputs"][output]["data"]["image/png"]
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode("".join(png)))).convert("RGB"))
    frame = (pixels.max(axis=-1) < 80).sum(axis=1)
    edges = np.flatnonzero(frame > 0.65 * pixels.shape[1])
    top, bottom = edges.min(), edges.max()
    heights = []
    for color in colors:
        mask = (pixels == color).all(axis=-1)
        columns = np.flatnonzero(mask[bottom-3])
        bars = np.split(columns, np.flatnonzero(np.diff(columns)>1)+1)
        if len(bars) != count:
            raise ValueError("Archived bar geometry differed from the recorded output.")
        for bar in bars:
            # The legend can cover part of a bar. Its uncovered edge retains the height.
            height = max(2 + np.argmax(~mask[bottom-3:top:-1,x]) for x in bar)
            heights.append(round(height*upper/(bottom-top),2))
    return heights


def audit_archive(archive, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        def notebook(name):
            return json.loads(z.read("March_Dimitrov/"+name))["cells"]

        def stdout(name, cell):
            outputs = notebook(name)[cell]["outputs"]
            values = next("".join(o["text"]) for o in outputs if o.get("output_type") == "stream")
            return np.fromstring(values.strip().strip("[]"), sep=" ")

        odor = stdout("Odor/multiOdorTest_AddOcclusion.ipynb", 16).reshape(11)
        image = stdout("Image/Training_Digits3(DennlerMod).ipynb", 19).reshape(5,11)
        with np.load(io.BytesIO(z.read("March_Dimitrov/results.npz")), allow_pickle=False) as store:
            gamma, matrix = store["gammaCode"], store["sMatrix"]
        exact = readout(gamma,10).reshape(10,11,5,10)
        check = [round(float(x),2) for x in exact.flat]
        np.testing.assert_array_equal(np.asarray(check).reshape(550,10),matrix)

        # Validate the digit PCA input against all 64 colored tile centers in
        # the checkpoint image, independently of every plotted similarity.
        checkpoint = "Image/.ipynb_checkpoints/Training_Digits3_withPCA(DennlerMod)-checkpoint.ipynb"
        png = notebook(checkpoint)[10]["outputs"][0]["data"]["image/png"]
        image_data = np.asarray(Image.open(io.BytesIO(base64.b64decode("".join(png)))).convert("RGB"))
        x = np.linspace(17,256,17)[1::2].astype(int)
        y = np.linspace(96,335,17)[1::2].astype(int)
        first = digit_pca_tests(digits(pca=True),2026)[0]
        color = colormaps["viridis"]((first-first.min())/np.ptp(first), bytes=True)
        np.testing.assert_array_equal(image_data[y[:,None],x].reshape(64,3),color[:,:3])

        colors = [(127,127,255),(246,192,246),(255,127,127),(255,209,127),(127,191,127)]
        paths = [
            ("Odors","Original","Odor/.ipynb_checkpoints/multiOdorTest_AddOcclusion-checkpoint.ipynb",6,1),
            ("Odors","PCA","Odor/multiOdorTest-PCA.ipynb",17,1),
            ("Images","PCA",checkpoint,18,0),
        ]
        bars = []
        for modality,rep,path,cell,output in paths:
            heights = archive_bars(notebook(path)[cell],output,colors,5,1.02)
            labels = (["Toluene","Ammonia","Acetone","Benzene","Methane"] if modality=="Odors"
                      else ["0","2","4","5","7"])
            for j,height in enumerate(heights):
                bars.append(dict(modality=modality,representation=rep,template=labels[j//5],
                                 gamma_cycle=j%5+1,similarity=height))
        write_csv(out/"archived_grouped_bars.csv",bars)

    scores = matrix.reshape(10,11,5,10)
    audio = np.stack([exact[i,:,-1,i] for i in range(10)]).mean(0)
    rows = []
    for name, replicate, values, source in [
            ("Odors","mean of 5",odor,"printed sweep"),
            *(("Images",str(i+1),r,"printed class mean") for i,r in enumerate(image)),
            ("Images","mean of 5",image.mean(0),"computed from printed class means"),
            ("Audio (one yes)","1",audio,"computed from saved gamma codes")]:
        for i,v in enumerate(values):
            rows.append(dict(modality=name,replicate=replicate,proportion_occluded=i/10,
                             mean_similarity=float(v),source=source))
    write_csv(out/"archived_non_pca_sweeps.csv",rows)
    rows = []
    for c, position in enumerate(SINGLE_YES_STARTS):
        for level in range(11):
            for cycle in range(5):
                row = dict(test_window=position,proportion_occluded=level/10,gamma_cycle=cycle+1)
                row.update({f"template_{w}":s for w,s in zip(SINGLE_YES_STARTS,scores[c,level,cycle])})
                rows.append(row)
    write_csv(out/"archived_single_yes_similarity.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    audit_archive(args.archive,args.out)
