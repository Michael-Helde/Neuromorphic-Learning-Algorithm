# Multimodal EPL experiments and Frontiers figures

Open **[run_experiments.ipynb](run_experiments.ipynb)** to simulate learning, clean replay and noisy recall, compute Jaccard similarities, and generate Figures 1–3. A fresh checkout can run the digit experiments immediately. See the [panel-by-panel reproducibility audit](PROVENANCE.md) for verified runs and unresolved panels.

## Run the experiments

From `frontiers-figures/`, use Python 3.12 and run

```sh
python -m pip install -r requirements.txt
python -m jupyterlab run_experiments.ipynb
```

Choose **Run → Run All Cells**. Each run writes compressed gamma codes and similarity matrices, CSVs used to plot the results, a manifest with seeds and input hashes, PDF and 600 dpi TIFF figures, and a comparison against the manuscript in a new folder under `runs/`. The optional C++17 engine compiles automatically with `c++` (or set `CXX` to a GCC/Clang-compatible compiler). The archived Python engine is used when no compiler is available and can take considerably longer.

| External input | How to supply it |
| --- | --- |
| Odors | Download the original **multiOdorTest.pi** using the file page’s **Download raw file** control and place it at `inputs/multiOdorTest.pi`. The loader checks the file digest. It reads Imam and Cleland’s processed 72-channel vectors, integer levels 0–15. [ModelDB file](https://github.com/ModelDBRepository/261864/blob/master/data/multiOdorTest.pi) · [ModelDB record](https://modeldb.science/261864) · [UC San Diego gas-sensor dataset](https://archive.ics.uci.edu/dataset/251/gas+sensor+arrays+in+open+sampling+settings) |
| Digits | The notebook uses scikit-learn’s built-in 8 × 8 digits. [Dataset record](https://doi.org/10.24432/C50P49) |
| Speech | Obtain Speech Commands **v0.02** separately. Set `yes_wav` and `no_wav` to two local recording paths in the first code cell. These paths enable a two-utterance rerun at the manuscript time indices. The optional panel F rerun uses two separate “yes” recordings as described below. The optional archive cell verifies the other identified audio experiments. [Dataset download](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) · [Warden, 2018](https://arxiv.org/abs/1804.03209) |

The source simulator is in `experiment/reference/`, the accelerated implementation in `experiment/network.cpp`, and the schedule-aware readout in `experiment/model.py`. These implement the Imam–Cleland external plexiform layer network with the study’s presentation schedules. The original study archive carries the included CC BY 4.0 license. The release adjusts Python imports, isolates the connectivity seed and adds the experiment drivers, accelerated engine and result verification. [Original algorithm and paper](https://doi.org/10.1038/s42256-020-0159-4) · [Original model code](https://github.com/ModelDBRepository/261864) · [Study archive revision](https://github.com/Michael-Helde/NeuromorphicApp_2025/tree/ee58a5377f68833488cda1b620d626a14c2087b3)

## Manuscript figure reconstruction

The `submission/` folder contains three individual double-column figures at 180 mm wide. Each is supplied as a 600 dpi RGB TIFF with lossless LZW compression and as a PDF with embedded TrueType fonts. Plot labels, axes, bars, markers, and other typeset elements are editable vector objects in the PDF. The original figure panels, panel order, plotted series, template order, and stimulus labels follow the supplied manuscript.

## Redraw the manuscript figures

Use Python 3.12. In this directory run:

```sh
python -m pip install -r requirements.txt
python -m jupyterlab reproduce_figures.ipynb
```

Select the Python 3 kernel and choose **Run → Run All Cells**. Each figure is written to `submission/`.

For the corrected figure set use `Figure_1`, `Figure_2_revised` and `Figure_3` in both formats. Run the revised Figure 2 cell with the ModelDB odor file. To regenerate its 25 speech scores from audio, supply the v0.02 recordings `yes/004ae714_nohash_1.wav` (training) and `yes/004ae714_nohash_0.wav` (testing). The notebook uses 25 bands and five offsets per window, equalizes each dataset and jointly rescales the features. The first test window starts at sample 11490. Both recordings contain “yes.” The older historical export and audit predate the identification of this panel. [Source notebook](https://github.com/Michael-Helde/NeuromorphicApp_2025/blob/ee58a5377f68833488cda1b620d626a14c2087b3/Audio/convolutional/twoWavManyTraining.ipynb)

## Panel map and provenance

| Figure | Manuscript panels and input |
| --- | --- |
| 1 | **A** network schematic adapted from Imam and Cleland (2020), Fig. 1A. **B** illustrative odor plume disclosed as AI-generated in the manuscript. **C** the first example of digits 0–9 from scikit-learn's digits dataset, quantized as in the original notebook. **D** the original “yes” and “no” cochleogram pixels, with newly typeset axes. |
| 2 | **A/B** odors, **C/D** handwritten digits, **E/F** audio. A/C/E each contain the mitral-cell raster, single-target similarity, and original-representation comparison. B and D show PCA. In the revised figure, F shows histogram-equalized speech and has its own template legend. The raster signal fields retain the manuscript pixels. The bar values were digitized separately from their manuscript plots. Five template series per representation are retained in the manuscript order. |
| 3 | **A/B** odors, **C/D** handwritten digits, **E/F** audio. The left column shows fifth-cycle mean similarity at all 11 occlusion levels. The right column contains the ten per-stimulus bars at the displayed 60%, 40%, and 50% examples. The repeated audio indices correspond to different utterances. The odor sweep is from the archived notebook printout. The remaining values were digitized from the manuscript plots. |

The input CSVs and source PNGs match those in the earlier figure reconstruction package. Digitized values are approximate to the precision of the manuscript images. The computational audit identifies the available arrays and quantifies discrepancies for each panel. These exports reproduce the panel content and order from the available inputs.

Typography is set at the final print width, with 9–10 pt axis titles and 8 pt ticks and legends. Raster fields and artwork retain the detail of the source files. Their effective source resolution at print size is approximately 150–220 ppi in the affected panels, regardless of the 600 dpi setting on the complete TIFF files. Higher-resolution original artwork and source plots would improve those panels. The lettering embedded in the network schematic has the limitations of the original image.

Figure 1A credit: N. Imam and T. A. Cleland, *Rapid online learning and robust recall in a neuromorphic olfactory circuit*, [doi:10.1038/s42256-020-0159-4](https://doi.org/10.1038/s42256-020-0159-4). Figure 1C data: E. Alpaydın and C. Kaynak, *Optical Recognition of Handwritten Digits*, [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49). Figure 1D stimulus dataset as credited in the manuscript: P. Warden, *Speech Commands*, [arXiv:1804.03209](https://arxiv.org/abs/1804.03209).
