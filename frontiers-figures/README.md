# Frontiers figures for the multimodal EPL study

The `submission/` folder contains three individual double-column figures at 180 mm wide. Each is supplied as a 600 dpi RGB TIFF with lossless LZW compression and as a PDF with embedded TrueType fonts. Plot labels, axes, bars, markers, and other typeset elements are editable vector objects in the PDF. The original figure panels, panel order, plotted series, template order, and stimulus labels follow the supplied manuscript.

## Run the notebook

Use Python 3.12. In this directory run:

```sh
python -m pip install -r requirements.txt
python -m jupyterlab reproduce_figures.ipynb
```

Select the Python 3 kernel and choose **Run → Run All Cells**. Each figure is written to `submission/`.

## Panel map and provenance

| Figure | Manuscript panels and input |
| --- | --- |
| 1 | **A** network schematic adapted from Imam and Cleland (2020), Fig. 1A. **B** illustrative odor plume disclosed as AI-generated in the manuscript. **C** the first example of digits 0–9 from scikit-learn's digits dataset, quantized as in the original notebook. **D** the original “yes” and “no” cochleogram pixels, with newly typeset axes. |
| 2 | **A/B** odors, **C/D** handwritten digits, **E/F** audio. A/C/E each contain the mitral-cell raster, single-target similarity, and original-representation comparison. B/D/F show the corresponding PCA comparisons. The raster signal fields retain the manuscript pixels. The bar values were digitized separately from their manuscript plots. Five template series per representation are retained in the manuscript order. |
| 3 | **A/B** odors, **C/D** handwritten digits, **E/F** audio. The left column shows fifth-cycle mean similarity at all 11 occlusion levels. The right column contains the ten per-stimulus bars at the displayed 60%, 40%, and 50% examples. The repeated audio indices correspond to different utterances. The odor sweep is from the archived notebook printout. The remaining values were digitized from the manuscript plots. |

The input CSVs and source PNGs match those in the earlier figure reconstruction package. Digitized values are approximate to the precision of the manuscript images. The original result arrays and exact simulation runs for several panels were unavailable. These exports reproduce the panel content and order from the available inputs.

Typography is set at the final print width, with 9–10 pt axis titles and 8 pt ticks and legends. Raster fields and artwork retain the detail of the source files. Their effective source resolution at print size is approximately 150–220 ppi in the affected panels, regardless of the 600 dpi setting on the complete TIFF files. Higher-resolution original artwork and source plots would improve those panels. The lettering embedded in the network schematic has the limitations of the original image.

Figure 1A credit: N. Imam and T. A. Cleland, *Rapid online learning and robust recall in a neuromorphic olfactory circuit*, [doi:10.1038/s42256-020-0145-5](https://doi.org/10.1038/s42256-020-0145-5). Figure 1C data: E. Alpaydın and C. Kaynak, *Optical Recognition of Handwritten Digits*, [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49). Figure 1D stimulus dataset as credited in the manuscript: P. Warden, *Speech Commands*, [arXiv:1804.03209](https://arxiv.org/abs/1804.03209).
