# Lecture 11 figure reconstruction

The [extracted coordinates](lecture_figure_coordinates.npz) are bundled. To repeat the extraction, run from the repository root and supply a local copy of the Lecture 11 slides.

```bash
python -m pip install PyMuPDF Pillow
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lecture_figure_audit.py /path/to/ECE430-758-DM_L11.pdf
```

The source is the supplied `ECE430-758-DM_L11.pdf`, SHA-256 `bd61a1b5ddef438f37f3fe6a1efab5073a44303dc738e46037a6457fe326346c`. The diagram is a 3080 × 1120 embedded raster with an alpha mask on PDF page 21, xrefs 186 and 187. Axis ticks and original data values are absent.

The script fits disk masks to the light source and dark target markers in the full-OT panel, then reuses the shared marker coordinates across the three panels after horizontal translation. Two near-occluded markers were located manually from the apparent overlapping circles and their different pairing strokes across panels. The algorithm reads the displayed edges from the blue pixels using one-to-one matching, including a weak shortest-edge tie-break where overlapping markers obscure the entire stroke. The slide's printed numeric labels do not enter marker detection or stroke assignment.

The squared-pixel cost ratios are 0.20644 and 0.15572 for minibatch and full OT relative to independent pairing. The corresponding printed ratios are 0.20582 and 0.15593. OT-16 recovers 93.99% of the full cost reduction from the raster and 94.09% from the printed values. The recovered share is 93.83% under an alternate opacity treatment. A shared isotropic scaling factor cancels in these ratios.

Calibrating the pixel scale from the printed full-OT cost of 0.75 gives 4.816, 0.994 and 0.750. The anchor is fixed by calibration. Under this scale, the nominal minimum-continuous-distance calculation counts 34, 15 and 5 near-meetings. The printed counts are 27, 12 and 3. A ±1 pixel threshold sweep gives ranges 27–44, 9–16 and 3–5 respectively. Uniform time grids with 11 to 201 points at the nominal threshold give ranges 11–34, 9–15 and 5–5. These are descriptive sensitivity checks. The count reconstruction is sensitive to threshold, marker location, and the original treatment of continuous time.

`lecture_figure_audit.json` records the source checksum, methods, scale, and sensitivity values. `lecture_figure_coordinates.npz` contains the reconstructed marker coordinates and panel-specific pairing permutations. Coordinates are in full-OT-panel pixels in (row, column) order. A permutation maps each source row to its paired target index. The raster audit checks the published illustration. The [independent ensemble](../lecture_count_seed/README.md#independent-ensemble) measures variation over 500 new draws.
