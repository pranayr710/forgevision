# Anomaly detection

Every detector is trained on good parts only and implements the same
contract:

```python
from anomaly import make
model = make("patchcore")             # "padim" | "patchcore_lite" | "patchcore"
model.fit(normal_images)              # list of uint8 images
score, anomaly_map = model.score(img) # float, HxW float32 at the input size
```

| backend | features | what fit() keeps |
|---|---|---|
| `padim` | ResNet18 layers 1–3, 100 random dims | a Gaussian per feature-map position |
| `patchcore_lite` | ResNet18 layers 2+3, each L2-normalised | greedy k-center coreset, 1% of patches |
| `patchcore` | WideResNet50 layers 2+3, 3×3 pooling | greedy k-center coreset, 1% of patches |

## MVTec AD `screw`

The data is 320 good training images and 160 test images: 119 defective
across 5 types and 41 good. The run used 4 CPU threads at 256×256
(`python bench/anomaly.py --data data/mvtec/screw`, giving
`results/anomaly.json`).

| | image AUROC | pixel AUROC | AUPRO@0.3 | memory | CPU ms/img | escaped / false rejects / review |
|---|---|---|---|---|---|---|
| padim | 0.787 | **0.978** | **0.912** | 120.8 MB | 32 | 4 / 2 / 76% |
| patchcore_lite | 0.880 | 0.963 | 0.829 | **3.7 MB** | **15** | 2 / 1 / 70% |
| patchcore | **0.927** | 0.965 | 0.831 | 14.7 MB | 71 | **1 / 5 / 34%** |

The last column applies the decision rule (`decision/decide.py`) to parts it
was not fitted on. Thresholds are fitted on alternate test images and
applied to the others, then the halves are swapped. The column counts
defects passed, good parts rejected, and the share sent to a person.

How to read the table:

* **PatchCore separates good from bad screws best.** It gives the highest
  image AUROC and sends the fewest parts to review. Its cost is 4.8× the
  latency of `patchcore_lite`.
* **PaDiM localises best but decides worst.** It has the best pixel AUROC
  and AUPRO, yet its image AUROC is only 0.79. PaDiM keeps one Gaussian per
  *position*, while MVTec's screws lie at random angles, so "unusual at this
  position" fires on good screws too. On a fixtured line, where parts are
  aligned, that weakness goes away.
* **`patchcore_lite` is the CPU option.** It runs at 15 ms per image with a
  3.7 MB bank, and loses about 0.05 image AUROC against `patchcore`.
* **This is below the published PatchCore result** of 0.981 image AUROC on
  screw. The differences are known: this run has no centre crop, no
  1024-dimension feature reduction, no nearest-neighbour reweighting, and a
  1% coreset. None of them were tuned here.

Per defect type (image AUROC, defect vs good):

| | manipulated_front | scratch_head | scratch_neck | thread_side | thread_top |
|---|---|---|---|---|---|
| padim | 0.914 | 0.870 | 0.820 | 0.667 | 0.653 |
| patchcore_lite | 0.795 | 0.920 | 0.954 | 0.853 | 0.877 |
| patchcore | 0.965 | 0.904 | 0.993 | 0.813 | 0.952 |

## The original projects

The subfolders are the projects these backends came from. They keep their
history; `docs/team.md` says who wrote what.

* `screw/` is Himesh's WRN50 PatchCore screw detector with a Gradio UI. Its
  README reported an F1 of 1.0 and "coreset subsampling". Measured with the
  benchmark above on the full test set, the WRN50 PatchCore reaches 0.927
  image AUROC. Its "coreset" was also uniform random sampling, which
  `backends/patchcore.py` replaces with greedy k-center selection.
* `patchcore_lite/` is Himesh's ResNet18 PatchCore-Lite, with its API and
  deployment. Its feature fusion is what `patchcore_lite` uses here.
* `aqc_autoencoder/` is an earlier autoencoder approach from `vision_system`.
  It has not been benchmarked.

The data licence is in `DATA_LICENSE.md`: MVTec AD is CC BY-NC-SA 4.0 and is
not in this repository.
