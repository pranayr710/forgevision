# Who built what

ForgeVision merges four repositories into one and keeps their history.
`git log --follow <path>` reaches back to the original commits. The work was
shared, and this page says by whom.

| Area | Came from | Contributors |
|---|---|---|
| `metrology/` | `bolt_dimensions` | **pranayr710**: C++ sub-pixel engine, Python inspection server, specs.<br>**Pradhumna Rahatkar**: average-scale pixel-to-mm conversion, transition-point section lengths, the bolt UI app, segmentation and signal outputs, pattern matching. |
| `anomaly/patchcore_lite/` | `Self-Supervised-Defect-Detection` | **Himesh Reddy Konda** (19 commits): PatchCore-Lite implementation, fixes to feature fusion and pixel AUROC, Docker/API deployment.<br>pranayr710: project pages and docs. |
| `anomaly/screw/` | `Screw_detection` | **Himesh Reddy Konda**: WRN50 PatchCore screw detector, Gradio UI. |
| `drivers/`, `runtime/`, `serving/`, `anomaly/aqc_autoencoder/` | `vision_system` | pranayr710 |

Pradhumna's feature branches that were never merged into `main` are kept as
`archive/bolt/*` branches, so his history is not lost. Examples are
`archive/bolt/feature/pattern_matching` and
`archive/bolt/feature/lenghts_of_sections`.

## What was removed on import

* **Vendor camera SDKs** (Basler pylon 7.4 and the MindVision linuxSDK). They
  had been committed under `drivers/*/thirdparty/`, but they are not ours to
  redistribute. Install them from the vendor (see `drivers/README.md`).
* **The MVTec AD `screw` images** (CC BY-NC-SA 4.0). See
  `anomaly/DATA_LICENSE.md` for how to get them.
* **Large generated files:** raw 20 MB BMP camera frames, zipped result dumps,
  boundary JSON dumps, and trained memory banks (one was a 2.1 GB LFS object).
  The benchmark scripts regenerate results instead of committing them.
