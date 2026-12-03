# Data used by the anomaly benchmark

`bench/anomaly.py` runs on **MVTec AD** (Bergmann et al., CVPR 2019), by
default the `screw` category: 320 good training images and 160 test images
(41 good, 119 defective across 5 defect types), with pixel masks.

MVTec AD is licensed **CC BY-NC-SA 4.0** (attribution, non-commercial,
share-alike). For that reason:

* The images are **not** in this repository. Earlier copies of the source
  repositories had committed them under `screw/`, and those were removed
  from history when the repositories were merged. A 2.1 GB trained memory
  bank stored with Git LFS was removed too.
* Results in `results/anomaly.json` are numbers computed on the data, not
  the data.
* Anything trained on MVTec AD (a memory bank, a threshold) inherits the
  non-commercial term and must not ship in a commercial line.

Get the data from MVTec's download page,
https://www.mvtec.com/company/research/datasets/mvtec-ad, and extract it as
`data/mvtec/<category>/`. `data/` is git-ignored.

Cite:

> P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A
> Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.*
> CVPR 2019.
