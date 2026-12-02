# Doublet detection

This module runs per-batch doublet detection using one or more callers ([`scrublet`](https://github.com/swolock/scrublet), [`doubletdetection`](https://github.com/JonathanShor/DoubletDetection), and [`scDblFinder`](https://github.com/plger/scDblFinder)). The pipeline runs doublet callers within each library/batch and writes scores and predictions back into the AnnData object.

## Environments

The following environments are useful for running the module. Install only the ones you need.

- [`scanpy`](https://github.com/HCA-integration/scAtlasTb/blob/main/envs/scanpy.yaml): splitting batches and collecting results
- [`qc`](https://github.com/HCA-integration/scAtlasTb/blob/main/envs/qc.yaml): running `scrublet` and `doubletdetection`
- [`scdblfinder`](https://github.com/HCA-integration/scAtlasTb/blob/main/envs/scdblfinder.yaml): running `scDblFinder` with R
- [`rapids_singlecell`](https://github.com/HCA-integration/scAtlasTb/blob/main/envs/rapids_singlecell.yaml) (optional): GPU-accelerated `scrublet` when `use_gpu: true` is set for the dataset

## Configuration

```yaml
DATASETS:
  Lee2020:
    input:
      doublets: 
        Lee2020: test/input/load_data/harmonize_metadata/Lee2020.zarr
    doublets:
      counts: X
      batch: donor
      chunk_size: 10_000

  test:
    input:
      doublets:
        test: test/input/pbmc68k.h5ad
        test2: test/input/pbmc68k.h5ad
    doublets:
      counts: layers/counts
      methods:
        - scrublet
        - doubletdetection
        - scdblfinder
      scdblfinder:
        clusters: null
        dbr.per1k: 0.008
        nfeatures: 1352
        dims: 20
        score: xgb
        xgboost_threads: 4
        resamp: 0.25
        halfSize: 0.25
        adjustSize: 0.25
        selMode: proportional
        n.meta.cells: 2
        meta.triplets: true
        trim.q: [0.05, 0.95]
        seed: 0

defaults:
  datasets:
    - test
    - Lee2020
```

* `counts`: Slot in anndata that contains raw (unnormalized) counts. Examples: `X`, `raw/X`, or `layers/<layer_name>`.
* `batch`: Column in `obs` that contains batch/library IDs. Doublet detection is executed separately per batch.
* `chunk_size`: Number of cells used to group batches for more efficient parallel processing. Default: `100_000`.
* `methods`: Optional list of doublet callers to run for this dataset (`scrublet`, `doubletdetection`, `scdblfinder`). Default: `['scrublet']`.
* `use_gpu`: Whether to run `scrublet` with `rapids_singlecell` on GPU. Default: `false`.
* `scdblfinder`: Optional mapping of scDblFinder parameters. Default: `{}`.

> Note: `counts` is resolved relative to the input object (e.g., anndata.X or anndata.layers). Methods are run per-batch; choose `batch` to reflect library-level grouping so cross-library doublets are not considered.

## Output

Results are written into the AnnData `.obs`:

* `<out_dir>/doublets/dataset~<dataset>/file_id~<file_id>.zarr` — Updated AnnData with caller-specific score and prediction columns in `.obs`:
  - scrublet:
    - `scrublet_score`
    - `scrublet_prediction`
  - doubletdetection:
    - `doubletdetection_score`
    - `doubletdetection_prediction`
  - scdblfinder:
    - `scdblfinder_score`
    - `scdblfinder_prediction`
* `<out_dir>/doublets/scatter/dataset~<dataset>/file_id~<file_id>/<method>/<group>.tsv` — Intermediate scores and predictions of each caller per group of batches (`group_<i>`, or `no_batch` if no batch key is given; batches are grouped according to `chunk_size`).

Batches with fewer than 100 cells are skipped and receive a zero score and a negative prediction.

## scDblFinder parameters

All parameters of [`scDblFinder()`](https://rdrr.io/bioc/scDblFinder/man/scDblFinder.html) are exposed under `doublets.scdblfinder`, including the arguments forwarded to `getArtificialDoublets()` through `...`. All method parameters are optional and use the R defaults when omitted. Python only harmonizes configured values before invoking R; the R wrapper constructs R-specific objects, calls `scDblFinder()`, and writes the scores.

| Parameter | Default | Description |
|---|---|---|
| `clusters` | `null` | Obs column with cluster labels, `true` for automatic clustering, an integer cluster count, or `false` for random doublets. |
| `samples` | `null` | Obs column or vector defining independent captures within each batch. |
| `clustCor` | `null` | Number of inter-cluster markers or path to a feature-by-cell-type marker matrix TSV. |
| `artificialDoublets` | `null` | Approximate number of artificial doublets. |
| `knownDoublets` | `null` | Obs column or logical vector of known doublets. |
| `knownUse` | `discard` | How known doublets are used: `discard` or `positive`. |
| `dbr` | `null` | Expected doublet rate. |
| `dbr.sd` | `null` | Uncertainty around the expected doublet rate. |
| `dbr.per1k` | `0.008` | Expected doublets per thousand captured cells. |
| `nfeatures` | `1352` | Number of top features or a list of feature names. |
| `dims` | `20` | Number of dimensions. |
| `k` | `null` | One nearest-neighbor count or a list of counts. |
| `removeUnidentifiable` | `true` | Remove generally unidentifiable artificial doublets. |
| `includePCs` | `19` | Number or list of principal components to include. |
| `propRandom` | `0` | Proportion of fully random artificial doublets. |
| `propMarkers` | `0` | Proportion of features selected using markers. |
| `aggregateFeatures` | `false` | Aggregate features before scoring; an integer sets the number of components. |
| `returnType` | `sce` | R return type: `sce`, `table`, `full`, or `scores`. `counts` is rejected because it contains no scores. |
| `BNPARAM` | `null` | BiocNeighbors parameter mapping, for example `{type: KmknnParam, distance: Euclidean}`. |
| `score` | `xgb` | Final score: `xgb`, `weighted`, or `ratio`. |
| `processing` | `default` | `default`, `rawPCA`, `rawFeatures`, `normFeatures`, or a path to an R file defining `scdblfinder_processing`. |
| `metric` | `logloss` | XGBoost optimization metric. |
| `nrounds` | `0.25` | Maximum boosting rounds or cross-validation fraction. |
| `max_depth` | `4` | Maximum tree depth. |
| `iter` | `3` | Number of scoring iterations. |
| `trainingFeatures` | `null` | List of training features; prefix entries with `-` to exclude them. |
| `unident.th` | `null` | Score threshold for unidentifiable artificial doublets. |
| `multiSampleMode` | `split` | `split`, `singleModel`, `singleModelSplitThres`, or `asOne`. |
| `threshold` | `true` | Automatic thresholding, `false` to disable calls, or a numeric threshold. |
| `verbose` | `true` | Print scDblFinder progress and thresholding information. |
| `xgboost_threads` | `1` | Number of XGBoost threads; mapped to `BPPARAM: {type: MulticoreParam, workers: xgboost_threads}`, whose worker count scDblFinder uses for XGBoost. Do not set together with `BPPARAM`. |
| `BPPARAM` | `null` | BiocParallel parameter mapping, for example `{type: MulticoreParam, workers: 4}`. |
| `n` | `null` | Alias for `artificialDoublets`; do not set both. |
| `resamp` | `0.25` | Poisson resampling of artificial doublets. |
| `halfSize` | `0.25` | Library-size halving of artificial doublets. |
| `adjustSize` | `0.25` | Library-size adjustment using cluster medians. |
| `selMode` | `proportional` | Inter-cluster pair selection: `proportional`, `uniform`, or `sqrt`. |
| `n.meta.cells` | `2` | Number of meta-cells per cluster. |
| `meta.triplets` | `true` | Generate triplets from meta-cells. |
| `trim.q` | `[0.05, 0.95]` | Library-size quantiles used to select cells. |
| `seed` | `0` | Workflow extension that sets the R random seed. |

Vector-valued parameters accept YAML lists. Parameters that refer to AnnData columns accept the column name as a string. Because the module already runs each batch independently, `samples` is normally unnecessary unless a batch contains multiple independent captures.
`xgboost_threads` controls XGBoost threads (through the `BPPARAM` worker count) and the rule's thread allocation. Without `xgboost_threads` or `BPPARAM`, scDblFinder uses its R default (`SerialParam`, one thread).