# Data format

Produced by `scripts/prepare_data.py`, one folder per split: `data/<name>/`
(e.g. `data/20k_20k_s77/`, `data/full_s77/`). All files are raw, little-endian,
no header.

| File          | Type    | Shape                | Notes                                         |
|---------------|---------|----------------------|-----------------------------------------------|
| `ref_x.bin`   | float32 | `n_ref × 54`         | row-major (plot `i` at offset `i*54`), z-scored |
| `ref_y.bin`   | int32   | `n_ref`              | labels **1..7** (original Cover_Type, not shifted) |
| `query_x.bin` | float32 | `n_query × 54`       | row-major, z-scored with the *reference* mean/std |
| `query_y.bin` | int32   | `n_query`            | true labels, used only to report accuracy     |
| `meta.json`   | JSON    | —                    | sizes, seed, mean/std (float64), class counts |

File size check: `bytes = rows × cols × 4`. Loaders should verify it against
`meta.json`.

## Features
The 54 columns keep the original UCI order: 10 quantitative (elevation, aspect,
slope, 2 hydrology distances, roadway distance, 3 hillshades, fire-point
distance), 4 wilderness-area one-hot columns, 40 soil-type one-hot columns.

## Normalization
`x' = (x − mean_ref) / std_ref`, per feature, with population std (ddof = 0).
`std = 0` is replaced by 1 (constant columns become 0). The same mean/std is
applied to the query set. Computed in float64, stored as float32.

## Splits
- **Course split** (default): `RandomState(seed)`; `n_ref` indices drawn without
  replacement from all rows, then `n_query` indices drawn without replacement
  from the rest. Index order is kept (not sorted), matching the course
  notebook's `np.random.seed` + `np.random.choice`. Default: seed 77, 20,000 + 20,000.
- **Full** (`--full`): one shuffled permutation (seed 77); first 80 % reference,
  last 20 % query (464,810 / 116,202).

Reference and query sets are always disjoint.
