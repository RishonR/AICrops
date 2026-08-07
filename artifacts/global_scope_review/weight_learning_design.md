# Weight-learning design

## Primary fixed weights

The confirmatory primary specification uses fixed pre-study priors:

`w_i^production = mean_production_i(2013/14..2015/16) / sum_j mean_production_j`

`w_i^export = mean_TY_exports_i(2013/14..2015/16) / sum_j mean_TY_exports_j`

The source must be the checksum-frozen December 2016 PSD archive. The current revised PSD inventory is feasibility evidence only. Production and export aggregates remain separate.

## Fixed versus lagged annual weights

| Design | Scientific properties | Operational decision |
|---|---|---|
| Fixed pre-study | Zero future leakage, simple audit, stable interpretation; ignores structural change. | **Primary.** |
| Lagged annual as-of | Adapts to Brazil/Ukraine structural shifts; requires exact publication/revision ledger at every origin. | Secondary only after an as-of availability ledger passes. |

Final realized 2017–2025 production or exports must not weight contemporaneous historical satellite features.

## Constrained learned adjustment

Exploratory candidate:

`w_i = softmax(log(w_i^0) + delta_i)`

Constraints:

- estimate `delta` inside each training fold only;
- no future/test observations;
- ridge penalty selected within training data;
- enforce `abs(delta_i) <= log(1.5)`, limiting pre-normalization multiplicative adjustment to `[2/3, 1.5]`;
- no country addition/deletion;
- compare with fixed-weight primary and report instability;
- one adjustment family at a time—production and export priors are not blended.

## Alternatives

1. Bounded multiplicative adjustment: most interpretable learned option.
2. Hierarchical shrinkage: attractive but too parameter-rich for approximately 242 origins unless reduced to two or three regional groups.
3. Ridge-penalized country coefficients: allows signs inconsistent with economic priors and is secondary.
4. Fixed aggregate plus separate country features: preferred low-dimensional alternative because it preserves identity without learning weights.

## Policy

Learned weighting is exploratory and cannot determine confirmatory geography. With 242 origins, the primary conclusion must stand under fully fixed weights.
