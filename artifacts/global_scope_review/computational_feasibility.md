# Computational feasibility

## Repository hardware assumptions

The repository documents an Intel i7-14700KF, 32 GB RAM, AMD RX 7800 XT, CPU-only project PyTorch, and previously limited disk headroom. Estimates below are design-class estimates, not executed benchmarks.

## Interpretable indices (M3)

Proposed scope: 6 economic geographies, 15 foreign macrostrata plus 10 U.S. states, 9 crop years, approximately 25–35 active weeks/cycles, 4 core indices, and HLS optical bands at 30 m.

All corn pixels cannot be downloaded or stored locally. Roughly 200 million global maize hectares would correspond to more than two billion 30 m cells per observation before clouds and repeated acquisitions. Repeated weekly storage would be prohibitive. The feasible design is server-side compositing and reduction over crop support, exporting only subregion-week summaries and coverage diagnostics.

Expected storage classes:

- raw scene archive: not locally feasible and not proposed;
- server-side derived summaries: tens to hundreds of MB including diagnostics;
- deterministic sampled-grid extracts: low tens of GB only if a bounded pilot proves necessary;
- compute: high Earth Engine/HLS reduction workload, executed in country/season batches with quotas and retry manifests.

## Prithvi (M4)

Initial planning envelope—not a chosen hyperparameter:

- 15 foreign macrostrata + 10 U.S. states;
- 8–16 deterministic patches per stratum-week after a target-blind variance/coverage pilot;
- approximately 25 active weeks × 9 years;
- about 45,000–90,000 patch-time observations before cloud exclusions;
- 768-dimensional float32 embedding storage: approximately 0.14–0.28 GB, before metadata and alternate layers;
- input chips and caches: tens of GB, depending on bands and temporal stack;
- GPU runtime class: hours to low days on a compatible CUDA accelerator; CPU-only runtime: likely days to weeks.

The AMD RX 7800 XT is not a verified accelerator for the repository's current CPU-only PyTorch stack. M4 therefore requires either a validated ROCm/DirectML path, a compatible remote GPU, or acceptance of a long CPU pilot. No GPU job was run.

## Decision

- M3 broad server-side aggregation: feasible with batching and quota diagnostics.
- Local all-pixel M3: infeasible.
- M4 stratified patches: conditionally feasible.
- All-pixel Prithvi: rejected.

Patch count, scale, and batch size must be frozen from target-blind coverage/compute pilots, never predictive results.
