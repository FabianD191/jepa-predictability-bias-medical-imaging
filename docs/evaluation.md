# Evaluation

Run the recipes from the repository root in the [model environment](installation.md) with [prepared data](data.md). The full workflow uses `checkpoints/tap-jepa-full.pt` from [training and export](training.md). The [hosted encoder](checkpoints.md) contains only the student.

List the stages, inspect the first one and run it from the repository root.

```bash
python -m scripts.workflow list
python -m scripts.workflow show configure
python -m scripts.workflow run configure
```

Use `python -m scripts.workflow show STAGE` to list commands and `python -m scripts.workflow run STAGE` to execute them in order. Resume with `--start-index N` or select a range with `--start-index N --stop-index M` (exclusive). Run prerequisites first. Keep assertions enabled and skip completed steps when resuming, including commands that freeze a run contract.

## Order and outputs

Run stages in the order shown. Paths beginning with `checks/` are relative to `results/evaluation/`.

| Stage | Prerequisites beyond prepared data | Main output | Workload |
| --- | --- | --- | --- |
| `configure` | Full checkpoint | `results/evaluation/descriptors/manuscript.run.json` | CPU |
| `analysis-checks-configure` | Full checkpoint, analysis paths | `results/evaluation/checks/contract.json` | CPU |
| `embeddings` | configure, CT/Atlas annotations | `data/evaluation/manuscript/{embeddings,packs,token-labels}` | GPU + CPU |
| `rad-cache` | configure, RAD source files | RAD cache and embedding pack | CPU + GPU |
| `scan-probes` | embeddings, rad-cache, scan labels | `results/evaluation/{scan-probe,merlin-findings}` | GPU |
| `spatial` | ReX release, Atlas/CT annotations, configure | `data/spatial`, `data/regions`, ReX token pack | CPU + GPU |
| `localization` | embeddings, spatial | MIL heads and final-layer deletion results in `results/evaluation/{mil-localization,token-deletion}` | GPU + CPU |
| `input-deletion` | localization, analysis-checks-configure | Input vs. final-layer deletion of pathology-overlapping tokens (`checks/input-deletion/results_table.csv`) | GPU + CPU |
| `organ-state` | localization, scan-probes | Anatomy reports, Atlas organ-state scores, ReX UMAP inputs and positive-fill census | CPU |
| `acquisition` | localization | `results/evaluation/{acquisition,cooccurrence}` | CPU |
| `recurrence` | localization, spatial | `results/evaluation/recurrence` | CPU |
| `exposure` | spatial, full checkpoint | `results/evaluation/phase3*` exposure summaries and family lock | GPU |
| `directions` | exposure | Held-out teacher/student directions and gates | GPU + CPU |
| `controls` | directions | `data/controls`, `results/evaluation/control_robustness` | CPU + GPU |
| `recovery-extract` | spatial, directions | Recovery features, populations and analysis contract | GPU + CPU |
| `recovery-fit` | recovery-extract | `results/evaluation/recovery` reports, figure and LaTeX tables | CPU |
| `configuration-recovery` | recovery-fit, analysis-checks-configure, [three ViT-S checkpoints](training.md#vit-s-training) | Hidden-target recovery by loss and context size (`checks/configurations/summary/`) | GPU + CPU |
| `displacement` | controls, directions | `results/evaluation/displacement` report and verification | GPU + CPU |
| `intervention-extract` | controls, directions | Final intervention events for the fixed cohort | GPU |
| `intervention-report` | intervention-extract | `results/evaluation/interventions` reports and LaTeX tables | CPU |
| `distance-caliper` | intervention-report, analysis-checks-configure | Shared-target losses for token-disjoint regions with target-to-centroid distances differing by at most 24 mm (`checks/distance-caliper/table43.csv`) | GPU + CPU |
| `figures` | organ-state, recurrence, exposure | Exposure and Atlas/ReX organ-state panels | CPU |

The `input-deletion` pilot verifies that retaining all tokens reproduces cached features and unbatched MIL logits exactly. The `distance-caliper` stage filters only the scored losses and keeps all predictor queries.

`organ-state` fits the Atlas organ-state probes and prepares the ReX organ-state UMAP inputs. The ReX figure preparation exports embeddings and annotation overlays; `figures` renders the panels.

Spatial partitioning uses 128 Atlas and 64 ReX shards. Recovery fitting reads its job list from the run contract. Interventions reconstruct and verify the 1,994-pair cohort, then process its 181 occupied source shards. Empty spatial parts are valid and remain accounted for.

## Configuration

`configs/evaluation/` contains the analysis paths, recurrence and intervention settings, and the hashed intervention cohort. Training membership is checked against the cohort ledger packaged with preprocessing.

Run `analysis-checks-configure` once for `input-deletion`, `configuration-recovery` and `distance-caliper`. To customize paths, set `CTJEPA_ANALYSIS_PATHS` to a local copy of [analysis_checks.json](../configs/evaluation/analysis_checks.json) for all four stages. If the code, paths or production checkpoint change, use a fresh `output_root` and rerun `analysis-checks-configure`.

Use the supplied mask counts and fitting steps for full runs. Options such as `--limit` restrict the analysis to a subset.

Full evaluations require substantial GPU time and intermediate storage. Plots and tables are written under `results/`; table exporters do not edit manuscript files.

The CT-RATE probe grid follows [Wald et al. (COLIPRI), Appendix C.2](https://arxiv.org/abs/2510.15042v3). The CT-RATE-to-RAD-ChestCT label mapping follows [Buess et al. (ALO), Appendix A.2, Table 4](https://proceedings.mlr.press/v315/buess26a.html).
