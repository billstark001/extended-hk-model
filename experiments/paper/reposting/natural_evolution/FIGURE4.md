# Reproduce Figure 4

Starting with no observations, follow [FROM_SOURCE.md](FROM_SOURCE.md) for the complete simulate/primary-analysis/bridge-collection/analysis/render chain. The commands below instead preserve the existing archived source identities.

`plot_cluster_and_repost_revised.py --compact --bridge-schematic <PDF>` renders Figure 4 (a–d), plus retained activity and bridge figures. It reads completed paper statistics and the authenticated derived bridge tables. It starts no simulations, bridge acquisition or per-run bridge analysis. Omitting `--compact` retains the earlier six-panel layout for compatibility. The original `plot_cluster_and_repost.py` remains a separate figure entry point.

### Figure layout and retained assets

The command below uses a separately exported schematic PDF and its same-stem SVG. This vector composition needs `pypdf` and Poppler's `pdftoppm`; it preserves vector graphics in the PDF and SVG and reads the same scientific inputs as the full figure.

The main figure shows the schematic as (a), O/P stock as (b), O/P continuous qualification as (c), and terminal peaks as (d). The lower-row canvas is 13.8 by 3.25 inches, with the existing font sizes. It keeps the original full figure under `cluster_and_retweet_revised_full`, its activity panels under `reposting_opinion_activity`, and the existing policy-separated U/O/P bridge supplement. All scientific source tables retain their original definitions and include the channels and metrics omitted from the compact main figure.

The adopted Figure 4 uses the schematic exported with the maintained [`illustrations/config/paper-202605.json`](../../mechanisms/pathway_formation/illustrations/config/paper-202605.json), with outputs under `E:/ResearchData/ehk/original/20261211/figure4`. Export its schematic PDF/SVG to that directory's `schematic/` subdirectory using the [SVG export workflow](../../mechanisms/pathway_formation/illustrations/README.md#export) before running the complete command below.

For later schematic layout edits, use `--recompose --bridge-schematic <PDF> --output <existing-output-directory>`. This mode verifies the saved quantitative PDF/SVG against the existing receipt and recomposes only the main figure. It updates schematic/composite hashes and dimensions without opening statistics databases or the bridge-analysis archive; full, activity and bridge supplement assets remain unchanged. Add `--redraw-quantitative` when the lower-row presentation also changes. This verifies and reads only the saved terminal-count and bridge-summary CSVs, then redraws the same values. In the compact main figure, O/P curves and error bars are offset by -/+ .004 in p units to separate overlapping quartile bars; the axis ticks still show the original repost probabilities.

### Reproduce Figure 4 on this machine

Run from the model checkout. Both supplied folders contain `stats-v3.sqlite`. The three explicit analysis IDs pin compatible completed statistics. The eight duplicate early-validation records in `primary` were removed on 2026-11-29; all 24,566 formal records remain byte-for-byte unchanged. The [cleanup record](../../main_scan/README.md#primary-statistics-cleanup-on-2026-11-29) maps the old and current database hashes and the eight replacement identities. All three source origins are selected explicitly.

```powershell
Set-Location 'D:/Research/extended-hk-model'
$Figure4Python = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$Figure4Output = 'E:/ResearchData/ehk/original/20261211/figure4'
& $Figure4Python -X utf8 -m experiments.paper.reposting.natural_evolution.plot_cluster_and_repost_revised `
  --database 'E:/ResearchData/ehk/original/20261127/data1/stats-v3.sqlite' `
  --database 'E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite' `
  --origin original-data1 --origin original-data2 --origin original-data3 `
  --analysis-id e32a24899e6bb8f6c098bb1ad4fca71dcb31fde2af34a78fe0e76f390417094f `
  --analysis-id 877fd174178964f17d50daa03bb075e82405ae38ed09496013cab5769abe9edd `
  --analysis-id e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e `
  --bridge-analysis 'E:/ResearchData/ehk/original/20261129/bridge-six-point-v2/analysis-recovered-20261129' `
  --compact --bridge-schematic "$Figure4Output/schematic/figure4_bridge_mechanism.pdf" `
  --output $Figure4Output
if ($LASTEXITCODE -ne 0) { throw 'Figure 4 rendering failed' }
```

The main stem is `cluster_and_retweet_revised`; the supplement stem is `bridge_dynamics_by_policy`. Each has PDF/PNG/SVG exports. The main stem also has terminal-count, activity and bridge-summary CSV tables and a JSON receipt recording source identities, coverage, weights and rendered-file hashes. `--preview --output <directory>` retains an explicit incomplete six-panel layout; it accepts no source selection and reads neither statistics nor bridge inputs.

### Display and statistical units

Figure 4(d) retains the terminal-peak statistics and scope: StructureM9 history=0 and OpinionM9 history=0/2/6, with each selected run equally weighted. In the retained six-panel figure, a–c contain these terminal results and the activity measurements. Its panel b pools policies within each pathway/repost group and retains between-run population SD; its panel c retains the existing moving-curve algorithm and band. Those history counts differ between policies. The activity figure remains an exported asset and is not inserted in the paper.

Figure 4(b,c) and the retained six-panel figure's d–f use only the [fixed bridge study](README.md): six parameter cells, history=0, the four specified p values and original repeats. The line is the weighted empirical **median of per-simulation summaries**; error bars show Q1–Q3, describing between-simulation spread rather than a confidence interval. There are no individual-run dots or aggregate markers. For the stock panel, each simulation's summary is its time-averaged bridge count, rather than an instantaneous count. The across-simulation median does not change that within-run definition.

The main figure pools OpinionM9 and StructureM9 with equal total weight for each policy-by-parameter-cell stratum (12 strata). Valid simulations have equal weight within each stratum. The supplement keeps the policies separate, each with equal weight for its six cells. Missing support in any required stratum makes that aggregate unavailable; it does not change the target mixture. This pooling recomputes the mixture from run summaries, rather than averaging the two policies' medians or quartiles. U/O/P retain their overlapping bridge qualification meanings and channel colors; policy pooling does not merge or sum these channels.

The first union-epoch H=128 window and known-onset, holder-balanced RMST through 16 native rounds retain the original unknown and censoring rules. The retained full layout's panel e uses solid loss and dashed regeneration lines. The respective rates remain per 1,000 active and seen-inactive holder-rounds, so their denominators differ. Figure 4(b) uses a log y axis fitted to the displayed Q1–Q3 range with padding; its lower limit is positive when all displayed quartiles are positive. Actual zero quartiles instead retain a zero-preserving symmetric-log axis. The supplement uses one shared stock range for both policies. The retained turnover panel uses its zero-preserving symmetric-log axis. Unsupported estimates break a line; they are never plotted as zero. Coverage and missingness are recorded in the bridge-summary CSV and receipt, including the one certified unavailable slot among the 576 selected runs.

The retained six-panel rendering was validated on 2026-11-29 with 36,854 terminal/activity source records and 575/576 bridge records. It produced all six figure exports and three CSV tables without rendering warnings. All 144 bridge summary rows were estimable under the existing missing-support rules. PNG layouts were inspected and generated figure/table hashes matched the receipt. No native data were collected or per-simulation bridge estimators rerun during this validation.

The adopted four-panel Figure 4 was rendered and visually checked on 2026-12-11. Recomposition from the saved small summaries preserved all terminal proportions, bridge medians and quartiles, and source-table hashes. The renderer tests passed 27 tests and six subtests; Ruff passed. The main PDF is 13.55 by 6.01 inches before scaling to the paper's text width.

After the eight-record cleanup, the earlier full rendering was rerun using the new primary database SHA256. All three scientific CSVs were byte-identical to their pre-cleanup exports; those receipts record the new database hash and each stock axis's scale, limits and ticks. The retained full stock range is approximately 45–145; both supplementary stock panels share approximately 31–160. Both PNG layouts were inspected. At that validation, the related suite passed 78 tests and both renderer files passed mypy. The cleanup record links the independent machine validation.

The source paths and source hashes in frozen manifests remain historical producer identities. Current module paths do not replace those keys. This guide renders existing observations; corrected-rule dynamics and the proposed exposure-timing experiment require new datasets. Historical F-drive references in source receipts do not identify the current archive mount.
