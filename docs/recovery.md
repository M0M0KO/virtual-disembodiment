# Figure provenance and recovery contrasts / 图源与恢复效应

The [archive comparison](code-origins.csv) records 28 byte-identical author files and two adaptations for identifier handling and its tests. Equality identifies the archived version only. See [archived workflow](archived-workflow.md) for training and [reproduction](reproduction.md) for input requirements. Keep recordings, identifiers and checkpoints outside the repository.

Figures 1–6 are original artwork. The [overview](../figures/previews/overview.svg), [body](../figures/previews/body.svg), [refitting](../figures/previews/refit4.svg), [other targets](../figures/previews/refit5.svg) and [contrast check](../figures/previews/contrast-check.svg) are companion visualizations. They do not recover the original rendering code.

## Figure 4

Run from the checkout with NumPy installed.

    python -B scripts/check_recovery.py

The independent [implementation](../scripts/check_recovery.py) averages [current EEG MAEs](../data/panels/refit_means.csv) over five seeds. Fixed minus refitted MAE is 0.02362147 for directed and 0.01368410 for random perturbations. Their difference is 0.00993737. Seed means alone cannot establish participant uncertainty.

### Restricted input for 4C–D

    python -B scripts/check_recovery.py --csv /secure/matched.csv --sample matched --bootstrap-seed INTEGER

Replace INTEGER with a recorded nonnegative seed. Supply one CSV per sample with the exact header below.

    subset,person,seed,windows,condition,readout,target,loss

Use pseudonymous person keys and one MAE per person, seed (3101–3105), condition (directed/random) and readout (fixed/refit) for current_eeg. Match window IDs before aggregation. Repeat each person's window count across cells. Counts alone cannot verify identity. Use matched (16 people, 1,437 windows) or all_common (20 people, 2,429 windows) separately. These samples overlap.

Average seeds within person, then contrast the two recovery effects. The script reports the mean, positive count, 95% percentile interval from 20,000 participant draws with replacement and an exact two-sided sign-flip test. The original bootstrap draws have not been recovered. A new seed generates an independent interval.

### Archive check

The archived seed table contains 3,240 rows. For a private extract select current_eeg, keep directed and random, and select one subset at a time. Map the archive label all to all_common. Keep the original labels for both readouts. The other two targets and the intact condition are excluded from this contrast.

All 60 matched means across three targets, five seeds, two perturbations and two readouts agree with the public table within 1e-12. The paired check used participant-level records in the archive. No participant records are distributed here.

| Sample | People | Windows | Interaction | Exact two-sided P |
| --- | ---: | ---: | ---: | ---: |
| Matched | 16 | 1,437 | 0.00993737 | 102 / 65,536 = 0.0015564 |
| All common | 20 | 2,429 | 0.01143035 | — |

Twelve of 16 matched participants had positive interactions. The test enumerated all sign patterns of the participant contrasts. Window identity was checked using the participant, recording and forecast origin. Calibration had 1,876 unique windows from 18 people and evaluation had 2,429 from 20 other people. All five archived state arrays matched the evaluation keys in order. Selecting nonnegative donor indices recovered 1,437 windows from 16 people. Participant counts per window set agreed with all 3,240 score rows. Each of the five receipts linked the corresponding state payload and checkpoint and recorded no access to protected tests.

### Independent interval check

Use the two separate extracts described above and pass --bootstrap-seed 0 for each. This check used NumPy 2.2.6, sorted participant keys, 20,000 resamples per sample, and percentile limits. The original seed and draws remain unknown. The differences below are retained.

| Sample | Reported 95% interval | Independent 95% interval |
| --- | --- | --- |
| Matched | 0.00517 to 0.01468 | 0.00522 to 0.01464 |
| All common | 0.00852 to 0.01448 | 0.00848 to 0.01442 |

Both intervals remain above zero in each analysis. The overlapping sensitivity sample is not an independent replication.

## 中文说明

六幅原图与独立重绘分别保留。归档比对表列出 28 份相同文件及 2 份改编文件，实际执行版本仍待确认。上面的第一条命令可用公开均值复算图 4 交互效应。第二条命令需要授权的逐人配对数据，先核对窗口标识，再按人跨种子平均。主分析和敏感性分析分别运行，不能合并。归档逐人数据复核了 60 个均值、两组交互效应和主分析精确双侧检验。原表 all 对应 all_common。五个种子的评价窗口逐行一致，校准和评价参与者没有重叠。按原供体索引恢复了匹配窗口。独立复算使用种子 0，按参与者重采样 20,000 次，两组区间均高于零。原始种子和抽样序列未知，复算区间与文中数值略有差异。
