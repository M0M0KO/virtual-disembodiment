# Retrospective training and the development atlas

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

## Input contract

Use a private, disposable Linux copy outside synced folders. Start with [DOSE-I v1](data-availability.md), follow the provider's terms, and keep all recordings, IDs, roles and checkpoints private. Place metadata.zip, data.zip and static.zip under data/raw/dose_i/18483292/. In data/manifests/sources.json provide a jobs array with exactly three dose_i entries. Each needs dataset (dose_i), relative_path (e.g. dose_i/18483292/data.zip), bytes, checksum_algorithm and checksum copied from the publisher. Intake verifies the archive set, sizes and digests before reading metadata.

## Training interface

Install the retrospective extra (pip install ".[retrospective]") including the appropriate CUDA build of PyTorch. Use an empty results directory and a site-approved absolute VIRTUAL_GPU_LOCK shared by all cooperating workers on the allocated device. Training uses POSIX locks. The following commands illustrate **one** retrospective trial. Use the authorized trial arguments and verify the generated participant roles against the frozen assignment before fitting.

```bash
python scripts/prepare_retrospective.py --output results/run
python scripts/fit_retrospective.py --run-root results/run --output results/run/trial --kind coupled --seed 3101
python scripts/fit_suite.py --run-root results/run --spec "$PRIVATE/spec.json" --output results/run/suite-trial
```

The third command is a separate extended trial with its own approved specification. See [configuration](../configs/retrospective.json), [training](../src/virtual_disembodiment/training.py), [suite](../src/virtual_disembodiment/suite_training.py) and [baselines](../scripts/run_baselines.py). Trial defaults do not establish the full historical grid. This path supplies no test release, participant roles or weights.

## Five development figures

Use the [figure environment](../src/visualization/atlas/requirements.txt) separately. The original development atlas needs the authorized tables directory alongside source_data and analysis-summary.json. From the repository root run:

```bash
python atlas/dev_results_atlas.py render --tables "$PRIVATE/tables" --output "$PRIVATE/new-atlas/completion.json"
```

Choose an absolute private path with a new output directory. The renderer reads existing summaries without fitting models. Check completion.json and qa/audit-status.json. The port adjusts title spacing and places association statistics below their panels. It omits copying the original inputs and the identity key. Keep all outputs private. The five figures cover recovery, consistency, organization, forecast horizons and exploratory associations. Their numbering is specific to the development atlas and cannot be used as a manuscript figure map.

## 中文

从数据提供方按许可取得三份原始压缩包，用发布方给出的大小与校验值登记清单。先核验参与者划分，再按原试验参数运行。扩展训练另需原规格。五张开发图可从已授权的归档表重绘，图号仅用于开发图集。输入、映射、模型和含个体信息的输出均不随代码发布。

The three audit_*.py tools in atlas are unmodified [nature-skills scripts](https://github.com/Yuan1z0825/nature-skills/tree/6ea4342e58661a1947bf598a93a4076214a8d8e8/skills/nature-figure/scripts) from Yuan1z0825/nature-skills, under [Apache 2.0](../src/visualization/atlas/LICENSE-Apache-2.0.txt). These replace the older QA helpers.

## Reconstruct the bounded primary search

Run `python scripts/plan_trials.py /private/new-screen` to write an index and individual specifications. The archived comparison covers six recurrent or transformer families and six nonrecursive alternatives. Six candidates per family across three screening seeds give 216 specifications. These are planned fits, not completion counts. The larger historical Cartesian search was retired.

For original-engine trials append the index entry’s fit_options array to the fit_retrospective.py argument list after --run-root and --output. Use fit_suite.py --spec for suite entries. Keep the original logical batches and the initial coupled transformer pilot's microbatch of 8, with 32 for subsequent pilot trials. Check for an existing matching fit before allocating resources.

After obtaining approved selection scores, run `python scripts/plan_trials.py /private/new-final --scores /private/scores.json`. Key the JSON by index id, candidate hash and string seed, then supply selection_scores.neural_crps. The lowest mean across the three seeds wins, breaking ties by configuration hash. The 24 new specifications exclude already screened seeds. Keep scores and trial outputs private. This does not release protected evaluation or downstream analyses.

## 主比较训练清单

离线导出 12 个模型族、各 6 个候选和 3 个筛选种子的 216 份规格。用原选择集分数选出各族配置后，仅补两个新种子，共 24 份。命令不训练、不提交任务，缺分数时不能生成后续清单。
