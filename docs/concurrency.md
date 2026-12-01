# Execution concurrency

All model-repository execution CLIs use `--concurrency N`; Python scheduling APIs, status records and progress estimates use `concurrency`. There is no alias named `--workers` and no repository-imposed upper bound. The setting must be a positive integer; 12, 16 and larger values use the same execution path. Study-specific defaults remain unchanged.

Concurrency limits simultaneous tasks or native processes. It does not change task IDs, initialization seeds, sampling counts, model parameters or stopping rules. Each paired recommendation task runs its own arms sequentially while other initial-state groups can execute concurrently. Native single-process thread settings, such as `GOMAXPROCS=1`, remain separate from process concurrency.

The scheduler also binds its actual concurrency to a supplied `Progress` monitor. Paired studies and the two parallel metric collectors declare their complete task order and own a heartbeat, so ETA updates during long tasks. ETA remains pending during genuine warmup or when remaining costs are unknown; a serial default must not mask an otherwise observed parallel campaign. Updating these files does not hot-load the change into an already running Python process.

For example, recommendation sensitivity uses `--concurrency 12`, the three-version simulator audit uses `--concurrency 12`, and canonical metric alignment uses `--concurrency 12`. Use one scheduler per dataset. Two independent schedulers each set to 12 may together start up to 24 tasks.

The standard library's `max_workers` keyword and external native solver wire fields keep their actual interface spelling. The historical `CampaignProtocol.max_native_workers` field is retained solely to decode authenticated frozen manuscript plans; it is not an active scheduling limit. Existing frozen files and scientific receipts are not rewritten by this change.

Source-bound studies may require a new output directory after this interface change. The simulator audit records actual concurrency in its frozen timing context; keep that context unchanged when resuming a given study. Parallel execution timings describe the corresponding concurrent machine load, not isolated per-process performance.
