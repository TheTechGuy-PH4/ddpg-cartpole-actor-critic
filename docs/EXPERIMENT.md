# Archived experiment record

## Provenance

The source and raw result artifacts reviewed for this record are preserved at commit `a3868c38d38b28bb4dff2f00175a5a1f446dfc7d`. This documentation update reports existing measurements; it does not replace the training implementation, checkpoints, arrays, or figures with a new run.

The repository is a course-assignment implementation of an established continuous-control algorithm. The retained assignment provides academic context. Repository history and source inspection do not establish which individual source lines may have originated from course material or other assistance, so no exclusive original-algorithm authorship is claimed.

There is no original run manifest binding the saved arrays to a particular checkpoint, software environment, or source revision. The committed source establishes the intended workflow; filenames and array lengths establish the archived artifact structure. The seed-2 attribution of evaluation is inferred from `main()` retaining the final agent in the loop over `[0, 1, 2]`, rather than from metadata embedded in the evaluation array.

## Measurement definitions

- An episode return is the sum of environment rewards over that episode, with a loop cap of 1,000 steps.
- Each training array contains 300 episode returns. Training exploration noise decreases over episodes; evaluation uses deterministic policy actions with no added noise.
- The early training summary averages episodes 1–20; the late summary averages episodes 251–300. These windows summarize noisy training, not a separate evaluation sweep.
- The training figure uses the episode-wise mean and population standard deviation across three seeds (`ddof=0`). The shaded band is not a confidence interval.
- The evaluation array contains ten returns from an environment initialized with seed 10. The environment is reset between episodes without being reconstructed or reseeded each time.
- Evaluation standard deviation is population standard deviation across those ten episodes, not across trained policies.
- The summary script promotes values to float64 for scalar summary calculations. Small differences from float32 reductions are rounding effects; README values are rounded to two decimal places.

## Artifact inventory

| Artifact | Recorded content |
| --- | --- |
| `train_returns_seed0.npy`, `train_returns_seed1.npy`, `train_returns_seed2.npy` | Three float32 vectors, each shape `(300,)` |
| `train_mean.npy`, `train_std.npy` | Float32 vectors, each shape `(300,)`; agree with per-seed reductions |
| `eval_returns_seed10.npy` | Float32 vector, shape `(10,)` |
| `ddpg_cartpole_seed0.pth`, `ddpg_cartpole_seed1.pth`, `ddpg_cartpole_seed2.pth` | Archived checkpoint files; saving code stores four network state dictionaries |
| `train_learning_curve.png`, `eval_returns_seed10.png` | Existing figures produced from the saved arrays |
| `results_summary.json` | Recomputed numerical summary and SHA-256 fingerprints of the six numeric input artifacts |

## Validation performed for this publication update

The six numeric arrays were loaded with pickle disabled. Shapes and finite values were checked; saved episode-wise means and standard deviations were compared with reductions over the three training runs. The summary script was checked for reproducible JSON output and exercised with inconsistent and non-finite input artifacts. README relative file links and reported rounded results were checked against the repository inventory and summary.

This update did not rerun training, load or execute archived checkpoint weights, or establish physical behavior. The checkpoints' presence and serialization code are evidence of the saving workflow, not fresh checkpoint validation. No new training-performance claim is made.

## Interpretation and future work

All three archived training runs show higher late-window returns than early-window returns. The saved evaluation is consistent with strong performance on the tested balance task and initialization sequence. The record supports a bounded simulation experiment rather than a broad generalization or production-readiness claim.

Useful future extensions are to evaluate every trained policy over several environment seeds, compare with a random-policy baseline, record loss/gradient diagnostics, and save configuration, versions, hardware, timing, and artifact provenance per run. Review discount/truncation handling before interpreting any new run as algorithmically equivalent to a corrected implementation. Save optimizer, replay-buffer, RNG, and progress state if exact training resumption is required.
