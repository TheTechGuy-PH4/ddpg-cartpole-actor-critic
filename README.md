# DDPG Continuous Control with PyTorch

**Cartpole Balance · DeepMind Control Suite · Three training seeds · Archived experiment**

A graduate-course reinforcement-learning project implementing Deep Deterministic Policy Gradient (DDPG) in **PyTorch**. The agent learns continuous actions for the DeepMind Control Suite `cartpole/balance` task using an actor–critic architecture, experience replay, and target networks.

**Recorded result:** the archived deterministic evaluation contains 10 episodes with a mean return of **999.49 ± 0.15** (population standard deviation). Training covers seeds **0, 1, and 2**; evaluation uses environment seed **10**. The evaluation code uses the final trained policy, from training seed **2**. This is one policy evaluated across ten episodes, not an evaluation averaged across all three trained policies.

Maintained by [Phillip Hogan](https://github.com/TheTechGuy-PH4). The project demonstrates neural-network implementation, continuous-control learning, experiment comparison, checkpointing, and analysis of saved results. It implements an established algorithm; it does not claim a novel learning method.

## Experiment results

Statistics below were recomputed from the committed NumPy arrays. They describe the archived experiment, not a fresh rerun.

| Training seed | Episodes | First 20 episodes: mean return | Final 50 episodes: mean return |
| --- | ---: | ---: | ---: |
| 0 | 300 | 367.42 | 968.44 |
| 1 | 300 | 327.68 | 930.82 |
| 2 | 300 | 340.86 | 935.69 |

| Deterministic evaluation metric | Recorded value |
| --- | ---: |
| Environment seed | 10 |
| Evaluated training seed, inferred from `main()` | 2 |
| Episodes | 10 |
| Mean episode return | 999.49 |
| Population standard deviation across episodes | 0.15 |
| Minimum / maximum episode return | 999.14 / 999.62 |

Training returns include exploration noise; evaluation actions have no added exploration noise. These are different measurement conditions. The results show improved training returns and consistently high returns in the recorded evaluation. They do not establish robustness across tasks, broad distribution shifts, or physical deployment.

### Learning curves

![Training return: episode-wise mean and population standard deviation across three training seeds](ddpg_results/train_learning_curve.png)

The training band represents variation across three training runs at each episode; it is not a confidence interval. The archived plotting script labels episodes with zero-based indices.

![Deterministic returns over ten evaluation episodes using environment seed 10](ddpg_results/eval_returns_seed10.png)

See the [experiment record](docs/EXPERIMENT.md) for provenance and limitations, and the [machine-readable summary](ddpg_results/results_summary.json) for full precision, individual evaluation returns, and artifact fingerprints.

## Implementation

The [training module](ddpg_cartpole_dmcontrol.py) implements the algorithm directly with PyTorch modules and optimizers, rather than calling a packaged DDPG agent.

| Component | Implementation |
| --- | --- |
| Observations | Numerical observation dictionary flattened in sorted-key order; no image input |
| Actor | Two 256-unit hidden layers with ReLU; Tanh output rescaled to environment action bounds |
| Critic | Concatenated observation/action input; two 256-unit ReLU hidden layers; scalar Q-value |
| Critic objective | Mean squared error against a target-network Bellman target |
| Actor objective | Negative mean critic value for the actor's actions |
| Replay | Circular NumPy buffer; randomly sampled mini-batches |
| Target networks | Initial weight copies followed by Polyak soft updates |
| Exploration | Initial uniform random actions, then clipped policy actions with Gaussian noise |
| Device | CUDA when available, otherwise CPU; original training device not recorded |
| Checkpoints | PyTorch state dictionaries for actor, critic, and both target networks |

### Default configuration in the archived source

| Parameter | Value |
| --- | --- |
| Environment | `cartpole/balance` |
| Training seeds | 0, 1, 2 |
| Episodes per training seed | 300 |
| Maximum steps per episode | 1,000 |
| Replay capacity | 1,000,000 transitions |
| Batch size | 128 |
| Actor / critic learning rates | 0.001 / 0.001, Adam |
| Discount factor | 0.99 |
| Target update coefficient | 0.005 |
| Random-action threshold | `total_steps < 1000` (999 initial random actions) |
| First update | Step 1,000 |
| Update schedule | 50 gradient steps every 50 environment steps |
| Exploration standard deviation | Linear decay from 0.20 to 0.05 over episodes |
| Evaluation | 10 episodes, environment seed 10, no added action noise |

These defaults agree with the recorded episode counts and seed filenames. Original dependency versions, hardware, and invocation arguments were not saved in a run manifest.

## Inspect the existing results

Only NumPy is needed to validate and summarize the archived arrays. Run commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python scripts/summarize_results.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

The script checks array shapes, finite values, and agreement of the saved training mean/std with the individual runs. It prints JSON without changing the artifacts. To regenerate the checked-in summary:

```bash
python scripts/summarize_results.py --output ddpg_results/results_summary.json
```

## Run training and plotting

Install the remaining dependencies in the activated environment:

```bash
python -m pip install torch matplotlib dm-control
python test_env.py
python ddpg_cartpole_dmcontrol.py
python plot_results.py
```

`test_env.py` is a ten-step environment smoke test, not an algorithm correctness test. Training runs all three seeds sequentially, saves their weights and returns, and evaluates the last trained agent. It writes into `ddpg_results/` and **overwrites matching archived filenames**; use a separate clone for new experiments if you want to retain the original artifacts. The plotting script can also regenerate figures directly from the committed arrays without training.

Dependencies are intentionally described as unpinned: the original environment versions were not recorded. These installation commands are setup guidance, not a guarantee of exact reproduction of the historical run.

## Repository guide

| Path | Purpose |
| --- | --- |
| `ddpg_cartpole_dmcontrol.py` | Networks, replay buffer, DDPG updates, training, evaluation, weight persistence |
| `plot_results.py` | Training mean/std and evaluation figures from saved arrays |
| `test_env.py` | Environment loading and random-action smoke test |
| `scripts/summarize_results.py` | NumPy-only artifact validation and result summary |
| `ddpg_results/` | Three checkpoints, per-seed returns, aggregate arrays, figures, and summary |
| `docs/EXPERIMENT.md` | Measurement definitions, provenance, limitations, and verification scope |
| Root assignment PDF | Retained course-assignment context |

## Scope and limitations

- This is state-based reinforcement learning in simulation. It does not demonstrate camera-based perception, unsupervised visual learning, or sim-to-real transfer.
- Evaluation covers one trained policy and one environment seed sequence. Ten episodes are not ten independent training runs.
- The training target treats every `time_step.last()` as terminal and ignores the environment discount. Distinguishing time-limit truncation from terminal transitions is a future algorithm review item.
- Checkpoints contain network weights, not optimizer/replay/RNG state for exact training continuation.
- Seeds are set for Python, NumPy, PyTorch, and the environment; deterministic kernels and the original software/hardware environment are not recorded.
- No random-policy baseline, algorithm ablations, or comparisons with other continuous-control algorithms are included.

## References

- Lillicrap et al., *Continuous Control with Deep Reinforcement Learning* (2015 preprint; ICLR 2016).
- Tassa et al., *DeepMind Control Suite* (2018).

The retained assignment and external works remain their respective authors' material. No new license is assigned by this documentation update.
