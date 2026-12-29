# InReL: six-body graph editing

A harder, longer-trained test of whether one operation on persistent interaction memory predicts a specified physical mechanism change across configurations. Five bodies form a hidden spring network and a sixth is isolated. Four graph families train the models; a fifth, with a matched degree sequence and edge count, is held out entirely.

This is a **state-observed, linear-mechanics benchmark**. Object positions and correspondence are supplied. Graphs, masses, spring constants and damping are excluded from model inputs. It does not test visual object discovery, unrestricted nonlinear physics, JEPA superiority, or robot transfer.

## What is tested

- Six response times through two seconds, 24 completed history probes, and 12 future probes in fresh configurations.
- Weakening and strengthening one selected connection: training multipliers `0.5, 0.75, 1.25, 1.5`.
- Unseen multipliers `0.625, 0.875, 1.125, 1.375`, evaluated separately from unseen topology.
- Repeating `0.75` twice versus true `0.5625` stiffness; repeating `0.5` twice versus true `0.25` stiffness. The latter also tests magnitude extrapolation.
- Two different connection edits, both orders, compared with the exact physical result and partial-edit controls.
- Wrong connections at the same requested multiplier, wrong strengths, shuffled histories, all absent connections, and an isolated-body preservation test.
- A query-conditioned direct response-change baseline with the same observations and update budget. Its parameter count differs; it is not a JEPA implementation.
- Early versus late training checkpoints on identical final worlds.

The memory is a learned 96-dimensional vector. A neural encoder pools completed observations; a learned force-linear decoder conditions on memory, current positions, and the actuator. A residual editor changes memory without seeing the query. Encoder and decoder are frozen while the editor learns paired physical response changes. The identity edit at multiplier one is imposed architecturally.

## Reproduce

Use a Python environment containing the packages in `requirements.txt`. `INREL_PYTHON` optionally selects its executable; otherwise the wrapper uses `python3`.

```bash
./run_python.sh -m unittest discover -s tests -v
./run_python.sh src/train.py prepare
./run_python.sh src/train.py all --seed 0
./run_python.sh src/train.py all --seed 1
./run_python.sh src/train.py all --seed 2
./run_python.sh src/run_evaluation.py seal
./run_python.sh src/run_evaluation.py evaluate
./run_python.sh src/assess.py
./run_python.sh src/plot_results.py
```

The long run uses 16,384 training worlds, 40,000 factual-predictor updates, 12,000 editor updates, and 12,000 direct-baseline updates for each of three seeds. Short editors receive 3,000 updates using factual checkpoints selected within the first 10,000 updates of the same training trajectory. This is an early/late comparison, not a separately tuned short schedule. Batch size is 64. Validation chooses checkpoints; final worlds cannot be generated through the evaluation entry point until the full run is sealed.

Data, checkpoints, training logs and machine-readable results are generated locally under `data/` and `results/`. They are excluded from Git. `protocol.json` records the fixed splits, controls, evaluation rules and limitations. The final seal hashes code, tests, protocol, training data and selected checkpoints before generating the two final populations of 384 worlds each.

## Interpretation

Report physical endpoint error and intervention-effect error separately. Better change predictions can coexist with inaccurate baseline dynamics. Likewise, preserved endpoint accuracy does not imply zero unintended drift, and aggregate trajectory gains need not hold at every time point.

Confidence intervals resample entire physical worlds after averaging squared errors across the three fitted seeds. They are conditional on these data and fits. The results do not identify unique physical coordinates in memory or establish generalization to arbitrary networks.

See the generated report distributed with the experiment results for measured outcomes, including failures and limitations.
