# InReL-Edit

**Learning Physical Changes as Latent Operations**

InReL-Edit studies whether a learned operation on persistent memory can reproduce the effects of a physical change across different configurations. It is part of **InReL — Interventional Representation Learning**.

In this controlled simulation, the model observes interactions with four bodies connected by two hidden springs. It learns a memory of their responses, then learns to edit that memory to represent disconnecting a selected pair. A frozen predictor uses the edited memory, current geometry, and a new force command to predict the resulting motion.

## Model

```text
Observed probe histories ── encoder E ──> persistent memory m
Memory m + selected pair ── editor T ──> edited memory m'
Memory m' + current geometry + force ── frozen decoder D ──> responses
```

- **Encoder:** compresses eight interaction trials into a 32-dimensional memory.
- **Decoder:** predicts displacements at three time horizons using learned response matrices. Linearity in applied force is imposed by the architecture.
- **Editor:** applies a learned residual change to memory. It receives the selected pair but no future query, query geometry, or post-intervention history.

Training has two stages. First, the encoder and decoder learn factual responses from measured interactions. Both are then frozen, and the editor learns from matched intact/disconnected outcomes. One edited memory is reused across eight independently arranged query trials.

## Setup

The reference run used Python 3.12 and CPU PyTorch with two compute threads. Bash and GNU Make are required for the commands below; a GPU is not required. Python dependencies are pinned in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/HadushHailu/InRel-Edit.git
cd InRel-Edit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

The suite contains 36 tests covering simulation, observation and unit contracts, model information flow, frozen-decoder gradients, and evaluation metrics. To use an existing Python environment:

```bash
INREL_PYTHON=/path/to/python make test
```

## Reproduce the experiment

From a fresh checkout with dependencies installed:

```bash
make reproduce
```

This runs the tests, generates training/validation data, fits all three model seeds, evaluates validation, seals the recipe and checkpoints, generates final test worlds, evaluates both layout protocols, and renders result plots. The command refuses to run when a final seal or final-test data already exists.

The same stages can be run individually, in order:

```bash
make prepare
make train
make validate
make seal
make generate-test
make evaluate
make plots
```

The full recipe uses 1,024 training worlds, 192 validation worlds, and 256 held-out worlds, with model seeds 0, 1, and 2. Each seed receives **12,000 factual training steps**, **2,500 learned-editor steps**, and **2,500 reset-control steps**. The Makefile passes these budgets explicitly; calling `src/train.py factual` directly without `--steps 12000` uses the earlier 4,000-step development default.

Generated artifacts appear in:

- `data/`: measured datasets, including paired `test.npz` and `test_ood.npz` populations.
- `results/seed_*/`: factual, learned-editor, and reset checkpoints and training logs.
- `results/evaluation_*.json` and `.npz`: aggregate scores, confidence intervals, and per-world evaluation arrays.
- `results/seal.json`: hashes of the recipe, source, datasets, and checkpoints frozen before final-test generation.
- `results/latent_edit_results.*` and `latent_edit_example.png`: result figures.

Verify an existing run's pretest seal with:

```bash
bash run_python.sh src/seal.py verify
```

Use a separate checkout for a new experimental variant. Define its protocol and final-test policy before inspecting its final outcomes.

## Reference results

The original study reported the following error in predicting the **change caused by a physical disconnection**. Values are coordinate RMSE in image pixels, pooled over three fitted seeds and 256 held-out worlds; lower is better.

| Query layouts | Unchanged memory | Learned edit | Error reduction |
|---|---:|---:|---:|
| New-world layouts | 0.1836 | 0.0663 | 63.9% |
| Rotated queries | 0.1836 | 0.0702 | 61.7% |

Wrong-pair edits, shuffled memories, and a separately trained mean-memory reset performed worse. Prediction accuracy on the unaffected pair was preserved, but repeated edits, reversing edit order, and editing absent connections produced measurable response drift.

These are reference measurements from the original study. Datasets and pretrained checkpoints are not distributed in this repository; the commands above generate and fit them. The two layout evaluations share the same physical worlds. Confidence intervals resample whole worlds and are conditional on the fitted seeds and shared training population.

## Scope and limitations

- **Perception is scaffolded:** a fixed known-color algorithm extracts four entity centroids from rendered RGB images. Object discovery and correspondence are supplied.
- **Physics is restricted:** linearized 2D dynamics, two disjoint spring links, calibrated force commands, and probes reset to rest.
- **Intervention supervision is paired:** training provides matched outcomes before and after the requested physical cut.
- **Composition has limits:** both-cut states occur in factual training, although compositions of learned edit operations are not used to train the editor.
- **Rotation is a limited shift:** global query rotations change, but square symmetries and overlapping local spring directions prevent a claim of wholly disjoint geometric support.

The results support an approximate, reusable latent operation in this physical family. They do not establish unique causal latent variables, autonomous mechanism discovery, superiority to JEPA, or real-robot transfer.

## Repository layout

```text
src/
  data.py                 Simulator and image-derived measurements
  models.py               History encoder, response decoder, and editors
  train.py                Factual/editor training and data preparation
  evaluate.py             Controls, metrics, and world-bootstrap summaries
  seal.py                 Pretest freezing and artifact verification
  plot_results.py         Result plots
tests/                    Implementation and contract tests
diagnostics/              Exploratory geometry analysis and plotting
protocol.json             Runtime configuration and experimental protocol
requirements.txt          Pinned Python dependencies
run_python.sh             Python launcher and CPU thread settings
Makefile                  Checks and reproduction commands
data/                     Generated datasets; ignored by Git
results/                  Generated models and results; ignored by Git
```

Paper sources, research notes, and preserved reference artifacts may be kept locally in `paper/`, `docs/`, and `reference/`. Those directories are excluded from Git and are not present in a fresh clone. This README is the public project guide.
