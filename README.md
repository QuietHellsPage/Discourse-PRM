# Discourse PRM

Discourse PRM is a baseline process reward model for mathematical reasoning. Given a
problem, the preceding solution steps, and a candidate step, it classifies the candidate
as incorrect (−1), neutral (0), or correct (+1).

## Installation

The working setup is local execution with Python 3.13, `uv`, and
`make`. Install the locked dependencies from the repository root.

```sh
make install
```

## CPU demo

The demo runs offline after installation. It trains a small Qwen model for one update
on synthetic data and evaluates it on a separate problem.

```sh
make demo
make results OUTPUT_DIR=outputs/demo
```

For the test problem “What is 2 + 2?”, the candidate step “The answer is 4.” has the
reference rating `+1`. The demo records test metrics in `outputs/demo/results.json`.

```json
{
  "global_step": 1,
  "test_metrics": {
    "test_accuracy": 0.3333333333333333,
    "test_f1_macro": 0.16666666666666666
  }
}
```

## Baseline experiment

The experiment uses the Phase 2 splits of PRM800K and adapts the text backbone of
Qwen3.5-0.8B-Base with LoRA. Validation problems are held out from the training split.
Preparation keeps rated, unflagged candidates whose input, including the preceding
context, fits within the default limit of 512 tokens.
[PRM800K dataset](https://huggingface.co/datasets/tasksource/PRM800K),
[Qwen3.5-0.8B-Base model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base).

```sh
make prepare
make train ARGS="--prepared-data data/prepared"
make evaluate ARGS="--prepared-data data/prepared"
make results
```

The first run downloads the dataset and model. A GPU access is recommended for the default
10,000-step experiment. `experiment.toml` defines the data, model, and training settings.
Pass `CONFIG=path/to/experiment.toml` to use a different configuration file.

Training selects the checkpoint with the highest validation macro F1 and reports accuracy
and macro F1 on the test split. It saves the selected adapter and tokenizer to
`outputs/experiment/best/` and the metrics and training history to
`outputs/experiment/results.json`. `make evaluate` reloads the saved adapter and prints
the test metrics. If you change the output directory in the configuration, pass the same
directory to `make results` as `OUTPUT_DIR`.

## Repository layout

| Path                               | Contents                                                |
| ---------------------------------- | ------------------------------------------------------- |
| `src/discourse_prm/cli.py`         | Command-line interface                                  |
| `src/discourse_prm/data_loader/`   | Dataset loading, splitting, processing and tokenization |
| `src/discourse_prm/models_loader/` | Model construction and adapter loading                  |
| `src/discourse_prm/train.py`       | Training and evaluation                                 |
| `tests/`                           | Data, training, and error-handling tests                |

## Checks

Run `make check` for linting, formatting, type checking, and tests. Run `make test` for
the tests alone.

## Use of generative AI

Generative AI was used to refine this README, to implement the small demo run and to write the code that converts the
dataset into the format used for training.
