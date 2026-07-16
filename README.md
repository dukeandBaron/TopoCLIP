# TopoCLIP

TopoCLIP is a research prototype for unsupervised multi-view 3D representation
learning with frozen CLIP image features, topology-aware embeddings, and
multi-head training objectives.

## Scope and status

This repository contains source code and portable configuration only. It does
not include datasets, checkpoints, experiment logs, or personal machine paths.
The code is released as a research prototype; reproduce and validate results
in your own environment before relying on it.

## Installation

Create a Python environment, install a PyTorch build appropriate for your CPU
or CUDA runtime, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` installs OpenAI CLIP from its public upstream repository.

## Dataset layout

Provide a root directory organized as follows:

```text
DATA_ROOT/
  class_name/
    train/sample_id/view00/*.png
    train/sample_id/view01/*.png
    train/sample_id/view02/*.png
    train/sample_id/view03/*.png
    test/sample_id/view00/*.png
    ...
```

No dataset is redistributed by this repository. Ensure you have the right to
use any images or derived data before training.

## Training

Set the dataset path explicitly; the repository intentionally stores no local
path:

```bash
python train.py --data-root /path/to/DATA_ROOT
python train_gpu.py --data-root /path/to/DATA_ROOT
```

Alternatively, set `TOPOCLIP_DATA_ROOT` before running either command.

## Repository hygiene

Checkpoints, datasets, experiment outputs, environment files, and editor
metadata are ignored by Git. The default configuration contains a placeholder
dataset root and must be adapted locally.

## License

Released under the [MIT License](LICENSE).
