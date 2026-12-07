<div align="center">

[![Python](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CIARP 2026](https://img.shields.io/badge/CIARP-2026-4b8bbe)](#citation)

[![Paper](https://img.shields.io/badge/Paper-Springer%20LNCS-0a5ca8)](https://doi.org/10.1007/978-3-032-43214-8_24)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Domain-Specific Encoders Don't Always Win: Parameter-Efficient Adaptation of Compact VLMs to Medical Imaging

[Matheus Mattioli](https://orcid.org/0009-0008-8835-3201), [Jurandy Almeida](https://orcid.org/0000-0002-4998-6996)

Intelligent Systems and Data Science Laboratory (LaSID), Federal University of São Carlos (UFSCar), São Carlos, SP, Brazil

</div>

This repository contains the code and experiment configurations for our CIARP 2026
paper. It benchmarks compact (~2B-parameter) vision-language models (VLMs) combined
with parameter-efficient fine-tuning (PEFT) methods for Medical Visual Question
Answering (Med-VQA).

## Table of Contents

- [Abstract](#abstract)
- [Method](#method)
- [Setup](#setup)
  - [Install dependencies](#install-dependencies)
  - [Setup environment variables](#setup-environment-variables)
- [Usage](#usage)
  - [TL;DR](#tldr)
  - [Overview](#overview)
  - [Running a single experiment](#running-a-single-experiment)
  - [Running several experiments](#running-several-experiments)
  - [Configuration files](#configuration-files)
  - [Reproducing the paper](#reproducing-the-paper)
  - [Encoder swap (Granite Vision + medical CLIP)](#encoder-swap-granite-vision--medical-clip)
  - [Analyzing results](#analyzing-results)
- [Development](#development)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Abstract

Medical Visual Question Answering (Med-VQA) requires vision-language models (VLMs)
capable of jointly reasoning over clinical images and medical language, yet training
specialized medical VLMs remains computationally expensive. This work investigates two
complementary questions for adapting compact (≈2B-parameter) VLMs under constrained
computational budgets: whether replacing a general-purpose vision encoder with a
medically specialized one improves downstream performance, and how different
parameter-efficient fine-tuning (PEFT) strategies affect adaptation to medical domains.
To study the effect of domain-specific visual representations, we perform a controlled
encoder replacement experiment on Granite Vision 3.2-2B, leveraging its modular
LLaVA-Next architecture to replace the original SigLIP encoder with PubMed-CLIP and
MedCLIP through a trainable `DimAdapter`. Across a combined benchmark composed of
SLAKE, VQA-MED, Path-VQA, and VQA-RAD, we find that **medically pre-trained vision
encoders consistently underperform the original SigLIP encoder**, suggesting that
lightweight adapter-based alignment is insufficient to reconcile domain-specific
visual representations with frozen multimodal decoders. We further compare LoRA, DoRA,
and AdaLoRA across three compact VLMs. The results show that **the choice of base
architecture has a larger impact on Med-VQA performance than the choice of PEFT
strategy**: SmolVLM2-2.2B and Qwen2-VL-2B substantially outperform all Granite
variants, with SmolVLM2+LoRA achieving the highest exact-match accuracy (54.4%) and
Qwen2-VL offering the best accuracy–efficiency trade-off. However, evaluation on the
gastrointestinal benchmark Kvasir-VQA-x1 reverses this ranking, with Granite
Vision+LoRA outperforming SmolVLM2 on all metrics, indicating that **the optimal
compact VLM strongly depends on the target medical domain**.

## Method

The study has three parts:

1. **Encoder swap on Granite Vision 3.2-2B.** The SigLIP vision tower is replaced by
   a frozen medical CLIP encoder (PubMed-CLIP or MedCLIP). A trainable linear
   `DimAdapter` maps the CLIP features to SigLIP's width (1152), and the features are
   upsampled to Granite's 27×27 patch grid before Granite's original (frozen)
   projector. Only the `DimAdapter` and the PEFT adapters are trained
   (`src/med_granite_vision/model.py`).
2. **PEFT benchmark across compact VLMs.** Granite Vision 3.2-2B, Qwen2-VL-2B and
   SmolVLM2-2.2B are fine-tuned with LoRA, DoRA and AdaLoRA on a combined corpus
   (SLAKE + VQA-MED + Path-VQA + VQA-RAD), with MedVLM-R1 as a zero-shot reference.
   We report exact-match accuracy, BLEU, ROUGE-1/2/L and METEOR, plus efficiency
   metrics (trainable parameters, training time, inference throughput, peak GPU memory
   and FLOPs).
3. **Cross-domain evaluation.** The best configurations are fine-tuned and evaluated
   on Kvasir-VQA-x1 (gastrointestinal endoscopy).

## Setup

### Install dependencies

We use [pyenv](https://github.com/pyenv/pyenv) for the Python version and
[Poetry](https://python-poetry.org/) for the dependencies (recommended).

```bash
# Clone the repository
git clone https://github.com/matheustmattioli/benchmark-medvlm.git
cd benchmark-medvlm

# Python 3.13
pyenv install 3.13
pyenv local 3.13

# Install the package and its dependencies (Poetry, recommended)
poetry install
```

Alternatively, with `venv` and `pip` (the package uses the `poetry-core` build
backend, so `pip` can install it directly):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

> [!NOTE]
> The exact versions used for the paper are pinned in `poetry.lock`
> (e.g. `torch==2.10.0`, `transformers==5.12.1`, `peft==0.18.1`). Use
> `poetry install` to get the same environment.

### Setup environment variables

| Variable               | Required                                             | Description                                                                                                             |
| ---------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `WANDB_API_KEY`        | Only if `logging.wandb_project` is set in the config | Weights & Biases key. You can also run `wandb login` once. Remove the `logging` block from a config to run without W&B. |
| `HF_TOKEN`             | Optional                                             | Hugging Face token, read by `huggingface_hub` when downloading models and datasets.                                     |
| `CUDA_VISIBLE_DEVICES` | Optional                                             | Selects the GPU. In the paper, each model–PEFT run used a single GPU.                                                   |

## Usage

### TL;DR

- Train and evaluate one model–PEFT–dataset combination:
  `poetry run python -m med_vlm.run_experiment --config <config.yaml>`
- Run several configs one after another and write a summary CSV:
  `poetry run python -m med_vlm.run_many --config-dir src/med_vlm/configs`
- Turn the result JSONs into CSV, LaTeX tables and charts:
  `poetry run python -m med_vlm.analyze_results --outputs-dir ./outputs`

### Overview

| Entrypoint                 | Purpose                                                                                                                                                     |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `med_vlm.run_experiment`   | Loads a model and dataset, applies the PEFT method, trains, evaluates and saves a result JSON (metrics + efficiency) to `outputs_dir`.                      |
| `med_vlm.run_many`         | Runs a list or a directory of YAML configs sequentially and writes `summary.csv`.                                                                           |
| `med_vlm.analyze_results`  | Aggregates result JSONs into a CSV, a LaTeX table and quality/efficiency charts (PDF and PNG).                                                              |
| `med_granite_vision.train` | Standalone CLI for the Granite Vision encoder-swap experiment (the same model is also reachable from `run_experiment` via the `clip_encoder` config block). |

### Running a single experiment

```bash
CUDA_VISIBLE_DEVICES=0 poetry run python -m med_vlm.run_experiment \
  --config src/med_vlm/configs/qwen2vl_lora_combined.yaml
```

The script prints the path of the result JSON and the final metrics.

### Running several experiments

```bash
# All configs in a directory
poetry run python -m med_vlm.run_many \
  --config-dir src/med_vlm/configs \
  --summary-csv ./outputs/summary.csv

# A chosen list of configs
poetry run python -m med_vlm.run_many \
  --configs src/med_vlm/configs/smolvlm_lora_combined.yaml \
            src/med_vlm/configs/smolvlm2_dora_combined.yaml
```

| Option          | Default                 | Description                                            |
| --------------- | ----------------------- | ------------------------------------------------------ |
| `--configs`     | –                       | One or more YAML config paths.                         |
| `--config-dir`  | –                       | Directory; every `*.yaml` / `*.yml` file in it is run. |
| `--summary-csv` | `./outputs/summary.csv` | Where to write the summary of all runs.                |

### Configuration files

Each experiment is one YAML file in `src/med_vlm/configs/`. File names follow
`<model>_<peft>_<dataset>.yaml`. The main keys are:

| Key                              | Description                                                                                                                              |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `model`                          | Model key from `ModelName` in `src/med_vlm/enums.py` (`GRANITE_VISION`, `QWEN2VL`, `SMOLVLM`, `MEDVLM`, `LLAVA_MED`, `BLIP`).            |
| `dataset`                        | Dataset key from `DatasetName` (`SLAKE`, `VQA_MED`, `PATH_VQA`, `VQA_RAD`, `KVASIR_VQA`, or `COMBINED` for the union of the first four). |
| `peft`                           | `LORA`, `DORA`, `ADALORA` or `NONE` (zero-shot).                                                                                         |
| `peft_config`                    | Arguments passed to the PEFT config (rank, alpha, target modules, ...).                                                                  |
| `train`                          | Learning rate, warm-up ratio, epochs, batch size, gradient accumulation, max length, checkpointing.                                      |
| `eval`                           | Split, batch size, `max_new_tokens`, and optional `num_samples` (random test subset).                                                    |
| `clip_encoder`                   | Only for the encoder swap: Hugging Face id and output width of the medical CLIP encoder.                                                 |
| `preprocessing` / `augmentation` | Image preprocessing (denoising, CLAHE) and training-time augmentation.                                                                   |
| `logging`                        | W&B project and run name.                                                                                                                |
| `outputs_dir`                    | Where the result JSON is written.                                                                                                        |

### Reproducing the paper

| Paper experiment                                                  | Configs                                                                                                                                                                |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Encoder ablation (500-question subset of the combined test split) | `granite_vision_{lora,dora}_{pubmedclip,medclip}_combined.yaml`, `granite_vision_adalora_pubmedclip_combined.yaml`                                                     |
| Cross-model comparison (full combined test split)                 | `granite_vision_{lora,dora,adalora}_combined.yaml`, `qwen2vl_{lora,dora,adalora}_combined.yaml`, `smolvlm_lora_combined.yaml`, `smolvlm2_{dora,adalora}_combined.yaml` |
| MedVLM-R1 zero-shot reference                                     | `medvlm_zeroshot_combined.yaml`                                                                                                                                        |

> [!NOTE]
>
> - The 500-question subset is drawn with `datasets.Dataset.shuffle(seed=123)`
>   (see `_select_n` in `src/med_vlm/run_experiment.py`) when `eval.num_samples: 500`
>   is set.
> - The YAML configs are the reference for the hyperparameters used in each run.
> - All runs used a single NVIDIA RTX 5000 Ada (32 GB) per configuration.

### Encoder swap (Granite Vision + medical CLIP)

The encoder swap is enabled by adding a `clip_encoder` block to a Granite Vision
config:

```yaml
model: GRANITE_VISION
clip_encoder:
  id: "flaviagiammarino/pubmed-clip-vit-base-patch32"
  out_dim: 512
```

It can also be run with the standalone CLI:

```bash
poetry run python -m med_granite_vision.train \
  --clip_encoder_id flaviagiammarino/pubmed-clip-vit-base-patch32 \
  --clip_out_dim 512 \
  --dataset COMBINED
```

| Option                               | Default                  | Description                                  |
| ------------------------------------ | ------------------------ | -------------------------------------------- |
| `--clip_encoder_id`                  | required                 | Hugging Face id of the medical CLIP encoder. |
| `--clip_out_dim`                     | required                 | Hidden size of the CLIP vision model.        |
| `--dataset`                          | `COMBINED`               | `DatasetName` key.                           |
| `--output_dir`                       | `./outputs/encoder_swap` | Output directory.                            |
| `--epochs`                           | `3`                      | Training epochs.                             |
| `--batch_size` / `--eval_batch_size` | `1` / `1`                | Per-device batch sizes.                      |
| `--grad_accum_steps`                 | `16`                     | Gradient accumulation steps.                 |
| `--lr`                               | `2e-4`                   | Learning rate.                               |
| `--max_length`                       | `512`                    | Max sequence length.                         |
| `--lora_r` / `--lora_alpha`          | `16` / `32`              | LoRA rank and alpha.                         |

### Analyzing results

```bash
poetry run python -m med_vlm.analyze_results \
  --outputs-dir ./outputs \
  --out-dir ./analysis
```

This writes a CSV, a LaTeX table, a grouped bar chart of quality metrics and an
accuracy-vs-time scatter (PDF and PNG) to `--out-dir`.

## Development

Install the development dependencies and the pre-commit hooks:

```bash
make install        # poetry install + pre-commit install
```

Make targets:

| Target               | Description                                   |
| -------------------- | --------------------------------------------- |
| `make lint`          | Run `ruff check` and `ruff format --check`.   |
| `make lint-fix`      | Fix lint and formatting issues.               |
| `make unit-tests`    | Run the unit tests (`pytest`, with coverage). |
| `make unit-tests-ci` | Run the tests and write `coverage.xml`.       |
| `make clean`         | Remove caches and build artifacts.            |

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{mattioli2026domain,
  title     = {Domain-Specific Encoders Don't Always Win: Parameter-Efficient Adaptation of Compact {VLMs} to Medical Imaging},
  author    = {Mattioli, Matheus and Almeida, Jurandy},
  booktitle = {Progress in Pattern Recognition, Image Analysis, Computer Vision, and Applications (CIARP 2026)},
  editor    = {Bustio-Mart{\'i}nez, L{\'a}zaro and Hern{\'a}ndez-Garc{\'i}a, Ruber and Trujillo-Fern{\'a}ndez, Felipe Antonio},
  series    = {Lecture Notes in Computer Science},
  volume    = {17168},
  pages     = {345--360},
  publisher = {Springer, Cham},
  year      = {2027},
  doi       = {10.1007/978-3-032-43214-8_24}
}
```

## Acknowledgements

This research was supported by the São Paulo Research Foundation – FAPESP
(2023/17577-0, 2025/24680-8) and the National Council for Scientific and Technological
Development – CNPq (315220/2023-6, 420442/2023-5, 444982/2024-8).

We thank the authors of the models and datasets used in this work: Granite Vision,
Qwen2-VL, SmolVLM2, MedVLM-R1, PubMed-CLIP, MedCLIP, SLAKE, VQA-MED, Path-VQA,
VQA-RAD and Kvasir-VQA-x1. The training code is built on Hugging Face
[Transformers](https://github.com/huggingface/transformers),
[PEFT](https://github.com/huggingface/peft) and
[Accelerate](https://github.com/huggingface/accelerate).

## License

This project is released under the [MIT License](LICENSE).
