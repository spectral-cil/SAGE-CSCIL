# SAGE

Source-Aware Gated Experts for Cross-Scene Class-Incremental Hyperspectral Image Classification.

SAGE combines anchor-protected prototype relocation (APPR), cross-model consensus verification (CMCV), and source-aware asymmetric routing (SAAR). This repository reproduces the SAGE results on Pavia, Houston, and HyRANK.

## Install

The reference environment uses Python 3.9, PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.8. Install the CUDA build of PyTorch and torchvision for your machine, then install the other dependencies.

```sh
python -m pip install -r requirements.txt
```

## Prepare inputs

Download the cross-scene datasets and the pinned HyperFree-b checkpoint. The files stay outside the repository. Save the datasets in the following layout and pass its parent as `--data-root`. The image and label arrays use the MAT keys `ori_data` and `map`, respectively. Use the prepared 48-band Houston pair and the screened HyRANK masks shown below. [Data-CSHSI datasets](https://github.com/YuxiangZhang-BIT/Data-CSHSI) · [HyperFree-b checkpoint](https://huggingface.co/JingtaoLi/HyperFree/resolve/69fb1d0bfa05f928ae77730c8277ecda5a0fbfd8/Ckpt/HyperFree-b.pth)

| Dataset folder | Images | Label maps |
| --- | --- | --- |
| `Pavia/` | `paviaU.mat`, `paviaC.mat` | `paviaU_7gt.mat`, `paviaC_7gt.mat` |
| `Houston/` | `Houston13.mat`, `Houston18.mat` | `Houston13_7gt.mat`, `Houston18_7gt.mat` |
| `HyRANK/` | `Dioni.mat`, `Loukia.mat` | `Dioni_gt_out68.mat`, `Loukia_gt_out68.mat` |

The HyperFree-b checkpoint SHA256 is `bf207bf0d6a64e5a5e939cffbb850b0c72e29dda894ef9eda8950958688664c3`. The repository includes the HyperFree code required for feature extraction. [Third-party sources](THIRD_PARTY.md)

## Run

From the repository root, run one benchmark with your data and checkpoint paths.

```sh
python code/run.py --dataset pavia --data-root /path/to/datasets --hyperfree-checkpoint /path/to/HyperFree-b.pth --output-dir outputs/pavia
```

Use `--dataset houston` or `--dataset hyrank` for the other benchmarks. The default runs all three predefined class orders with seeds 0, 99, 999, 1234, and 4567. For a single run, add `--order 2 --seed 0`. Use a new output directory for each invocation. Splits and HyperFree-b features are prepared once per benchmark invocation. To reuse features, replace the checkpoint option with `--feature-cache outputs/pavia/hyperfree`. See `python code/run.py --help` for options.

`sage_summary.csv` aggregates final metrics over the selected runs using the mean and population standard deviation. `sage_task_oa.csv` reports task-wise OA. Each `order_N/seed_N/` folder contains stage metrics, predictions, and routing outputs for both scenes. Accuracy values are percentages, AF is in percentage points, and Kappa is a coefficient.

## Evaluation protocol

| Dataset | Source → target | Classes per task |
| --- | --- | --- |
| Pavia | University → Center | 3 + 2 + 2 |
| Houston | 2013 → 2018 | 3 + 2 + 2 |
| HyRANK | Dioni → Loukia | 4 + 2 + 2 + 2 + 2 |

The three class orders for each benchmark are listed in `configs/benchmarks/`. Splits use seed 0 and reserve up to 50 labeled centers per class. Classes with fewer than 100 annotated centers reserve half, rounded down. Training and test centers are disjoint, and their 7 × 7 patches can overlap. The transductive protocol uses unlabeled target inputs and a known query scene. Target labels are available only for arriving target classes. The fixed gate uses a negative-sample weight multiplier of 2.0 and a log-odds offset of 0.50.

## Code

`sage.py` implements SAAR, `adaptation.py` implements APPR and CMCV, and `experts.py` implements the FeTrIL-style and DS-AL experts. [Third-party sources](THIRD_PARTY.md)
