# SAGE

Source-Aware Gated Experts for Cross-Scene Class-Incremental Hyperspectral Image Classification.

SAGE combines anchor-protected prototype relocation (APPR), cross-model consensus verification (CMCV), and source-aware asymmetric routing (SAAR). This repository runs SAGE under the paper's three main protocols.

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

Run this command from the repository root, replacing the example paths with your own. The command generates the fixed splits, extracts HyperFree-b features, trains and freezes the shared LSGA backbone on the source scene, and evaluates SAGE after each task.

```sh
python code/run.py --dataset pavia --data-root /path/to/datasets --hyperfree-checkpoint /path/to/HyperFree-b.pth --output-dir outputs/pavia-seed0 --seed 0
```

Use `--dataset houston` or `--dataset hyrank` for the other protocols. Omit `--seed` to run the five paper seeds (0, 99, 999, 1234, 4567). Each invocation takes a new output directory. For example, after the run above, use `--feature-cache outputs/pavia-seed0/hyperfree` in place of `--hyperfree-checkpoint` to reuse the generated features. Use `--prepare-only` to generate splits and features alone. Run `python code/run.py --help` for all options.

`sage_summary.csv` reports the final stage per-seed metrics aggregated as means and population standard deviations. Each run also writes a stage CSV and the two scenes' predictions and routing outputs. OA, AA, AIA and scene-specific accuracies are percentages, AF is in percentage points, and Kappa is a coefficient.

Runtime and memory fields describe this implementation. The prediction checks below were run on CUDA.

## Evaluation protocol

| Dataset | Source → target | Classes per task | Order in benchmark descriptor |
| --- | --- | --- | --- |
| Pavia | University → Center | 3 + 2 + 2 | 1 |
| Houston | 2013 → 2018 | 3 + 2 + 2 | 3 |
| HyRANK | Dioni → Loukia | 4 + 2 + 2 + 2 + 2 | 1 |

Splits use seed 0 and sample at most 50 labeled centers per class. For classes with fewer than 100 labeled centers, they sample half, rounded down. The remaining labeled centers form the test split. Training and test centers are disjoint, and their 7 × 7 patches can overlap. Target training labels are available for the arriving classes. The model uses the unlabeled query pool under the transductive protocol, and knows the query scene. The gate uses a negative-class weight multiplier of 1.25 and a log-odds offset of 0.125, selected on the same splits used for the paper evaluation.

## Code

- `code/models/sage.py` implements the training flow and SAAR.
- `code/models/adaptation.py` implements APPR and CMCV.
- `code/models/experts.py` implements the FeTrIL-style and DS-AL experts and their frozen-backbone interfaces.
- `code/hyperfree_features.py` extracts the HyperFree-b features used by CMCV. `code/convs/` contains LSGA and its linear layers. `configs/` contains benchmark descriptors and paper settings.

The refactored code reproduced the archived predictions and routing probabilities for both scenes at every stage of seed 0 on all three protocols when given the same backbone and HyperFree-b features. A separate Pavia seed-0 run started with the external dataset and HyperFree-b checkpoint and reproduced the same features, backbone checksum, and predictions. The release covers SAGE. See the third-party notices for source attribution. [Third-party sources](THIRD_PARTY.md)
