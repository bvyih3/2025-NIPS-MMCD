# 2025-NIPS-MMCD
PyTorch code for NIPS 2025 paper "Language‑Bias‑Resilient Visual Question Answering via Adaptive Multi‑Margin Collaborative Debiasing".
  
# Requirements
* python 3.7.11
* pytorch 1.10.2+cu113
* torchvision 0.11.3+cu113

# Installation
```bash
conda create -n MMCD python=3.7
conda activate MMCD
pip install -r requirements.txt
```

## Data Setup
keep file in the folders set by `utils/config.py`.

## Preprocessing

The preprocessing steps are as follows:

1. process questions and dump dictionary:
    ```
    python tools/create_dictionary.py
    ```

2. process answers and question types, and generate the frequency-based margins:
    ```
    python tools/compute_softscore.py
    ```
3. convert image features to h5:
    ```
    python tools/detection_features_converter.py 
    ```

## Model training instruction
```
    python main.py --name test-VQA --gpu 0 --dataset DATASET
   ```
Set `DATASET` to a specfic dataset such as `vqacp-v2`, `vqacp-v1`, `vqa-v2`, and `vqa-ce`. 

## Model evaluation instruction
```
    python main.py --name test-VQA --test
   ```
## Errata and clarifications

The comparisons below use the accuracies printed in the [NeurIPS 2025 paper](https://papers.neurips.cc/paper_files/paper/2025/file/b6edb87876bec4ac2260bffa083cb992-Paper-Conference.pdf) and its [supplementary material (ZIP)](https://papers.neurips.cc/paper_files/paper/2025/file/b6edb87876bec4ac2260bffa083cb992-Supplemental-Conference.zip). All differences are in percentage points (pp).

### Overall accuracy and category rankings (Table 1, §5.2)

On VQA-CP v1, MMCD scores 63.62% overall and the runner-up, GENB, scores 62.74%. The gain is **0.88 pp**, correcting the 0.72 pp reported in §5.2. The VQA-CP v2 gain remains **1.26 pp** (61.34% vs. 60.08% for CVIV).

Among the methods in Table 1, MMCD leads on number questions on both datasets. It leads on yes/no questions on VQA-CP v2 only. On v1, AdaVQA scores **91.17%** on yes/no questions, ahead of MMCD at **90.72%**.

### Variant-I ablation (Table 3, §5.4)

In Table 3, Variant-I scores 59.44% and the baseline scores 39.74%. The corresponding gain in §5.4 should read **19.70 pp**. The published figure of **18.02 pp** follows from the scores in supplementary Table 5 (59.44% − 41.42%). Supplementary Table 6 also lists the 41.42% baseline.

### Cross-dataset accuracy gap (supplementary Table 2, §12.3)

`Diff` is the absolute difference between a method’s overall accuracies on VQA v2 and VQA-CP v2. Supplementary Table 2 reports 61.43% for MMCD on VQA-CP v2. For consistency with the full-model row in Table 1 and supplementary Tables 5 and 6, this README uses **61.34%** as the reference score.

| Source of the MMCD score on VQA-CP v2 | VQA v2 (All) | VQA-CP v2 (All) | Diff (pp) |
|---|---:|---:|---:|
| Supplementary Table 2 as printed | 59.32% | 61.43% | 2.11 |
| Main Table 1 and supplementary Tables 5 and 6 | 59.32% | **61.34%** | **2.02** |

The published tables do not establish whether the two VQA-CP v2 scores came from the same evaluation. With either value, MMCD has the smallest absolute gap among the five methods in supplementary Table 2. The next smallest is **5.89 pp** for CF-VQA. This ranking applies only to the gap metric.
