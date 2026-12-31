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
## Errata

We would like to clarify and correct the following numerical and textual inconsistencies in our paper and supplementary materials.

- **Section 5.2 (Table 1):** The overall accuracy improvement on VQA-CP v1 is corrected from 0.72 to **0.88 percentage points** (63.62% − 62.74%). MMCD achieves the highest accuracy in the “Number” category on both datasets and in the “Yes/No” category on VQA-CP v2 only.

- **Section 5.4 (Table 3):** The accuracy improvement of Variant-I over the baseline is corrected from 18.02 to **19.70 percentage points** (59.44% − 39.74%), consistent with the values reported in Table 3.

- **Supplementary Table 2:** The overall accuracy of MMCD on VQA-CP v2 is corrected from 61.43% to **61.34%**, consistent with Table 1 in the main paper and Supplementary Tables 5 and 6. Accordingly, the absolute accuracy difference (`Diff`) is corrected from 2.11 to **2.02 percentage points**.

These corrections do not affect the overall accuracy rankings or the main conclusions of our paper. We apologize for any confusion caused.
