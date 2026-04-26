# LETBSR

Official implementation of the paper:

**LETBSR: Lightweight Efficient Transformer for Blind Image Super-Resolution**

This repository provides the source code and pretrained model weight of LETBSR for reproducible evaluation.

---

## Environment

The code was tested with the following environment:

```text
Python 3.10
PyTorch 2.3.1
CUDA 11.8
GPU: NVIDIA GeForce RTX 3080 Ti
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

Please organize the datasets under the `data/` directory.

Expected directory structure:

```text
data/
├── benchmark/
│   ├── Set5/
│   │   └── HR/
│   │       ├── baby.png
│   │       ├── bird.png
│   │       ├── butterfly.png
│   │       ├── head.png
│   │       └── woman.png
│   │
│   ├── Set14/
│   │   └── HR/
│   │
│   ├── BSDS100/
│   │   └── HR/
│   │
│   └── Urban100/
│       └── HR/
│
└── DF2K/
    └── HR/
```

DF2K is composed of DIV2K and Flickr2K and is used as the training set. The benchmark datasets used for evaluation include Set5, Set14, BSDS100, and Urban100.

---

## Pretrained Weight

The pretrained model weight is directly provided in this repository:

```text
model_916.pt
```

---

## Training

Run the following command for training:

```bash
python main.py
```

---

## Testing

Run the following command for evaluation with the released pretrained weight:

```bash
python test.py --resume 916 --test_only
```

Here, `--resume 916` loads the released weight `model_916.pt`, and `--test_only` enables the testing mode.

Please make sure that the dataset path is correctly set before testing.

---

## Acknowledgement

This code is implemented based on the open-source CDFormer project. We sincerely thank the authors of CDFormer for their excellent work.
