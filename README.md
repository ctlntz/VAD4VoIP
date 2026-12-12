# VAD4VoIP
Narrowband voice activity detection for VoIP / ATC communication: a streaming feature extraction front-end and a CNN classifier on an AMD Zynq UltraScale+ ZU19EG FPGA.

This repository accompanies this journal article, submitted for publication:

```bibtex
@article{2026vad4voip,
  title   = {Resource-constrained Narrowband Voice Activity Detection using
             Convolutional Neural Networks for VoIP Communication},
  author  = {Costache, Catalina and Mihalache, Serban and Burileanu, Dragos},
  journal = {Electronics},
  year    = {2026},
  note    = {Submitted}
}
```

## Setup
```bash
pip install torch numpy pandas onnx
```
Python ≥ 3.9 and PyTorch ≥ 2.5 are required. The hardware flow uses Vitis HLS / Vivado 2024.1 and Riviera-PRO.

## Datasets
[TIMIT-DARPA](https://catalog.ldc.upenn.edu/LDC93S1), [CENSREC-1-C](https://research.nii.ac.jp/src/en/CENSREC-1-C.html), and [ATCO2](https://www.atco2.org/). TIMIT and ATCO2 must be resampled to 8 kHz.

## Usage examples
```bash
# feature extraction
python scripts/timit_parser.py --corpus <TIMIT_root_dir> --out_dir features/
python scripts/censrec_parser.py --corpus <CENSREC_root_dir> --out_dir features/
python scripts/atco2_parser.py --corpus <TIMIT_root_dir> --out_dir features/
```
```bash
# training
python scripts/CNN_1D.py --timit_csv features/T.csv --censrec_csv features/C.csv --atco2_csv features/A.csv --out_dir models/cnn1d/
python scripts/CNN_2D.py --timit_csv features/T.csv --censrec_csv features/C.csv --out_dir models/cnn2d/
python scripts/mlp.py --timit_csv features/T.csv --censrec_csv features/C.csv --out_dir models/mlp/
```
```bash
# evaluation
python scripts/evaluate_models.py models/ --timit_csv features/T.csv --censrec_csv features/C.csv --atco2_csv features/A.csv --split test --out_csv results/results.csv
```
