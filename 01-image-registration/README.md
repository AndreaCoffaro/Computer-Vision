# Image registration using mutual information

Estimate a rigid transformation (rotation and translation) between a reference and a moving image by maximizing mutual information. The implementation uses OpenCV, NumPy and SciPy, with Powell optimization, optional blurring and multistart initialization. The dataset workflow compares estimated parameters against ground truth; the custom workflow handles an arbitrary pair of equally sized images.

## Setup

From this project's directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

For your own images, place `reference.png` and `moving.png` in `custom/`, then run:

```bash
python main_custom.py
```

For the original dataset, restore `DATASET/GT.csv` and the `DATASET/val/` and `DATASET/test/` pair directories from the course data, preserving the original filenames (`*_R.png` and `*_T.png`). Run `python main.py` from this folder. `tuning.py` contains the parameter tuning workflow.

## Results

The original mutual-information histograms and convergence plots are in [output](output/). Source images and derived alignment images are omitted because redistribution rights were not verified.
