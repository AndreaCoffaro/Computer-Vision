# Residual CNN for aerial scene classification

A custom TensorFlow/Keras residual CNN compares pretraining on AID followed by fine-tuning on UC Merced against training the same architecture from scratch on UC Merced. The UC split is 70% training, 15% validation and 15% test. The final model is selected by validation macro F1.

## Setup

From this project's directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data and execution

Obtain the AID (Aerial Image Dataset) and UC Merced Land Use datasets from their respective providers and arrange them as follows:

```text
data/
  AID/
  UC_Merced_Land_Use/
```

See `src/config.py` and `src/dataset.py` for dataset conventions. Run:

```bash
python main.py
```

After training, place your own images in `img_predict/` and run `python predict.py`. Trained models are generated locally and are not included.

## Results

Validation macro F1: 94.08% with AID pretraining versus 91.51% from scratch. The selected model achieved 90.79% test accuracy and 90.80% test macro F1.

See [metrics](results/metrics.csv) and the [confusion matrix](results/confusion_matrix.png) for the original experiment.
