# Bag of visual words for aerial scene classification

SIFT descriptors from AID are clustered into visual vocabularies of 50, 100 and 500 words. L2-normalized histograms are used to compare RBF SVM and random forest on the 21 UC Merced classes with three-fold cross-validation.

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

The best recorded configuration is RBF SVM with 500 visual words: accuracy 73.52%, macro F1 73.37%.

See [metrics](results/metrics.csv) and the [confusion matrix](results/confusion_matrix.png) for the original experiment.
