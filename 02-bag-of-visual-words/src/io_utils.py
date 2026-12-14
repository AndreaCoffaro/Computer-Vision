"""Funzioni di I/O per modelli, vocabolari e metriche."""

import csv
import pickle

import matplotlib.pyplot as plt
import numpy as np

from src.config import BEST_MODEL_PATH, CLASS_NAMES, RESULTS_DIR, VOCABULARIES_DIR


def save_pickle(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(data, file)


def load_pickle(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def vocabulary_path(k):
    return VOCABULARIES_DIR / f"vocabulary_k{k}.pkl"


def save_vocabulary(vocabulary, k):
    save_pickle(vocabulary_path(k), vocabulary)


def load_vocabulary(k):
    return load_pickle(vocabulary_path(k))


def save_best_model(classificatore, vocabulary, config):
    model_data = {
        "classificatore": classificatore,
        "vocabulary": vocabulary,
        "k": config["k"],
        "config": config,
        "class_names": CLASS_NAMES,
    }
    save_pickle(BEST_MODEL_PATH, model_data)


def load_best_model():
    return load_pickle(BEST_MODEL_PATH)


def save_metrics(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.csv"
    with open(metrics_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "k",
                "classifier",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
            ],
        )
        writer.writeheader()
        writer.writerows(results)


def save_confusion_matrix(matrix, path):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(RESULTS_DIR / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    plt.figure(figsize=(12, 10))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix - Best Model (CV OOF)")
    plt.colorbar()
    positions = np.arange(len(CLASS_NAMES))
    plt.xticks(positions, CLASS_NAMES, rotation=90, fontsize=8)
    plt.yticks(positions, CLASS_NAMES, fontsize=8)
    plt.xlabel("Classe predetta")
    plt.ylabel("Classe reale")

    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            value = matrix[row, column]
            plt.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=6,
                color="white" if value > matrix.max() / 2 else "black",
            )

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
