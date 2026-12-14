
import csv

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model

from src.config import BEST_MODEL_PATH, CLASS_NAMES, CLASS_NAMES_PATH, RESULTS_DIR

# Le seguenti due funzioni usano il file models/class_name.txt per salvare l'ordine delle classi usato durante in training
# l’output della softmax è una lista di probabilità, e quel file dice a quale classe corrisponde ogni indice
def save_class_names():
    # Salvo l'ordine delle classi, perche' deve coincidere con l'ordine della softmax
    CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASS_NAMES_PATH, "w") as file:
        for class_name in CLASS_NAMES:
            file.write(f"{class_name}\n")


def load_class_names():
    # In predict rileggo le classi nello stesso ordine usato durante il training.
    with open(CLASS_NAMES_PATH) as file:
        return [line.strip() for line in file if line.strip()]


def load_best_model():
    # Questo e' il modello scelto sulla validation e poi salvato come finale.
    return load_model(BEST_MODEL_PATH)


def save_metrics(results):
    # Salvo validation e test in un unico CSV, cosi' e' facile riportarli nelle slide.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.csv"

    fieldnames = [
        "strategy",
        "split",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def save_history(history, name):
    # La history contiene loss/accuracy per epoca.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / f"{name}_history.csv"
    keys = list(history.history.keys())

    with open(history_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", *keys])
        writer.writeheader()
        for epoch in range(len(history.history[keys[0]])):
            row = {"epoch": epoch + 1}
            for key in keys:
                row[key] = history.history[key][epoch]
            writer.writerow(row)


def save_history_plot(history, name):
    # Creo due grafici: loss e accuracy, entrambi con train e validation.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history.get("loss", []), label="train")
    axes[0].plot(history.history.get("val_loss", []), label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history.get("accuracy", []), label="train")
    axes[1].plot(history.history.get("val_accuracy", []), label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{name}_curves.png", dpi=300)
    plt.close(fig)


def save_confusion_matrix(matrix, path):
    # Salvo sia la matrice numerica CSV sia l'immagine PNG per la presentazione.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(RESULTS_DIR / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    plt.figure(figsize=(12, 10))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix - Best Model")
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
