import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import (PRETRAIN_EPOCHS, PRETRAIN_LEARNING_RATE, PRETRAINED_MODEL_PATH, RANDOM_SEED)
from src.dataset import load_aid_dataset
from src.model import build_residual_cnn
from src.training import train_model


def run_pretraining():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    # Carico paths e labels
    X_aid, y_aid, aid_class_names = load_aid_dataset()

    X_aid_train, X_aid_val, y_aid_train, y_aid_val = train_test_split(X_aid, y_aid, test_size=0.30, stratify=y_aid, random_state=RANDOM_SEED)

    print("\n1. Pre-addestramento su AID")
    print(f"Train AID: {len(X_aid_train)} immagini")
    print(f"Validation AID: {len(X_aid_val)} immagini")

    # Qui il classificatore finale ha tante uscite quante sono le classi AID
    pretrained_model = build_residual_cnn(num_classes=len(aid_class_names))
    return train_model(
        pretrained_model,
        X_aid_train,
        y_aid_train,
        X_aid_val,
        y_aid_val,
        aid_class_names,
        learning_rate=PRETRAIN_LEARNING_RATE,
        epochs=PRETRAIN_EPOCHS,
        model_path=PRETRAINED_MODEL_PATH,
        history_name="pretraining_aid",
        verbose=1,
    )


if __name__ == "__main__":
    run_pretraining()
