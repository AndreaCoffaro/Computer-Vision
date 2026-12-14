
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

from src.config import (AID_UC_EPOCHS, AID_UC_LEARNING_RATE, BEST_MODEL_PATH, CLASS_NAMES, CONFUSION_MATRIX_PATH, ONLY_UC_EPOCHS, ONLY_UC_LEARNING_RATE, ONLY_UC_MODEL_PATH, PRETRAINED_MODEL_PATH, RANDOM_SEED)
from src.dataset import load_uc_merced_dataset
from src.io_utils import (save_class_names, save_confusion_matrix, save_metrics)
from src.model import build_residual_cnn
from src.training import (count_parameters, evaluate_model, replace_classifier, train_model)

# Funzione per stampare le metriche alla fine della run
def print_metric_result(result):
    strategy = result["strategy"]
    split = result["split"]
    print(f"{strategy} - {split}")
    print(f"  Accuracy: {result['accuracy']*100:.2f}%")
    print(f"  Precision macro: {result['precision_macro']*100:.2f}%")
    print(f"  Recall macro: {result['recall_macro']*100:.2f}%")
    print(f"  F1 macro: {result['f1_macro']*100:.2f}%")


def split_uc_dataset():
    # Split finale UC: 70% train, 15% validation, 15% test
    X_uc, y_uc = load_uc_merced_dataset()

    # Primo split: Training e (Test+Validation)
    X_uc_train, X_uc_temp, y_uc_train, y_uc_temp = train_test_split( X_uc, y_uc, test_size=0.30, stratify=y_uc, random_state=RANDOM_SEED)

    # Secondo split: Test e Validation
    X_uc_val, X_uc_test, y_uc_val, y_uc_test = train_test_split(X_uc_temp, y_uc_temp, test_size=0.50, stratify=y_uc_temp, random_state=RANDOM_SEED)

    return (X_uc_train, X_uc_val, X_uc_test, y_uc_train, y_uc_val, y_uc_test,)


def run_uc_training():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    save_class_names()

    # Controllo perchè la fase UC dipende dal modello gia' pre-addestrato su AID
    if not PRETRAINED_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modello pre-addestrato non trovato"
        )

    X_uc_train, X_uc_val, X_uc_test, y_uc_train, y_uc_val, y_uc_test = split_uc_dataset()

    print("\n2. Addestramento AID+UC")
    print(f"Train UC: {len(X_uc_train)} immagini")
    print(f"Validation UC: {len(X_uc_val)} immagini")
    print(f"Test UC: {len(X_uc_test)} immagini")

    # Strategia 1: parto dal modello AID e cambio solo il classificatore finale
    pretrained_model = load_model(PRETRAINED_MODEL_PATH)
    aid_uc_model = replace_classifier(pretrained_model, num_classes=len(CLASS_NAMES))
    aid_uc_model = train_model(
        aid_uc_model,
        X_uc_train,
        y_uc_train,
        X_uc_val,
        y_uc_val,
        CLASS_NAMES,
        learning_rate=AID_UC_LEARNING_RATE,
        epochs=AID_UC_EPOCHS,
        model_path=BEST_MODEL_PATH,
        history_name="aid_uc",
    )

    # Strategia 2: stessa architettura, ma addestrata da zero solo su UC
    print("\n3. Addestramento solo UC")
    only_uc_model = build_residual_cnn(num_classes=len(CLASS_NAMES))
    only_uc_model = train_model(
        only_uc_model,
        X_uc_train,
        y_uc_train,
        X_uc_val,
        y_uc_val,
        CLASS_NAMES,
        learning_rate=ONLY_UC_LEARNING_RATE,
        epochs=ONLY_UC_EPOCHS,
        model_path=ONLY_UC_MODEL_PATH,
        history_name="only_uc",
    )

# Parametri del modello:
    aid_uc_total, aid_uc_trainable = count_parameters(aid_uc_model)
    only_uc_total, only_uc_trainable = count_parameters(only_uc_model)

    print("\nPARAMETRI MODELLI")
    print(f"AID+UC - totali: {aid_uc_total}, allenabili: {aid_uc_trainable}")
    print(f"Solo UC - totali: {only_uc_total}, allenabili: {only_uc_trainable}")

#Valutazione su Validation per il modlelo migliore:
    # Prima confronto entrambe le strategie sulla validation.
    aid_uc_val, _ = evaluate_model(aid_uc_model, X_uc_val, y_uc_val, CLASS_NAMES, strategy="aid_uc", split_name="validation")
    
    only_uc_val, _ = evaluate_model(only_uc_model, X_uc_val, y_uc_val, CLASS_NAMES, strategy="only_uc", split_name="validation")

    # Scelgo il modello migliore usando F1 macro
    if aid_uc_val["f1_macro"] >= only_uc_val["f1_macro"]:
        best_model = aid_uc_model
        best_strategy = "aid_uc"
    else:
        best_model = only_uc_model
        best_strategy = "only_uc"

    best_model.save(BEST_MODEL_PATH)

    # Solo dopo la scelta finale valuto il modello selezionato sul test set.
    test_result, predicted_test_labels = evaluate_model(best_model, X_uc_test, y_uc_test, CLASS_NAMES, strategy=best_strategy, split_name="test")

    save_metrics([aid_uc_val, only_uc_val, test_result])

    # Confusion Matrix
    matrix = confusion_matrix(y_uc_test, predicted_test_labels, labels=CLASS_NAMES)
    save_confusion_matrix(matrix, CONFUSION_MATRIX_PATH)

    print("\nRISULTATI VALIDATION")
    print_metric_result(aid_uc_val)
    print_metric_result(only_uc_val)

    print("\nRISULTATI TEST")
    print_metric_result(test_result)

    print("\nRISULTATI FINALI")
    print(f"Strategia selezionata: {best_strategy}")
    print(f"F1 macro validation AID+UC: {aid_uc_val['f1_macro']*100:.2f}%")
    print(f"F1 macro validation solo UC: {only_uc_val['f1_macro']*100:.2f}%")
    print(f"F1 macro test modello selezionato: {test_result['f1_macro']*100:.2f}%")


if __name__ == "__main__":
    run_uc_training()
