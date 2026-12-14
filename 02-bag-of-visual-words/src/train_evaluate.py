
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.svm import SVC

from src.bow import compute_bow_features
from src.config import CLASSIFIERS, CLASS_NAMES, CONFUSION_MATRIX_PATH, N_SPLITS, VOCABULARY_SIZES
from src.dataset import load_uc_merced_dataset
from src.io_utils import load_vocabulary, save_best_model, save_confusion_matrix, save_metrics

# Funzione per prendere la configurazione migliore
def classifier_config(classifier_name, k):
    if classifier_name == "rbf_svm":
        return {
            "classifier": classifier_name,
            "k": k,
            "kernel": "rbf",
            "C": 10,
        }
    if classifier_name == "random_forest":
        return {
            "classifier": classifier_name,
            "k": k,
            "n_estimators": 100,
            "random_state": 42,
        }
    raise ValueError(f"Classificatore non supportato: {classifier_name}")


# Crea e restituisce una nuova istanza del classificatore richiesto.
# Usare una nuova istanza ogni volta evita di riutilizzare uno stesso oggetto
# tra i fold o tra le valutazioni, che provocherebbe leakage o risultati errati
def create_classifier(classifier_name, C=None, gamma=None):
    if classifier_name == "rbf_svm":
        return SVC(kernel="rbf", C=10)
    if classifier_name == "random_forest":
        return RandomForestClassifier(random_state=42, n_estimators=100)

    raise ValueError(f"Classificatore non supportato: {classifier_name}")

# Calcola la cross-validation stratificata e restituisce le metriche per fold
def calcola_kFold(features, labels, classifier_name):

    # 1) Costruzione del classificatore.
    classificatore = create_classifier(classifier_name)

    # 2) Cross-validation stratificata
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    cv_results = cross_validate(classificatore, features, labels, cv=cv, scoring=scoring)

    # 3) Aggregazione risultati in formato leggibile
    fold_results = []
    for i in range(N_SPLITS):
        fold_results.append(
            {
                "fold": i + 1,
                "accuracy": float(cv_results[f"test_accuracy"][i]),
                "precision_macro": float(cv_results[f"test_precision_macro"][i]),
                "recall_macro": float(cv_results[f"test_recall_macro"][i]),
                "f1_macro": float(cv_results[f"test_f1_macro"][i]),
            }
        )


    return fold_results

# Faccio la media delle metriche ottenute sui fold
def average_fold_results(fold_results):
    return {
        "accuracy": np.mean([fold["accuracy"] for fold in fold_results]),
        "precision_macro": np.mean([fold["precision_macro"] for fold in fold_results]),
        "recall_macro": np.mean([fold["recall_macro"] for fold in fold_results]),
        "f1_macro": np.mean([fold["f1_macro"] for fold in fold_results]),
    }

# Calcola la confusion matrix sulla configurazione migliore usando predizioni
# out-of-fold, cosi ogni campione viene predetto da un modello che non lo ha
# visto in training ed evitiamo data leakage.
def compute_confusion_matrix(features, labels, classifier_name):

    classificatore = create_classifier(classifier_name)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(classificatore, features, labels, cv=cv)

    return confusion_matrix(labels, oof_preds, labels=CLASS_NAMES)

# Riaddestramento finale sull'intero dataset
def _fit_final_model(features, labels, classifier_name):

    classificatore = create_classifier(classifier_name)

    classificatore.fit(features, labels)

    return classificatore

# Esegue il confronto tra K e classificatori, poi salva il modello migliore
def run_experiments():
    image_paths, labels = load_uc_merced_dataset()
    labels = np.array(labels)

    results = []
    best_result = None
    best_vocabulary = None
    best_features = None
    best_classifier_name = None

#1) Cicliamo le varie dimensioni dei vocabolari e per ognuna di esse costruiamo 
# o carihiamo il vocabolario e calcoliamo gli istogrammi
    for k in VOCABULARY_SIZES:

        vocabulary = load_vocabulary(k)
        features = compute_bow_features(image_paths, vocabulary)

#2) Cicliamo tutti i classificatori che vogliamo testare e tramite i risultati ottenuti con la cross-validation
# troviamo la migliore configurazione in base alla metrica F1-macro
        for classifier_name in CLASSIFIERS:
            print(f"Valutazione {classifier_name} con K={k}")

            fold_results = calcola_kFold(features, labels, classifier_name)
            mean_result = average_fold_results(fold_results)

            row = {"k": k, "classifier": classifier_name, **mean_result}
            results.append(row)

            # Scegliamo il miglior modello in base a F1-macro medio ottenuto in CV
            if best_result is None or row["f1_macro"] > best_result["f1_macro"]:
                best_result = row
                best_vocabulary = vocabulary
                best_features = features
                best_classifier_name = classifier_name

    save_metrics(results)

#3) Calcoliamo la matrice di confusione
    if best_features is not None and best_classifier_name is not None:
        matrix = compute_confusion_matrix(best_features, labels, best_classifier_name)
        save_confusion_matrix(matrix, CONFUSION_MATRIX_PATH)


#4) Riaddestramento sull'intero dataset utilizzando il modello migliore e infine lo salvo
    print(f"\nRiaddestramento su {len(best_features)} campioni...")
    final_classificatore = _fit_final_model(best_features, labels, best_classifier_name)

    # Salviamo il classificatore completo insieme al vocabolario e alla dimensione k
    best_config = classifier_config(best_classifier_name, best_result["k"])
    save_best_model(final_classificatore, best_vocabulary, best_config)
    print("Modello migliore sovrascritto")

    print("\n")
    print("RISULTATI FINALI")
    print("\n")
    print(f"K vocabolario: {best_result['k']}")

    print(f"Classificatore: {best_result['classifier']}")
    print(f"Accuracy (CV): {best_result['accuracy']*100:.2f}%")
    print(f"Precision macro (CV): {best_result['precision_macro']*100:.2f}%")
    print(f"Recall macro (CV): {best_result['recall_macro']*100:.2f}%")
    print(f"F1 macro (CV): {best_result['f1_macro']*100:.2f}%")


if __name__ == "__main__":
    run_experiments()
