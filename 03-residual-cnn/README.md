# Classificazione mediante CNN residuale

## Descrizione

Progetto universitario dedicato alla classificazione
di immagini aeree mediante una rete neurale
convoluzionale residuale sviluppata con TensorFlow e Keras.

## Metodologia

Il progetto confronta due strategie:

1. Pre-addestramento su AID e fine-tuning su UC Merced.
2. Addestramento da zero su UC Merced.

Le immagini vengono ridimensionate a 160 x 160 pixel.

Il dataset UC Merced viene suddiviso in:

- Training: 70%.
- Validation: 15%.
- Test: 15%.

La selezione del modello avviene mediante Macro-F1
sul validation set.

## Dataset

    data/
        AID/
        UC_Merced_Land_Use/

## Risultati sperimentali

| Metrica | Risultato |
|---|---:|
| Macro-F1 validation con pre-addestramento | 94,08% |
| Macro-F1 validation senza pre-addestramento | 91,51% |
| Accuratezza test del modello selezionato | 90,79% |
| Macro-F1 test del modello selezionato | 90,80% |

- [Metriche](results/metrics.csv)
- [Matrice di confusione](results/confusion_matrix.png)

## Installazione

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Esecuzione

    python main.py

I modelli addestrati vengono salvati nella cartella models/.
