# Bag of Visual Words

## Descrizione

Progetto universitario dedicato alla classificazione
di immagini aeree mediante descrittori locali
e vocabolari visuali.

## Metodologia

- Estrazione dei descrittori SIFT.
- Costruzione del vocabolario mediante K-means.
- Confronto di vocabolari da 50, 100 e 500 parole.
- Costruzione degli istogrammi visuali.
- Normalizzazione L2.
- Classificazione mediante SVM con kernel RBF e Random Forest.
- Cross-validation a tre fold.

## Dataset

- AID: costruzione del vocabolario visuale.
- UC Merced Land Use: addestramento e valutazione.

Struttura richiesta:

    data/
        AID/
        UC_Merced_Land_Use/

## Risultati

La migliore configurazione sperimentale ha raggiunto
un'accuratezza del 73,52%.

- [Metriche](results/metrics.csv)
- [Matrice di confusione](results/confusion_matrix.png)

## Installazione

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Esecuzione

    python main.py
