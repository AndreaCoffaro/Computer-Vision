# Computer Vision

Raccolta di tre progetti universitari dedicati
all'elaborazione delle immagini e alla classificazione
di scene aeree.

## Progetti

| Progetto | Metodologia | Risultati |
|---|---|---|
| [Registrazione delle immagini](01-image-registration/) | Mutua informazione e trasformazioni rigide | Allineamento e analisi della convergenza |
| [Bag of Visual Words](02-bag-of-visual-words/) | SIFT, K-means, SVM e Random Forest | Accuratezza 73,52% |
| [CNN residuale](03-residual-cnn/) | Pre-addestramento su AID e fine-tuning su UC Merced | Accuratezza 90,79%, Macro-F1 90,80% |

## Tecnologie

Python, OpenCV, NumPy, Scikit-learn, TensorFlow, Keras.

## Organizzazione

Ogni progetto dispone di codice sorgente, dipendenze
e istruzioni specifiche per l'esecuzione.

## Risultati sperimentali

I risultati riportati provengono dagli esperimenti originali.
I differenti protocolli di valutazione non consentono
un confronto diretto tra le accuratezze dei due classificatori.

## Installazione

Utilizzare un ambiente virtuale separato per ciascun progetto
e installare le dipendenze mediante:

    pip install -r requirements.txt

Consultare i README delle singole cartelle per la configurazione
dei dataset e le istruzioni di esecuzione.

## Prova senza dataset

Dopo aver installato le dipendenze della singola cartella, eseguire `python smoke.py` dalla stessa cartella. I tre test verificano rispettivamente mutua informazione, estrazione dei descrittori e forma delle probabilità della rete inizializzata. Non richiedono pesi salvati.

## Riproduzione degli esperimenti

Per la registrazione servono le coppie originali e `DATASET/GT.csv` descritte nel [README](01-image-registration/README.md). Per le classificazioni disporre le immagini in `data/AID/<classe>/` e `data/UC_Merced_Land_Use/<classe>/`, sotto ciascun progetto. Consultare le pagine di [AID](https://captain-whu.github.io/AID/) e [UC Merced Land Use](https://weegee.vision.ucmerced.edu/datasets/landuse.html) per reperire i dataset e verificarne le condizioni. I pesi non sono inclusi. Prima di usare `predict.py` occorre completare il training.

| Esperimento | Metriche salvate | Matrice di confusione |
|---|---|---|
| Bag of Visual Words | [CSV](02-bag-of-visual-words/results/metrics.csv) | [PNG](02-bag-of-visual-words/results/confusion_matrix.png) |
| Residual CNN | [CSV](03-residual-cnn/results/metrics.csv) | [PNG](03-residual-cnn/results/confusion_matrix.png) |

![Curve di apprendimento sul dataset UC Merced dopo pretraining AID](03-residual-cnn/results/aid_uc_curves.png)
