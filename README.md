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
