# Registrazione delle immagini

## Descrizione

Progetto universitario dedicato alla registrazione
di immagini mediante mutua informazione e
trasformazioni geometriche rigide.

L'obiettivo consiste nell'allineare immagini di riferimento
e immagini trasformate, stimando i parametri di rotazione
e traslazione.

## Metodologia

- Caricamento delle coppie di immagini.
- Calcolo della mutua informazione.
- Stima dei parametri geometrici.
- Ottimizzazione dei parametri.
- Confronto con il ground truth.
- Valutazione delle prestazioni.

## Dataset

Il codice richiede la seguente struttura:

    DATASET/
        GT.csv
        val/
        test/

Le coppie devono mantenere i nomi originali,
con suffissi _R.png e _T.png.

## Installazione

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Esecuzione

    python main.py

Il file tuning.py contiene la procedura
di ottimizzazione dei parametri.
