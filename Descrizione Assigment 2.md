# config.py

Questo codice contiene tutti i percorsi relativi a:

- dati:
  - Dataset AID;
  - Dataset UC Merced Land Use;
- cartelle per salvare tutti gli output:
  - vocabolari;
  - valori delle metriche;
  - descrittori;
  - modello migliore;
  - matrice di confusione.

Inoltre contiene tutte quelle variabili che possono essere poi utilizzate nelle funzioni:

- **CLASS_NAMES**: lista che contiene tutte le 21 classi;
- **FEATURE_METHOD**: stabilisce quale metodo utilizzare per estrarre i descrittori;
- **MAX_DESCRIPTORS_PER_IMAGE**: definisce quanti descrittori devono essere presi per ogni immagine;
- **MAX_TOTAL_DESCRIPTORS**: definisce il numero massimo di descrittori totali;
- **VOCABULARY_SIZES**: lista contenente le dimensioni dei vocabolari che verranno creati e testati;
- **HISTOGRAM_NORMALIZATION**: definisce quale normalizzazione usare per gli istogrammi;
- **CLASSIFIERS**: lista contenente i classificatori da testare;
- **N_SPLITS**: numero di split per la cross-validation.

---
# dataset.py

Questo modulo si occupa di caricare le immagini e le etichette dei due dataset utilizzati:

- **AID**: usato esclusivamente per estrarre i descrittori e costruire il vocabolario visuale;
- **UC Merced Land Use**: usato per addestrare e valutare i classificatori.

Nel caso del dataset **AID**, le etichette non vengono utilizzate, perché servono solo le immagini da cui estrarre i descrittori locali.

Nel caso del dataset **UC Merced**, invece, vengono caricati sia i path delle immagini sia le relative etichette.

---
# features.py

In questo modulo si estraggono le features attraverso metodi come SIFT e ORB e, successivamente, si calcolano i descrittori.

Nel particolare, quello che succede è:

- inizializziamo un estrattore tra SIFT e ORB;
- attraverso la funzione `detectAndCompute()` succedono due cose:
  - **detect**: vengono trovati tutti i keypoint, quindi i punti caratteristici dell'immagine, come angoli, bordi e zone con variazioni interessanti di intensità;
  - **compute**: per ogni keypoint trovato, si calcola un descrittore, cioè un vettore numerico che descrive la zona attorno a quel keypoint. Nel caso di SIFT, il vettore ha lunghezza 128;
- attraverso **MAX_DESCRIPTORS_PER_IMAGE** limito il numero di descrittori per immagine.

La funzione finale è `extract_descriptors_from_images(image_paths)`, che scorre tutte le immagini e, per ognuna di esse, estrae i **keypoint** e successivamente i **descrittori**.

Questi ultimi vengono raccolti in un’unica lista e, infine, concatenati in una matrice di dimensione:

$$
(n\_descrittori\_totali, 128)
$$

dove:

- le **righe** rappresentano i singoli descrittori;
- le **colonne** rappresentano le 128 componenti numeriche di ciascun descrittore SIFT.

Esempio:

| Descrittore   |  d1 |  d2 |  d3 |  d4 | ... | d128 |
| ------------- | --: | --: | --: | --: | --: | ---: |
| descrittore 1 | 0.2 | 0.0 | 0.5 | 0.1 | ... |  0.3 |
| descrittore 2 | 0.1 | 0.4 | 0.2 | 0.0 | ... |  0.6 |
| descrittore 3 | 0.7 | 0.1 | 0.0 | 0.3 | ... |  0.2 |
| descrittore 4 | 0.0 | 0.5 | 0.6 | 0.2 | ... |  0.1 |
| descrittore N | 0.3 | 0.2 | 0.1 | 0.4 | ... |  0.5 |

In questo esempio, se abbiamo 5 descrittori, la matrice avrà forma:

$$
(5, 128)
$$

![[Pasted image 20260523154644.png]]

---

# vocabulary.py

Questo modulo richiama la funzione `extract_descriptors_from_images()` vista prima, per estrarre tutti i descrittori e inserirli dentro una matrice.

Successivamente, per ogni valore di $K$, viene calcolato un vocabolario attraverso un algoritmo di clustering, in questo caso **MiniBatchKMeans**, e infine il vocabolario viene salvato.

Nello specifico:

- controllo se ci sono descrittori già calcolati:
	  - se ci sono, utilizzo quelli;
	  - altrimenti li calcolo da zero;
- carico i path delle immagini attraverso la funzione `load_aid_image_paths()` di `dataset.py`;
- estraggo i descrittori grazie alla funzione `extract_descriptors_from_images()` di `features.py`;
- salvo i descrittori per evitare di ricalcolarli;
- per ogni valore di **K**, applico l'algoritmo di clustering `MiniBatchKMeans()` sull'insieme dei descrittori per trovare i **K** centroidi;
- ogni centroide rappresenta una **visual word** del vocabolario;
- infine salvo i vocabolari ottenuti.

![[Pasted image 20260523154712.png]]

---

# bow.py

Questo modulo si occupa di estrarre i descrittori, grazie alle funzioni di `features.py`, assegnare ogni descrittore alla visual word, cioè al centroide più vicino, contare le occorrenze e generare l'istogramma normalizzato.

Nello specifico:

- **per ogni immagine:**
  - estrae i descrittori con `extract_local_descriptors(image_path)` di `features.py`;
  - assegna ogni descrittore alla visual word più vicina utilizzando:

    ```python
    visual_words = vocabulary.predict(descriptors)
    ```

  - il risultato `visual_words` è un array che contiene, per ogni descrittore, l’indice della visual word corrispondente;
  - utilizzando la lista `visual_words`, costruiamo l'istogramma. In pratica, per ogni visual word trovata, si incrementa di 1 la posizione corrispondente nell’istogramma:

    ```python
    histogram[word] += 1
    ```

  - in questo modo, l’istogramma finale contiene la frequenza di ciascuna visual word nell’immagine;
  - infine, l’istogramma viene normalizzato con una metrica, ad esempio L1 o L2.

![[Pasted image 20260523155705.png]]

---

# train_evaluate.py

Questo è il modulo principale, che si occupa di effettuare la valutazione dei classificatori tramite cross-validation stratificata.

Il classificatore migliore viene scelto in base alla metrica **F1-macro**.

Viene inoltre calcolata la confusion matrix sulle predizioni **out-of-fold**.

Dopo aver trovato il classificatore migliore, questo viene addestrato nuovamente sull’intero dataset e viene prodotto il classificatore finale.

Nello specifico:

- carichiamo le immagini con le relative etichette;
- per ogni dimensione $K$ del vocabolario:
  - carico il vocabolario con la funzione `load_vocabulary(k)` di `vocabulary.py`;
  - calcolo le features con `compute_bow_features()` di `bow.py`;
  - per ogni classificatore:
    - eseguo la cross-validation;
    - alla fine prendo i risultati dei **N_SPLITS** fold, li unisco e faccio la media;
    - in questo modo ottengo le metriche finali;
    - grazie alla metrica F1-macro viene scelta la combinazione migliore tra valore di $K$ e classificatore;
- calcolo la matrice di confusione out-of-fold;
- infine, riaddestro il modello utilizzando le best features e il miglior classificatore.

La matrice di confusione out-of-fold viene calcolata usando le predizioni ottenute durante la cross-validation. Ogni immagine viene predetta da un modello che non l’ha mai vista durante il training, quindi la matrice fornisce una stima più realistica della capacità di generalizzazione del modello.

![[Pasted image 20260524142812.png]]

---

# predict.py

In questo modulo si carica un'immagine e si utilizza il `best_model` per classificare una nuova immagine.

In particolare:

- si carica il `best_model` tramite `load_best_model()` e si estraggono classificatore e vocabolario;
- per ogni immagine dentro la cartella `img_predict`:
  - si calcola l'istogramma dell'immagine con `compute_bow_histogram()`;
  - si usa:

    ```python
    predicted_class = estimator.predict(histogram)[0]
    ```

    per predire la classe dell'immagine;
- infine, si stampa il sommario con le classi predette.