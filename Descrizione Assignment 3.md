# Spiegazione dei file di training


Questo documento spiega i tre file che gestiscono l'addestramento:

- `src/training.py`

- `src/pretrain_aid.py`

- `src/train_uc_merced.py`

L'obiettivo dell'assignment e' costruire una CNN residuale custom per classificare immagini aeree, usando una strategia in due fasi:

1. pre-addestramento supervisionato su AID;

2. trasferimento dei pesi appresi;

3. fine-tuning su UC Merced;

4. confronto con lo stesso modello addestrato da zero su UC Merced;

5. valutazione finale sul test set.

In questo modo non ci limitiamo ad addestrare una rete su UC Merced, ma verifichiamo se il pre-addestramento su un dataset piu grande e simile aiuta davvero rispetto al training da zero.

## Visione generale della pipeline

Il flusso completo parte da `main.py`:

```python

run_pretraining()

run_uc_training()

```

La prima funzione e' definita in `src/pretrain_aid.py` e addestra il modello su AID. La seconda funzione e' definita in `src/train_uc_merced.py` e usa il modello pre-addestrato per fare fine-tuning su UC Merced.

Le funzioni comuni, cioe' quelle che servono sia al pre-addestramento sia all'addestramento finale, stanno in `src/training.py`. Questa scelta evita duplicazione: il codice che compila, addestra, valuta e conta i parametri del modello viene scritto una sola volta.

La divisione finale e':

```text

main.py

controlla dataset

esegue pre-addestramento AID

esegue training/fine-tuning UC Merced

```

```text
src/pretrain_aid.py

prepara AID

addestra il modello su AID

salva pretrained_aid_model.keras

```

```text 

src/train_uc_merced.py

prepara UC Merced

carica il modello pre-addestrato

fa fine-tuning

addestra un modello da zero

confronta i due modelli

valuta sul test set

```

```text
src/training.py

contiene funzioni comuni usate dagli altri file

```

## `src/training.py`

Questo file contiene le funzioni generiche di addestramento e valutazione. Non conosce direttamente AID o UC Merced: riceve dati, label, classi e modello gia' preparati dagli altri file.

Questa e' la scelta piu importante per evitare duplicazione. Infatti sia il pre-addestramento su AID sia il training su UC Merced hanno bisogno di:

- compilare un modello;
- creare generatori di immagini;
- chiamare `model.fit`;
- salvare curve e history;
- valutare accuracy, precision, recall e F1;
- sostituire il classificatore finale del modello pre-addestrato;
- contare parametri.

### Import principali

```python

import numpy as np

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from tensorflow.keras.optimizers import Adam

```

`numpy` serve per calcolare indici, argmax e numero di parametri. `sklearn.metrics` serve per calcolare le metriche finali. `EarlyStopping` e `ModelCheckpoint` sono callback di Keras usate durante il training. `Adam` e' l'ottimizzatore usato per aggiornare i pesi della rete.

  
```python

from src.config import EARLY_STOPPING_PATIENCE

from src.image_generator import ImageSequence

from src.io_utils import save_history, save_history_plot

```

`EARLY_STOPPING_PATIENCE` arriva da `config.py` e decide dopo quante epoche senza miglioramento fermare l'addestramento. 

`ImageSequence` crea batch di immagini gia' preprocessate.

`save_history` e `save_history_plot` salvano metriche e grafici delle curve di training.

  

## Funzione `train_model`

  

```python

def train_model(

model,

train_paths,

train_labels,

validation_paths,

validation_labels,

class_names,

learning_rate,

epochs,

model_path,

history_name,

):

```

  
Questa funzione e' il cuore dell'addestramento. Riceve un modello Keras e tutti i dati necessari per addestrarlo.

I parametri principali sono:

- `model`: la CNN residuale creata da `build_residual_cnn`;

- `train_paths`: percorsi delle immagini di training;

- `train_labels`: label corrispondenti alle immagini di training;

- `validation_paths`: percorsi delle immagini di validation;

- `validation_labels`: label della validation;

- `class_names`: lista ordinata delle classi;

- `learning_rate`: passo di apprendimento;

- `epochs`: numero massimo di epoche;

- `model_path`: dove salvare il modello;

- `history_name`: nome usato per salvare history e grafici.

  

### Compilazione del modello
```python

model.compile(

optimizer=Adam(learning_rate=learning_rate),

loss="categorical_crossentropy",

metrics=["accuracy"],

)

```

Prima di addestrare il modello bisogna compilarlo. Qui usiamo:

- `Adam`, ottimizzatore robusto e adatto a CNN;

- `categorical_crossentropy`, per classificazione multi-classe con label one-hot;

- `accuracy`, per monitorare la percentuale di predizioni corrette.

La loss e' `categorical_crossentropy` perche' `ImageSequence` converte le label in vettori one-hot. Per esempio, se abbiamo 3 classi:

```text

classe 0 -> [1, 0, 0]

classe 1 -> [0, 1, 0]

classe 2 -> [0, 0, 1]

```


### Creazione dei generatori

```python

train_generator = ImageSequence(

train_paths,

train_labels,

class_names,

shuffle=True,

augment=True,

)

```


Il generator di training carica immagini a batch. `shuffle=True` mescola i dati a ogni epoca. `augment=True` abilita una semplice data augmentation, cioe' trasformazioni casuali sulle immagini per ridurre overfitting.

```python

validation_generator = ImageSequence(

validation_paths,

validation_labels,

class_names,

shuffle=False,

augment=False,

)

```

Il generator di validation invece non mescola e non usa augmentation. La validation deve misurare il modello su dati stabili, non trasformati casualmente.

### Addestramento con callback

```python

history = model.fit(

train_generator,

validation_data=validation_generator,

epochs=epochs,

callbacks=[

EarlyStopping(...),

ModelCheckpoint(...),

],

)

```

`model.fit` esegue il training vero e proprio.

`EarlyStopping` controlla `val_loss`:

```python

EarlyStopping(

monitor="val_loss",

patience=EARLY_STOPPING_PATIENCE,

restore_best_weights=True,

)

```

Se la validation loss non migliora per un certo numero di epoche, il training si ferma. `restore_best_weights=True` fa tornare il modello ai pesi migliori trovati durante il training, non agli ultimi.

  

`ModelCheckpoint` salva il modello migliore:
```python

ModelCheckpoint(

model_path,

monitor="val_loss",

save_best_only=True,

)

```

Questo evita di salvare un modello peggiore solo perche' e' l'ultimo dell'addestramento.


### Salvataggio di history, grafici e modello

```python

save_history(history, history_name)

save_history_plot(history, history_name)

model.save(model_path)

return model

```

Alla fine vengono salvati:

- la history numerica in CSV;

- le curve loss/accuracy in PNG;

- il modello `.keras`.

La funzione restituisce anche il modello, cosi il chiamante puo' usarlo subito per valutazione o confronto.

  

## Funzione `evaluate_model`

Questa funzione valuta un modello su un insieme di immagini.

```python

def evaluate_model(model, image_paths, labels, class_names, strategy, split_name):

```

I parametri `strategy` e `split_name` servono solo per salvare metriche leggibili. Per esempio:

```text

strategy = "pretraining_aid_finetuning_uc"

split_name = "validation"

```

### Predizione
```python

probabilities = model.predict(generator, verbose=0)

predicted_indices = np.argmax(probabilities, axis=1)

predicted_labels = [class_names[index] for index in predicted_indices]

```

Il modello produce probabilita'. Se abbiamo 21 classi, per ogni immagine otteniamo 21 numeri. `np.argmax` prende l'indice con probabilita' massima. Poi l'indice viene convertito nel nome della classe.

Esempio:

```text

[0.01, 0.02, 0.80, ...] -> indice 2 -> "baseball_diamond"

```

  

### Metriche

```python

precision, recall, f1, _ = precision_recall_fscore_support(

labels,

predicted_labels,

labels=class_names,

average="macro",

zero_division=0,

)

```

Qui calcoliamo precision, recall e F1 macro.

`average="macro"` significa che la metrica viene calcolata classe per classe e poi mediata. Questo e' importante per dataset multi-classe perche' evita che le classi piu numerose dominino completamente il risultato.

`zero_division=0` evita errori se per una classe non ci sono predizioni.

La funzione restituisce:
```python

return result, predicted_labels

```

`result` contiene le metriche. `predicted_labels` serve per costruire la confusion matrix.

  

## Funzione `replace_classifier`

Questa funzione prende il modello pre-addestrato su AID e sostituisce il suo classificatore finale con un nuovo classificatore per UC Merced.

```python

features = pretrained_model.layers[-2].output

```

`pretrained_model.layers[-2]` indica il penultimo layer del modello. Nel nostro caso e' il layer prima della classificazione finale. Quindi stiamo prendendo tutte le feature gia' apprese dal modello AID, ma non stiamo riutilizzando il vecchio output AID.

```python

outputs = Dense(

num_classes,

activation="softmax",

name="uc_merced_classifier",

)(features)

```

Qui aggiungiamo un nuovo layer finale. `num_classes` vale 21 per UC Merced, quindi il nuovo classificatore produce una probabilita' per ciascuna classe UC Merced.

```python

return Model(inputs=pretrained_model.input, outputs=outputs)

```

  

Il nuovo modello ha lo stesso input del modello AID e riusa tutti i layer fino al penultimo. Cambia solo l'ultimo classificatore.

Questa scelta e' piu chiara della copia manuale dei pesi:

- il feature extractor pre-addestrato viene mantenuto;

- il classificatore AID viene escluso;

- il classificatore UC Merced viene creato da zero;

- tutto il modello puo' poi essere raffinato con il fine-tuning.

  

## Funzione `count_parameters`

```python

total_params = int(np.sum([np.prod(weight.shape) for weight in model.weights]))

trainable_params = int(

np.sum([np.prod(weight.shape) for weight in model.trainable_weights])

)

```

Questa funzione conta:
- parametri totali.
- parametri addestrabili.


Nel nostro caso e' utile per confrontare il modello fine-tuned e quello addestrato da zero. L'architettura e' la stessa, quindi ci aspettiamo numeri molto simili o uguali.

  

## `src/pretrain_aid.py`

  
Questo file esegue solo la prima fase dell'assignment: pre-addestramento su AID.

AID e' usato come dataset sorgente. L'idea e' che il modello impari una rappresentazione visiva generale delle immagini aeree prima di essere adattato a UC Merced.

## Funzione `run_pretraining`

```python

np.random.seed(RANDOM_STATE)

tf.random.set_seed(RANDOM_STATE)

```

Queste righe rendono piu riproducibili split e inizializzazione. Non garantiscono riproducibilita' perfetta in ogni ambiente, ma stabilizzano molto il comportamento.

### Caricamento AID

```python

aid_paths, aid_labels, aid_class_names = load_aid_dataset()

```

Questa funzione legge le cartelle del dataset AID e restituisce:

- percorsi delle immagini;

- label;

- nomi delle classi AID.

### Split train/validation

```python

aid_train_paths, aid_val_paths, aid_train_labels, aid_val_labels = train_test_split(

aid_paths,

aid_labels,

test_size=0.30,

stratify=aid_labels,

random_state=RANDOM_STATE,

)

```

Il dataset AID viene diviso in:
- 70% training;
- 30% validation.

`stratify=aid_labels` mantiene proporzioni simili delle classi nei due split. Questo e' importante per non ritrovarsi una classe sbilanciata tutta nel training o tutta nella validation.

### Costruzione del modello

```python

pretrained_model = build_residual_cnn(num_classes=len(aid_class_names))

```

Qui costruiamo una CNN residuale con un output adatto al numero di classi AID. Il numero di classi AID puo' essere diverso da quello di UC Merced.

### Salvataggio del summary

```python

save_model_summary(pretrained_model, "pretrained_aid_model")

```

Salva un riassunto dell'architettura dentro `results/`. Serve per documentare numero di layer, dimensioni e parametri.

  
### Addestramento su AID

```python

return train_model(

pretrained_model,

aid_train_paths,

aid_train_labels,

aid_val_paths,

aid_val_labels,

aid_class_names,

learning_rate=PRETRAIN_LEARNING_RATE,

epochs=PRETRAIN_EPOCHS,

model_path=PRETRAINED_MODEL_PATH,

history_name="pretraining_aid",

)

```

  
Qui il file delega il training vero e proprio a `train_model`, senza duplicare codice.

Alla fine viene salvato:

```text

models/pretrained_aid_model.keras

```

Questo file e' il punto di collegamento tra pre-addestramento e fine-tuning.

  

## `src/train_uc_merced.py`

Questo file gestisce la fase principale dell'assignment su UC Merced.

Fa quattro cose:

1. prepara lo split train/validation/test di UC Merced;
2. carica il modello pre-addestrato su AID;
3. addestra un modello fine-tuned e uno da zero;
4. sceglie il migliore sulla validation e lo valuta sul test.

## Funzione `load_or_create_uc_split`

UC Merced viene diviso in:

- 70% training;

- 15% validation;

- 15% test.

  
La funzione prima controlla se esiste gia':

```python

splits/uc_merced_split.csv

```


Se esiste, lo ricarica:

```python

if UC_SPLIT_PATH.exists():

```

Questo e' importante per confrontare correttamente esperimenti diversi. Se ogni volta cambiassimo split, il confronto fine-tuning vs training da zero sarebbe meno pulito.

  

Se il file non esiste, viene creato.

  

### Primo split

  

```python

uc_train_paths, uc_temp_paths, uc_train_labels, uc_temp_labels = train_test_split(

uc_paths,

uc_labels,

test_size=0.30,

stratify=uc_labels,

random_state=RANDOM_STATE,

)

```

  

Qui teniamo 70% per training e mettiamo 30% in un insieme temporaneo.

  

### Secondo split

  

```python

uc_val_paths, uc_test_paths, uc_val_labels, uc_test_labels = train_test_split(

uc_temp_paths,

uc_temp_labels,

test_size=0.50,

stratify=uc_temp_labels,

random_state=RANDOM_STATE,

)

```

  

Il 30% temporaneo viene diviso a meta':

  

- 15% validation;

- 15% test.

  

Anche qui usiamo `stratify` per mantenere una distribuzione bilanciata delle classi.

  

### Salvataggio dello split

  

```python

writer.writerow({"split": "train", "path": str(image_path), "label": label})

```

  

Il CSV salva per ogni immagine:

  

- split;

- path;

- label.

  

Questo permette di riprodurre lo stesso esperimento in futuro.

  

## Funzione `run_uc_training`

  

Questa funzione e' il centro della seconda fase.

  

### Seed e class names

  

```python

np.random.seed(RANDOM_STATE)

tf.random.set_seed(RANDOM_STATE)

save_class_names(CLASS_NAMES)

```


I seed aiutano la riproducibilita'. `save_class_names` salva l'ordine delle classi in `models/class_names.txt`. Questo ordine e' fondamentale per interpretare correttamente l'output softmax del modello.

  

### Controllo del modello pre-addestrato

```python

if not PRETRAINED_MODEL_PATH.exists():

raise FileNotFoundError(...)

```

  

La fase UC Merced dipende dal modello AID. Se manca `pretrained_aid_model.keras`, il codice blocca l'esecuzione e dice di lanciare prima:

  

```bash

python -m src.pretrain_aid

```

  

Questo rende chiara la dipendenza tra le due fasi.

  

### Fine-tuning

```python

pretrained_model = load_model(PRETRAINED_MODEL_PATH)

finetuned_model = replace_classifier(pretrained_model, num_classes=len(CLASS_NAMES))

```

  

Qui succede il trasferimento:

1. carichiamo il modello AID;
2. teniamo il feature extractor pre-addestrato;
3. sostituiamo il classificatore AID con un nuovo classificatore a 21 classi.

  

Perche' non usiamo direttamente il modello AID? Perche' l'ultimo layer del modello AID predice classi AID, mentre noi vogliamo predire le 21 classi di UC Merced.

  

Poi il modello viene addestrato su UC Merced:

  

```python

finetuned_model = train_model(

finetuned_model,

uc_train_paths,

uc_train_labels,

uc_val_paths,

uc_val_labels,

CLASS_NAMES,

learning_rate=FINETUNE_LEARNING_RATE,

epochs=FINETUNE_EPOCHS,

model_path=BEST_MODEL_PATH,

history_name="finetuning_uc",

)

```

  

Il learning rate del fine-tuning e' piu basso di quello del pre-addestramento. Questo e' coerente con l'idea di trasferimento: non vogliamo distruggere subito le feature gia' imparate su AID, ma adattarle gradualmente a UC Merced.

  

### Training da zero
```python

scratch_model = build_residual_cnn(num_classes=len(CLASS_NAMES))

```

  

Qui costruiamo la stessa architettura, ma senza copiare i pesi da AID. I pesi partono casuali.
```python

scratch_model = train_model(

scratch_model,

uc_train_paths,

uc_train_labels,

uc_val_paths,

uc_val_labels,

CLASS_NAMES,

learning_rate=SCRATCH_LEARNING_RATE,

epochs=SCRATCH_EPOCHS,

model_path=SCRATCH_MODEL_PATH,

history_name="scratch_uc",

)

```

  

Questo training serve da baseline. L'assignment non chiede solo di ottenere un modello, ma di capire se la strategia di pre-addestramento/fine-tuning e' utile rispetto a un modello addestrato direttamente su UC Merced.

  

### Conteggio parametri

  

```python

finetuned_total, finetuned_trainable = count_parameters(finetuned_model)

scratch_total, scratch_trainable = count_parameters(scratch_model)

```

  

Poi i risultati vengono salvati:

  

```python

save_parameter_counts(...)

```

  

Questo documenta che il confronto e' corretto: i due modelli hanno la stessa architettura, cambia solo l'inizializzazione dei pesi.

  

### Confronto sulla validation

  

```python

finetuned_val, _ = evaluate_model(...)

scratch_val, _ = evaluate_model(...)

```

  

Entrambi i modelli vengono valutati sullo stesso validation set.

  

La scelta del modello migliore avviene con F1 macro:

  

```python

if finetuned_val["f1_macro"] >= scratch_val["f1_macro"]:

best_model = finetuned_model

best_strategy = "pretraining_aid_finetuning_uc"

else:

best_model = scratch_model

best_strategy = "scratch_uc"

```

  

F1 macro e' una scelta sensata per classificazione multi-classe perche' considera precision e recall per ogni classe e poi fa la media.

  

### Valutazione finale sul test

  

```python

test_result, predicted_test_labels = evaluate_model(

best_model,

uc_test_paths,

uc_test_labels,

CLASS_NAMES,

strategy=best_strategy,

split_name="test",

)

```

  

Il test set viene usato solo alla fine, dopo aver scelto il modello migliore sulla validation. Questo e' importante metodologicamente:

  

- validation: serve per scegliere tra strategie;

- test: serve per stimare la prestazione finale.

  

### Metriche e confusion matrix

  

```python

save_metrics([finetuned_val, scratch_val, test_result])

```

  

Salva le metriche in CSV.

  

```python

matrix = confusion_matrix(uc_test_labels, predicted_test_labels, labels=CLASS_NAMES)

save_confusion_matrix(matrix, CONFUSION_MATRIX_PATH)

```

  

La confusion matrix mostra quali classi vengono confuse tra loro. E' utile per analizzare gli errori, non solo il numero finale di accuracy.

  

## Perche' questa struttura e' coerente con l'assignment

  

L'assignment richiede una pipeline di classificazione su immagini aeree. La nostra soluzione segue una logica sperimentale pulita:

  

1. costruiamo una CNN residuale custom;

2. la pre-addestriamo su AID per imparare feature generali;

3. sostituiamo il classificatore AID con un classificatore UC Merced;

4. facciamo fine-tuning con learning rate piu basso;

5. addestriamo anche una baseline da zero;

6. confrontiamo le due strategie sulla validation;

7. valutiamo solo il modello scelto sul test set;

8. salviamo metriche, curve, modelli e confusion matrix.

  

La separazione in tre file rende il progetto piu semplice:

  

- `pretrain_aid.py` risponde alla domanda: come otteniamo i pesi iniziali?

- `train_uc_merced.py` risponde alla domanda: come adattiamo e valutiamo il modello finale?

- `training.py` risponde alla domanda: quali operazioni sono comuni a entrambi?

  

Questa struttura evita codice duplicato e rende piu facile spiegare il progetto all'esame o nella relazione.

  

## Comandi utili

  

Per eseguire tutto:

  

```bash

python main.py

```

  

Per eseguire solo il pre-addestramento:

  

```bash

python -m src.pretrain_aid

```

  

Per eseguire solo la fase UC Merced, dopo aver creato il modello pre-addestrato:

  

```bash

python -m src.train_uc_merced

```

  

## File prodotti

  

La pipeline salva:

  

```text

models/pretrained_aid_model.keras

models/best_model.keras

models/scratch_uc_model.keras

models/class_names.txt

splits/uc_merced_split.csv

results/metrics.csv

results/parameter_counts.csv

results/confusion_matrix.csv

results/confusion_matrix.png

results/pretraining_aid_history.csv

results/pretraining_aid_curves.png

results/finetuning_uc_history.csv

results/finetuning_uc_curves.png

results/scratch_uc_history.csv

results/scratch_uc_curves.png

```

  

Questi file servono a documentare l'esperimento, confrontare le strategie e riutilizzare il modello migliore per la predizione.