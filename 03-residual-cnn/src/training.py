"""Funzioni comuni per addestramento, valutazione e confronto dei modelli."""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.config import EARLY_STOPPING_PATIENCE
from src.image_generator import ImageSequence
from src.io_utils import save_history, save_history_plot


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
    verbose=1,
    patience=EARLY_STOPPING_PATIENCE,
):
    # Ogni volta che cambio learning rate o layer allenabili devo ricompilare il modello
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Creo i generatori dei batch
    train_generator = ImageSequence(train_paths, train_labels, class_names, shuffle=True)

    validation_generator = ImageSequence(validation_paths, validation_labels, class_names, shuffle=False)

    model.summary()

    # EarlyStopping e checkpoint guardano la validation loss
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=epochs,
        verbose=verbose,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                model_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
            ),
        ],
    )

    # Salvo history e grafici per poter documentare l'andamento nelle slide
    save_history(history, history_name)
    save_history_plot(history, history_name)

    # Ricarico il modello salvato dal checkpoint, cioe' quello con migliore val_loss
    return load_model(model_path)

# Funzione per valutare un modello sul validation o sul test
def evaluate_model(model, image_paths, labels, class_names, strategy, split_name):
    # In valutazione i layer data augmentation di Keras non sono attivi
    generator = ImageSequence(image_paths, labels, class_names, shuffle=False)

    # predict restituisce le probabilita' per tutte le classi
    probabilities = model.predict(generator, verbose=0) # restituisce una matrice di probabilita', una riga per immagine e una colonna per classe
    predicted_indices = np.argmax(probabilities, axis=1) # per ogni riga, prendi l’indice della probabilità più alta.
    predicted_labels = [class_names[index] for index in predicted_indices] # da indici a nomi

    # Uso metriche macro per dare lo stesso peso a ogni classe
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted_labels, labels=class_names, average="macro", zero_division=0)

    result = {
        "strategy": strategy,
        "split": split_name,
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }
    return result, predicted_labels


def replace_classifier(pretrained_model, num_classes):
    # Tengo tutto il modello pre-addestrato tranne il vecchio classificatore finale
    features = pretrained_model.layers[-2].output # output del penultimo layer della rete
    outputs = Dense(num_classes, activation="softmax", name="uc_merced_classifier",)(features)
    return Model(inputs=pretrained_model.input, outputs=outputs) # ricostruisce il modello con nuovo output


def count_parameters(model):
    total_params = int(sum(np.prod(weight.shape) for weight in model.weights))
    trainable_params = int(
        sum(np.prod(weight.shape) for weight in model.trainable_weights)
    )
    return total_params, trainable_params
