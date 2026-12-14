from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalMaxPooling2D,
    Input,
    MaxPooling2D,
    RandomContrast,
    RandomFlip,
    RandomRotation,
    ReLU,
)

from src.config import INPUT_SHAPE

# Blocco Residuale
def residual_block(x, filters):
    # Salvo l'input del blocco per poterlo sommare alla fine
    shortcut = x

    # Primo ramo convoluzionale: estraggo feature mantenendo la dimensione spaziale.
    x = Conv2D(filters, 3, padding="same")(x) 
    x = BatchNormalization()(x)  
    x = ReLU()(x)  

    # Seconda convoluzione prima della somma con la shortcut.
    x = Conv2D(filters, 3, padding="same")(x)  
    x = BatchNormalization()(x) 

    # Se cambiano i canali, adatto anche la shortcut con una convoluzione 1x1
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding="same")(shortcut)  
        shortcut = BatchNormalization()(shortcut) 
 
    x = Add()([x, shortcut])  
    x = ReLU()(x)  
    return x


# Il numero di classi cambia: 30 per AID, 21 per UC Merced
def build_residual_cnn(num_classes):
    inputs = Input(shape=INPUT_SHAPE)  # (160, 160, 3)

    # I layer keras per la data augumentatiuon saranno attivi solo per il training
    x = RandomFlip("horizontal_and_vertical")(inputs)  # (160, 160, 3)
    x = RandomRotation(0.25)(x)  # rotazione
    x = RandomContrast(0.15)(x)  # cambio di contrasto

    # Porto l'immagine a 32 mappe di feature
    x = Conv2D(32, 3, padding="same")(x)  # (160, 160, 32)
    x = BatchNormalization()(x)  # (160, 160, 32)
    x = ReLU()(x)  # (160, 160, 32)

    # Quello che faccio è aumentare progressivamente i filtri per imparare feature migliori
    # e nel frattempo riduco la risoluzione
    x = residual_block(x, 32)  # (160, 160, 32)
    x = MaxPooling2D(pool_size=2)(x)  # (80, 80, 32)

    x = residual_block(x, 64)  # (80, 80, 64)
    x = MaxPooling2D(pool_size=2)(x)  # (40, 40, 64)

    x = residual_block(x, 128)  # (40, 40, 128)
    x = MaxPooling2D(pool_size=2)(x)  # (20, 20, 128)

    # parte piu' profonda del backbone, con feature piu' astratte
    x = residual_block(x, 256)  # (20, 20, 256)
    x = MaxPooling2D(pool_size=2)(x)  # (10, 10, 256)

    x = GlobalMaxPooling2D()(x)  # da (10, 10, 256) a 256 valori, prende solo il massimo pixel/valori per ogni canale

    # Testa della Classificazione
    x = Dense(256)(x)  # 256 valori
    x = BatchNormalization()(x)  
    x = ReLU()(x)  
    x = Dropout(0.5)(x)

    outputs = Dense(num_classes, activation="softmax")(x)  # num_classes probabilita'
    return Model(inputs=inputs, outputs=outputs)
