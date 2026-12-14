import cv2
import numpy as np
from tensorflow.keras.utils import Sequence, to_categorical

from src.config import BATCH_SIZE, IMAGE_SIZE


def preprocess_image(image_path):
    # Converto in RGB per Keras
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Impossibile leggere immagine: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    # Porto i pixel in [0, 1], cosi' il training e' piu stabile.
    image = image.astype("float32")
    image /= 255.0
    return image

# ImageSequence prendendo i paths delle immagini genera i batch, in quetso modo
# non tengo tutto in memoria
class ImageSequence(Sequence):
    def __init__(self, image_paths, labels, class_names, shuffle=True):
        super().__init__()
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.class_names = list(class_names)
        self.shuffle = shuffle
        self.class_to_index = {
            class_name: index for index, class_name in enumerate(class_names)
        }
        self.indices = np.arange(len(self.image_paths))
        self.on_epoch_end()

    def __len__(self):
        # Numero di batch per epoca (ceil arrotonda per eccesso)
        return int(np.ceil(len(self.image_paths) / BATCH_SIZE))

    # Faciamo lo shuffle cosi il modello non vede le immagini senza un ordine basato sulle classi
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    # Adesso creiamo i batch, prendendo le immagini che lo comporranno
    def __getitem__(self, batch_index):
        
        first_image = batch_index * BATCH_SIZE
        last_image = first_image + BATCH_SIZE
        selected_indices = self.indices[first_image:last_image]

        images = []
        labels = []
        for dataset_index in selected_indices:
            image_path = self.image_paths[dataset_index]
            label_name = self.labels[dataset_index]

            # Utilizzando il path prendiamo effettivamente l'immagine
            image = preprocess_image(image_path)

            # Prendiamo il nome della classe e lo trasformiamo in un indice
            label_index = self.class_to_index[label_name]
            images.append(image)
            labels.append(label_index)

        images = np.array(images, dtype="float32")
        # Infine poriamo la labels in formato onehot encoding
        labels = to_categorical(labels, num_classes=len(self.class_names))
        return images, labels
