
"""
Costruzione e gestione dei vocabolari visuali (k-means su descrittori AID).
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.config import DESCRIPTORS_PATH, VOCABULARY_SIZES
from src.dataset import load_aid_image_paths
from src.features import extract_descriptors_from_images
from src.io_utils import load_pickle, save_pickle, save_vocabulary


# Carica i descrittori AID se gia salvati, altrimenti li estrae da zero.
def get_aid_descriptors():
    
    if DESCRIPTORS_PATH.exists():
        print(f"Caricamento descrittori da: {DESCRIPTORS_PATH}")
        return load_pickle(DESCRIPTORS_PATH)

    print("Estrazione descrittori AID")
    image_paths = load_aid_image_paths()
    rng = np.random.default_rng(42)
    rng.shuffle(image_paths)

    descriptors = extract_descriptors_from_images(image_paths)
    save_pickle(DESCRIPTORS_PATH, descriptors)
    print(f"Descrittori salvati")
    return descriptors

# Facciamo MiniBatchKMeans per ottenere le visual words
def build_vocabulary(descriptors, k):
    kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1000, n_init="auto")
    kmeans.fit(descriptors)
    return kmeans

# Costruisce un vocabolario per ogni K utilizzando i descrittori
# Questa funzione è utile da eseguire una volta per generare i file dei
# vocabolari che vengono poi riutilizzati durante gli esperimenti.
def build_and_save_vocabularies():

    descriptors = get_aid_descriptors()

    print(f"Descrittori usati per il vocabolario: {descriptors.shape}")
    for k in VOCABULARY_SIZES:

        print(f"Costruzione vocabolario con K={k}")

        vocabulary = build_vocabulary(descriptors, k)
        save_vocabulary(vocabulary, k)

        print("Vocabolario salvato")


if __name__ == "__main__":
    build_and_save_vocabularies()
