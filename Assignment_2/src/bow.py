"""
Questo modulo si coccupa di trasformare ogni immagine in istogrammi BoW utilizzando 
il vocabolario addestrato sui descrittori
"""

import numpy as np

from src.config import HISTOGRAM_NORMALIZATION
from src.features import extract_local_descriptors

# Normalizzo l'istogrmma o con l1 o l2
#Se è `'l1'` si divide per la somma (somma=1).
#Se è `'l2'` si divide per la norma euclidea (norma=1).
def normalize_histogram(histogram):

    if HISTOGRAM_NORMALIZATION == "l1":
        total = np.sum(histogram)
        if total > 0:
            histogram = histogram / total
        return histogram

    if HISTOGRAM_NORMALIZATION == "l2":
        norm = np.linalg.norm(histogram)
        if norm > 0:
            histogram = histogram / norm
        return histogram

    return histogram


# Converte una singola immagine in un istogramma
def compute_bow_histogram(image_path, vocabulary):

    descriptors = extract_local_descriptors(image_path)
    k = vocabulary.n_clusters
    histogram = np.zeros(k, dtype=np.float32)

    if descriptors is None:
        # Nessun descrittore trovato: ritorniamo un istogramma nullo
        return histogram

    # Assegniamo ogni descrittore alla visual word più vicina "IMPORTANTE QUESTO PUNTO"
    visual_words = vocabulary.predict(descriptors) # se k = 3 allora visual_words = [0, 2, 1, 2, 0, 2, 1, 1, ...]
    for word in visual_words:
        histogram[word] += 1

    histogram = normalize_histogram(histogram)
    return histogram


# Calcola gli istogrmmi per una lista di immagini, Restituisce una matrice numpy shape=(n_istogrammi(Image), K)
def compute_bow_features(image_paths, vocabulary):
    histograms = []
    for image_path in image_paths:
        histogram = compute_bow_histogram(image_path, vocabulary)
        histograms.append(histogram)

    return np.array(histograms, dtype=np.float32)
