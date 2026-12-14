"""Modulo che si occupa dell'estrazione delle features"""

import cv2
import numpy as np

from src.config import FEATURE_METHOD, MAX_DESCRIPTORS_PER_IMAGE

# Converto l'immagine in scala di grigi
def load_image_gray(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Impossibile leggere l'immagine: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Istanzia l'estrattore di features
def create_feature_extractor(feature_method=FEATURE_METHOD):
    feature_method = feature_method.upper()
    if feature_method == "SIFT":
        return cv2.SIFT_create()
    if feature_method == "ORB":
        return cv2.ORB_create()
    raise ValueError(f"Errore")

# Trova i keypoint dell'immagine con detect e calcola i relativi descrittori con Compute
# Ogni keypoint individuato viene rappresentato da un descrittore numerico.
def extract_local_descriptors(image_path):

    gray_image = load_image_gray(image_path)
    feature_extractor = create_feature_extractor()

    keypoints, descriptors = feature_extractor.detectAndCompute(gray_image, None)
    
    if descriptors is None:
        return None
    
    descriptors = descriptors.astype(np.float32)

    # Se i descrittori sono più del limite allora li filtro
    if len(descriptors) > MAX_DESCRIPTORS_PER_IMAGE:
        rng = np.random.default_rng(42)
        selected_indices = rng.choice(
            len(descriptors), size=MAX_DESCRIPTORS_PER_IMAGE, replace=False
        )
        descriptors = descriptors[selected_indices]
        
    return descriptors

# Estrae i descrittori da tutte le immagini.
def extract_descriptors_from_images(image_paths):
    all_descriptors = []

    for image_path in image_paths:
        descriptors = extract_local_descriptors(image_path)
        
        if descriptors is not None:
            all_descriptors.append(descriptors)

    if not all_descriptors:
        return np.empty((0, 0), dtype=np.float32)

    # con vstack prende tutti gli array di descrittori salvati nella lista e 
    # li unisce verticalmente in un unico array
    descriptors = np.vstack(all_descriptors)

    return descriptors
