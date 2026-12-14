from pathlib import Path


# Root del progetto: Assignment_2/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# Dataset
# AID viene usato solo per costruire il vocabolario di visual words.
AID_DATASET_DIR = DATA_DIR / "AID"

# UC Merced verra usato per addestrare e valutare i classificatori.
# Se la cartella avra un nome diverso, bastera modificare questa riga.
UC_MERCED_DATASET_DIR = DATA_DIR / "UC_Merced_Land_Use"


# Cartelle di output
MODELS_DIR = PROJECT_ROOT / "models"
VOCABULARIES_DIR = MODELS_DIR / "vocabularies"
RESULTS_DIR = PROJECT_ROOT / "results"

DESCRIPTORS_PATH = MODELS_DIR / "aid_descriptors.pkl"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"


# Classi richieste dall'assignment per UC Merced
CLASS_NAMES = [
    "agricultural",
    "airplane",
    "baseball_diamond",
    "beach",
    "buildings",
    "chaparral",
    "dense_residential",
    "forest",
    "freeway",
    "golf_course",
    "harbor",
    "intersection",
    "medium_residential",
    "mobile_homepark",
    "overpass",
    "parking_lot",
    "river",
    "runway",
    "sparse_residential",
    "storage_tanks",
    "tennis_court",
]

FEATURE_METHOD = "SIFT"

# Limite per immagine: SIFT puo trovare molti descrittori, ma ne teniamo al massimo 1000.
MAX_DESCRIPTORS_PER_IMAGE = 1000

# Vocabolari da confrontare come richiesto dall'assignment
VOCABULARY_SIZES = [50, 100, 500]

# Istogrammi BoW
HISTOGRAM_NORMALIZATION = "l2"

# Classificatori da confrontare.
CLASSIFIERS = ["rbf_svm", "random_forest"]

# Cross-validation
N_SPLITS = 3
RANDOM_STATE = 42
