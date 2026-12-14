from pathlib import Path


# Tengo tutti i path in un unico file, cosi' se cambio cartelle non devo toccare il resto del codice
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# Cartelle dei due dataset 
AID_DATASET_DIR = DATA_DIR / "AID"
UC_MERCED_DATASET_DIR = DATA_DIR / "UC_Merced_Land_Use"


# Output principali: modelli salvati, metriche e grafici
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

PRETRAINED_MODEL_PATH = MODELS_DIR / "pretrained_aid_model.keras"
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
ONLY_UC_MODEL_PATH = MODELS_DIR / "only_uc_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.txt"

CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"


# Ordine fisso delle classi UC Merced: deve rimanere uguale in training e predict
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


IMAGE_SIZE = (160, 160)
INPUT_SHAPE = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)


# Parametri principali scelti dopo le prove sperimentali.
BATCH_SIZE = 64
RANDOM_SEED = 42

PRETRAIN_EPOCHS = 40
AID_UC_EPOCHS = 35
ONLY_UC_EPOCHS = 100

PRETRAIN_LEARNING_RATE = 1e-3 #0.0010
AID_UC_LEARNING_RATE = 7e-4 #0.0007
ONLY_UC_LEARNING_RATE = 7e-4

EARLY_STOPPING_PATIENCE = 25
