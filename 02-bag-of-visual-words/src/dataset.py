"""Modulo per estrarre le immagini dai due dataset"""

from pathlib import Path

from src.config import AID_DATASET_DIR, CLASS_NAMES, UC_MERCED_DATASET_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Verifico che il file abbia estensione supportata
def is_image_file(file_path):
    return file_path.suffix.lower() in IMAGE_EXTENSIONS

# Carica i paths delle immagini di AID
def load_aid_image_paths(dataset_dir=AID_DATASET_DIR):
    
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Cartella AID non trovata: {dataset_dir}")

    image_paths = []
    for file_path in dataset_dir.rglob("*"):
        if file_path.is_file() and is_image_file(file_path):
            image_paths.append(file_path)

    return sorted(image_paths)

# Carica i paths e le etichette delle immagini di UC_MERCED
def load_uc_merced_dataset(dataset_dir=UC_MERCED_DATASET_DIR):

    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Cartella UC Merced non trovata: {dataset_dir}")

    image_paths = []
    labels = []
    for class_name in CLASS_NAMES:
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Cartella classe mancante: {class_dir}")

        class_images = []
        for file_path in class_dir.iterdir():
            if file_path.is_file() and is_image_file(file_path):
                class_images.append(file_path)

        for image_path in sorted(class_images):
            image_paths.append(image_path)
            labels.append(class_name)

    return image_paths, labels

# Stampo riepilogo
def print_dataset_summary():

    aid_images = load_aid_image_paths()
    uc_images, uc_labels = load_uc_merced_dataset()

    print(f"Immagini AID: {len(aid_images)}")
    print(f"Immagini UC Merced: {len(uc_images)}")
    for class_name in CLASS_NAMES:
        class_count = uc_labels.count(class_name)
        print(f"{class_name}: {class_count}")


if __name__ == "__main__":
    print_dataset_summary()
