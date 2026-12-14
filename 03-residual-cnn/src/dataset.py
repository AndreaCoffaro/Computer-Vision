from pathlib import Path

from src.config import AID_DATASET_DIR, CLASS_NAMES, UC_MERCED_DATASET_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image_file(file_path):
    # Mi serve per ignorare file strani dentro le cartelle dei dataset
    return file_path.suffix.lower() in IMAGE_EXTENSIONS


def load_folder_dataset(dataset_dir, class_names):
    # Questa funzione assume una struttura a cartelle: dataset/classe/immagini.
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Cartella dataset non trovata: {dataset_dir}")

    image_paths = []
    labels = []
    for class_name in class_names:
        # La label viene presa dal nome della cartella, quindi l'ordine delle classi conta.
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Cartella classe mancante: {class_dir}")

        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file() and is_image_file(file_path):
                image_paths.append(file_path)
                labels.append(class_name)

    return image_paths, labels


def load_aid_dataset():
    # Per AID prendo automaticamente tutte le classi presenti nelle cartelle
    dataset_dir = Path(AID_DATASET_DIR)
    aid_class_names = sorted(
        folder.name for folder in dataset_dir.iterdir() if folder.is_dir()
    )
    image_paths, labels = load_folder_dataset(dataset_dir, aid_class_names)
    return image_paths, labels, aid_class_names


def load_uc_merced_dataset():
    # Per UC uso invece la lista fissata in config, per rispettare le classi richieste.
    return load_folder_dataset(UC_MERCED_DATASET_DIR, CLASS_NAMES)


def print_dataset_summary():
    # Stampo questo riepilogo all'inizio per accorgermi subito se manca qualche classe.
    aid_images, _, aid_classes = load_aid_dataset()
    uc_images, uc_labels = load_uc_merced_dataset()

    print(f"Immagini AID: {len(aid_images)}")
    print(f"Classi AID: {len(aid_classes)}")
    print(f"Immagini UC Merced: {len(uc_images)}")
    for class_name in CLASS_NAMES:
        class_count = uc_labels.count(class_name)
        print(f"{class_name}: {class_count}")


if __name__ == "__main__":
    print_dataset_summary()
