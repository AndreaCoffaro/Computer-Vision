from pathlib import Path

import numpy as np

from src.dataset import is_image_file
from src.image_generator import preprocess_image
from src.io_utils import load_best_model, load_class_names

PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTION_IMAGES_DIR = PROJECT_ROOT / "img_predict"

def get_prediction_images():
    # Le immagini da provare manualmente vanno messe dentro img_predict
    if not PREDICTION_IMAGES_DIR.exists():
        PREDICTION_IMAGES_DIR.mkdir(parents=True)
        return []

    image_paths = [
        file_path
        for file_path in PREDICTION_IMAGES_DIR.iterdir()
        if file_path.is_file() and is_image_file(file_path)
    ]
    return sorted(image_paths)


def predict_image(image_path, model, class_names):
    # Uso lo stesso preprocessing del training, altrimenti il modello vede input diversi
    image = preprocess_image(image_path)
    image = np.expand_dims(image, axis=0)

    # Prendo la classe con probabilita' piu alta e la sua confidenza.
    probabilities = model.predict(image, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])
    return predicted_class, confidence


def predict_images():
    image_paths = get_prediction_images()
    if not image_paths:
        return []

    # Carico il modello finale e l'ordine delle classi salvato durante il training.
    model = load_best_model()
    class_names = load_class_names()
    predictions = []
    for image_path in image_paths:
        predicted_class, confidence = predict_image(
            image_path,
            model=model,
            class_names=class_names,
        )
        predictions.append((image_path, predicted_class, confidence))
    return predictions


def print_predictions_summary(predictions):
    if not predictions:
        print(f"Nessuna immagine trovata in {PREDICTION_IMAGES_DIR}")
        return

    print("Predizioni:")
    for image_path, predicted_class, confidence in predictions:
        print(f"{image_path.name}: {predicted_class} ({confidence*100:.2f}%)")
    print(f"Totale immagini: {len(predictions)}")


def main():
    predictions = predict_images()
    print_predictions_summary(predictions)


if __name__ == "__main__":
    main()
