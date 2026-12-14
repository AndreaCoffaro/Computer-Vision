from src.bow import compute_bow_histogram
from src.config import PROJECT_ROOT
from src.dataset import is_image_file
from src.io_utils import load_best_model


PREDICTION_IMAGES_DIR = PROJECT_ROOT / "img_predict"

# Prende le immagini da predire nella cartella img_predict
def get_prediction_images():
    if not PREDICTION_IMAGES_DIR.exists():
        PREDICTION_IMAGES_DIR.mkdir(parents=True)
        return []

    image_paths = [
        file_path
        for file_path in PREDICTION_IMAGES_DIR.iterdir()
        if file_path.is_file() and is_image_file(file_path)
    ]
    return sorted(image_paths)


# Predice la classe di una singola immagine utilizzando classificatore e vocabulary del best model
def predict_image(image_path, model_data):

    classificatore = model_data.get("classificatore")
    vocabulary = model_data["vocabulary"]

    histogram = compute_bow_histogram(image_path, vocabulary).reshape(1, -1)
    # Usiamo [0] perche scikit-learn restituisce una lista di etichette.
    predicted_class = classificatore.predict(histogram)[0]
    return predicted_class


# Predice tutte le immagini nella cartella
def predict_images():
    image_paths = get_prediction_images()
    if not image_paths:
        return []

    best_model = load_best_model()
    predictions = []
    for image_path in image_paths:
        predicted_class = predict_image(image_path, model_data=best_model)
        predictions.append((image_path, predicted_class))
    return predictions


# Stampa sommario
def print_predictions_summary(predictions):
    
    print("Predizioni:")
    for image_path, predicted_class in predictions:
        print(f"{image_path.name}: {predicted_class}")
    print(f"Totale immagini: {len(predictions)}")


def main():
    predictions = predict_images()
    print_predictions_summary(predictions)


if __name__ == "__main__":
    main()
