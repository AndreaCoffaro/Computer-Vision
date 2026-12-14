from src.dataset import print_dataset_summary
from src.train_evaluate import run_experiments
from src.vocabulary import build_and_save_vocabularies

def run_complete_pipeline():
    print("1. Controllo dataset")
    print_dataset_summary()

    print("\n2. Costruzione vocabolari")
    build_and_save_vocabularies()

    print("\n3. Training e valutazione")
    run_experiments()


def main():
    run_complete_pipeline()


if __name__ == "__main__":
    main()
