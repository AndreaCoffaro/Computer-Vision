from src.dataset import print_dataset_summary
from src.pretrain_aid import run_pretraining
from src.train_uc_merced import run_uc_training


def run_complete_pipeline():
    print("1. Controllo dataset")
    print_dataset_summary()

    # Poi eseguo tutta la parte sperimentale: pretraining su AID e confronto su UC
    print("\n2. Pre-addestramento, AID+UC e confronto con solo UC")
    run_pretraining()
    run_uc_training()


def main():
    run_complete_pipeline()


if __name__ == "__main__":
    main()
