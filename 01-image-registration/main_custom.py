
import os
import cv2

from mutual_information import calcola_mutua_informazione
from plotting import (
    plot_registrazione,
    salva_allineata_e_differenza,
    salva_grafico_mi_iterazioni,
    salva_istogramma_2d,
)
from registration import (
    convert_center_to_origin_params,
    stima_trasformazione,
)


CUSTOM_FOLDER = "custom"  # Cartella con le immagini
REF_IMAGE = "reference.png"              # Nome file immagine di riferimento
MOV_IMAGE = "moving.png"                 # Nome file immagine da registrare

BINS     = 256
METODO   = "Powell"
MAX_ITER = 200
BLUR     = True
MULTISTART = True
PLOT = True

# Tutti i vari path per salvare le cose
OUTPUT_DIR = os.path.join("output", "custom_pairs")
HIST2D_OUTPUT_DIR = os.path.join("output", "hist2d")
MI_OUTPUT_DIR = os.path.join("output", "mi_iterations")


def main():
    # Caricamento immagini
    ref_path = os.path.join(CUSTOM_FOLDER, REF_IMAGE)
    mov_path = os.path.join(CUSTOM_FOLDER, MOV_IMAGE)
    
    # prima carico le immmagini a colori
    img_ref = cv2.imread(ref_path, cv2.IMREAD_COLOR)
    img_mov = cv2.imread(mov_path, cv2.IMREAD_COLOR)


    # Aggiungo i seguneti controlli dato che le immagini sono custom
    if img_ref is None or img_mov is None:
       raise ValueError("Errore nel caricamento delle immagini") 

    if img_ref.shape[:2] != img_mov.shape[:2]:
        raise ValueError("Le immagini devono avere la stessa dimensione.")

    # le porto in scala di grigi cosi calcolo la mi iniziale correttamente
    ref_gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY) if img_ref.ndim == 3 else img_ref
    mov_gray = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY) if img_mov.ndim == 3 else img_mov
        
    
    # MI iniziale
    mi_init = calcola_mutua_informazione(ref_gray, mov_gray, num_bins=BINS)
    
    # Stima trasformazione
    stima = stima_trasformazione(
        img_ref, img_mov,
        num_bins=BINS,
        metodo=METODO,
        max_iter=MAX_ITER,
        blur=BLUR,
        use_multistart=MULTISTART,
    )

    salva_grafico_mi_iterazioni(stima, "custom", METODO, BINS, MI_OUTPUT_DIR)
    
    # Parametri di uscita
    tx_pred, ty_pred = convert_center_to_origin_params(stima["theta"], stima["tx"], stima["ty"], img_mov.shape)
    
    # Risultati
    print(f"\nRisultati:")
    print(f"  θ   : {stima['theta']:+.4f} rad")
    print(f"  tx  : {tx_pred:+.2f} px")
    print(f"  ty  : {ty_pred:+.2f} px")
    print(f"  MI  : {mi_init:.4f} → {stima['mi']:.4f}  (Δ {stima['mi'] - mi_init:+.4f})")

    salva_istogramma_2d(
    ref_gray,
    mov_gray,
    HIST2D_OUTPUT_DIR,
    "custom_initial",
    bins=BINS,
    titolo="Custom | iniziale",
    )
    salva_istogramma_2d(
        ref_gray,
        stima["img_reg"],
        HIST2D_OUTPUT_DIR,
        "custom_registered",
        bins=BINS,
        titolo="Custom | registrato",
        mask=stima["mask"],
    )
    
    # Salva risultati
    salva_allineata_e_differenza(
        img_ref,
        stima["img_reg"],
        OUTPUT_DIR,
        "custom_result",
    )
    print(f"\nImmagini salvate in: {OUTPUT_DIR}")
    
    # Visualizzazione
    if PLOT:
        plot_registrazione(
            img_ref, img_mov, stima["img_reg"],
            titolo=f"Custom | MI {mi_init:.4f} → {stima['mi']:.4f}",
            theta_pred=stima["theta"], tx_pred=tx_pred, ty_pred=ty_pred,
            theta_gt=None, tx_gt=None, ty_gt=None,
            errore_t=None, errore_theta=None,
        )


if __name__ == "__main__":
    main()
