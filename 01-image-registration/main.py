

import os
import numpy as np
import cv2

from carica_data import carica_dataset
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


# Iperparametri
SUBSET = "test"
BINS = 256
METODO = "Powell"
MAX_ITER = 200
BLUR = True
MULTISTART = True
PLOT = True
OUTPUT_DIR = os.path.join("output", "test_pairs")
MI_OUTPUT_DIR = os.path.join("output", "mi_iterations")
HIST2D_OUTPUT_DIR = os.path.join("output", "hist2d")


def main():
    # Caricamento dati
    pairs = carica_dataset(SUBSET)

    errori_t, errori_theta = [], []

    # Loop sulle coppie
    for pair in pairs:
        img_ref = pair["img_ref"]
        img_mov = pair["img_mov"]
        gt = pair["gt"]

        # Parametri ground truth 
        theta_gt = float(gt["theta_ref_to_trans"])
        tx_gt_origin = float(gt["tx_ref_to_trans"])
        ty_gt_origin = float(gt["ty_ref_to_trans"])

        # Le porta in scala di grigi ora per calcolare correttamente la MI iniziale
        ref_gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY) if img_ref.ndim == 3 else img_ref
        mov_gray = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY) if img_mov.ndim == 3 else img_mov

        # MI iniziale che ci servira per confrontarla con quella massimizzata
        mi_init = calcola_mutua_informazione(ref_gray, mov_gray, num_bins=BINS)

        # Stima della trasformazione ottimale
        stima = stima_trasformazione(
            img_ref,
            img_mov,
            num_bins=BINS,
            metodo=METODO,
            max_iter=MAX_ITER,
            blur=BLUR,
            use_multistart=MULTISTART,
        )

       
        salva_grafico_mi_iterazioni(stima, pair["name"], METODO, BINS, MI_OUTPUT_DIR)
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

    # stima_trasformazione restituisce i parametri rispetto al centro
    # per confrontarli con quelli del gt li converto rispetto all'origine
        tx_pred_origin, ty_pred_origin = convert_center_to_origin_params(
            stima["theta"],
            stima["tx"],
            stima["ty"],
            img_mov.shape,
        )

        # Errore di traslazione euclidea 
        dx_t = tx_pred_origin - tx_gt_origin
        dy_t = ty_pred_origin - ty_gt_origin
        err_t = float(np.sqrt(dx_t * dx_t + dy_t * dy_t))

        # Errore di rotazione assoluta
        err_theta = abs(stima["theta"] - theta_gt)

        errori_t.append(err_t)
        errori_theta.append(err_theta)

        # Stampa risultati
        print(f"\n{'-' * 60}")
        print(f"Coppia   : {pair['name']}  ({pair['pair']}, {pair['subset']})")
        print(f"Metodo   : {METODO}  |  bin: {BINS}")
        print(f"MI       : {mi_init:.4f}  ->  {stima['mi']:.4f}  (Delta {stima['mi'] - mi_init:+.4f})")
        print(f"Stimato  : theta={stima['theta']:+.4f} rad  tx={tx_pred_origin:+.2f} px  ty={ty_pred_origin:+.2f} px")
        print(f"GT       : theta={theta_gt:+.4f} rad  tx={tx_gt_origin:+.2f} px  ty={ty_gt_origin:+.2f} px")
        print(f"Err tx/ty: {err_t:.3f} px")
        print(f"Err theta: {err_theta:.6f} rad")
        

        salva_allineata_e_differenza(
            img_ref,
            stima["img_reg"],
            OUTPUT_DIR,
            f"{pair['pair']}_{pair['name']}",
        )

        if PLOT:
            plot_registrazione(
                img_ref,
                img_mov,
                stima["img_reg"],
                titolo=f"{SUBSET.upper()} | {pair['name']} | MI {mi_init:.4f} -> {stima['mi']:.4f}",
                theta_pred=stima["theta"],
                tx_pred=tx_pred_origin,
                ty_pred=ty_pred_origin,
                theta_gt=theta_gt,
                tx_gt=tx_gt_origin,
                ty_gt=ty_gt_origin,
                errore_t=err_t,
                errore_theta=err_theta,
            )

    # Stampo il riepilogo
    print(f"\n{'=' * 60}")
    print(f"RIEPILOGO  -  subset: {SUBSET}  |  bin: {BINS}  |  metodo: {METODO}")
    print(f"Err traslaz. medio: {np.mean(errori_t):.3f} px")
    print(f"Err rotaz. medio  : {np.mean(errori_theta):.6f} rad")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()