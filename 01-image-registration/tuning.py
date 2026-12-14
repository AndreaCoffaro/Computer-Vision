import os
import numpy as np

from carica_data import carica_dataset
from mutual_information import calcola_mutua_informazione
from registration import (
    convert_center_to_origin_params,
    stima_trasformazione,
)

SUBSET = "val"
BINS_CANDIDATES = [64, 128, 256]
METHOD_CANDIDATES = ["Powell", "Nelder-Mead", "BFGS"]
MAX_ITER = 200
BLUR = True
MULTISTART = True

# Esegue un test sui dai del validation e restituisce n_bin e metodo di ottimizzazioni ottimali
def run_tuning_val():

    pairs = carica_dataset(SUBSET)

    summary_rows = []

    for method in METHOD_CANDIDATES:
        for bins in BINS_CANDIDATES:
            detail_rows = []
            # Prende tutti i valori che ci servono del GT
            for pair_data in pairs:

                gt = pair_data["gt"]
                theta_gt = float(gt["theta_ref_to_trans"])
                tx_gt_origin = float(gt["tx_ref_to_trans"])
                ty_gt_origin = float(gt["ty_ref_to_trans"])

            #Tramite le due immagini stima la trasformazione e restituisce le stime di tx, ty, theta
                stima = stima_trasformazione(
                    pair_data["img_ref"],
                    pair_data["img_mov"],
                    num_bins=bins,
                    metodo=method,
                    max_iter=MAX_ITER,
                    blur=BLUR,
                    use_multistart=MULTISTART,
                )

            #Dato che le stime sono fatte in base al centro dell'immagine, riportiamole in riferimento all'origine
            # in modo da poterli confrontare con i valori del gt
                tx_pred_origin, ty_pred_origin = convert_center_to_origin_params(
                    float(stima["theta"]),
                    float(stima["tx"]),
                    float(stima["ty"]),
                    pair_data["img_mov"].shape,
                )
                theta_st = float(stima["theta"])

            # avendo stime e valori reali calcoliamo gli errori
                dx_t = tx_pred_origin - tx_gt_origin
                dy_t = ty_pred_origin - ty_gt_origin
                err_t = float(np.sqrt(dx_t * dx_t + dy_t * dy_t))

                err_theta = abs(theta_st - theta_gt)
            # Dettagli per stampare i vari valori e errori
                detail_rows.append(
                    {
                        "name": pair_data["name"],
                        "tx_st": tx_pred_origin,
                        "ty_st": ty_pred_origin,
                        "theta_st": theta_st,
                        "tx_gt": tx_gt_origin,
                        "ty_gt": ty_gt_origin,
                        "theta_gt": theta_gt,
                        "err_t": err_t,
                        "err_theta": err_theta,
                    }
                )

            err_t_all = np.array([row["err_t"] for row in detail_rows], dtype=np.float64)
            err_theta_all = np.array([row["err_theta"] for row in detail_rows], dtype=np.float64)

            summary_rows.append(
                {
                    "method": method,
                    "bins": bins,
                    "mean_err_t": float(np.mean(err_t_all)),
                    "mean_err_theta": float(np.mean(err_theta_all)),
                    "rmse_theta": float(np.sqrt(np.mean(err_theta_all * err_theta_all))),
                    "max_err_t": float(np.max(err_t_all)),
                    "max_err_theta": float(np.max(err_theta_all)),
                    "score": float(np.mean(err_t_all)+ np.mean(err_theta_all)+ np.sqrt(np.mean(err_theta_all * err_theta_all))),
                }
            )

            print_pair_table(detail_rows, method=method, bins=bins)

    print_summary_table(summary_rows)
    # In questo modo prendo il metodo/n_bin migliore
    best = min(summary_rows, key=lambda x: x["score"])

    print("\nMigliore configurazione:")
    print(
        f"subset={SUBSET} | metodo={best['method']} | bins={best['bins']} | score={best['score']:.4f}"
    )

    return best


# Le due funzioni che iniziano con print sono state genereata da un agente IA
def print_pair_table(rows, method, bins):
    """Tabella dettaglio per una configurazione su tutte le coppie val."""
    print(f"\n=== Dettaglio coppie | subset={SUBSET} | method={method} | bins={bins} ===")
    header = (
        f"{'name':>12} | {'tx_st':>9} | {'ty_st':>9} | {'theta_st':>10} | "
        f"{'tx_gt':>9} | {'ty_gt':>9} | {'theta_gt':>10} | "
        f"{'Err_trasl':>10} | {'Err_theta':>10}"
    )
    print(header)
    print("-" * len(header))

    for row in rows:
        print(
            f"{row['name'][:12]:>12} | {row['tx_st']:9.4f} | {row['ty_st']:9.4f} | {row['theta_st']:10.4f} | "
            f"{row['tx_gt']:9.4f} | {row['ty_gt']:9.4f} | {row['theta_gt']:10.4f} | "
            f"{row['err_t']:10.4f} | {row['err_theta']:10.4f}"
        )


def print_summary_table(summary_rows):
    """Tabella riassuntiva finale di tutte le configurazioni provate."""
    print(f"\n=== Sommario configurazioni | subset={SUBSET} ===")
    header = (
        f"{'Metodo':>12} | {'Bins':>6} | {'Err trasl medio':>15} | {'Err theta medio':>15} | "
        f"{'RMSE theta':>11} | {'Err trasl max':>13} | {'Err theta max':>13} | {'Score':>10}"
    )
    print(header)
    print("-" * len(header))

    for row in sorted(summary_rows, key=lambda x: x["score"]):
        print(
            f"{row['method']:>12} | {row['bins']:6d} | {row['mean_err_t']:15.4f} | {row['mean_err_theta']:15.4f} | "
            f"{row['rmse_theta']:11.4f} | {row['max_err_t']:13.4f} | {row['max_err_theta']:13.4f} | {row['score']:10.4f}"
        )

def main():
    best = run_tuning_val()

    print("Configurazione Migliore:")
    print(f"BINS = {best['bins']}")
    print(f"METODO = '{best['method']}'")


if __name__ == "__main__":
    main()
