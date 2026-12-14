'''Questo file di plotting è stato generato con il supporto di un Agente IA'''

import os
import cv2

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from registration import applica_trasformazione


def _convert_origin_to_center_params(theta, tx_origin, ty_origin, img_shape):
    h, w = img_shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    delta_x = cx - cos_t * cx + sin_t * cy
    delta_y = cy - sin_t * cx - cos_t * cy

    tx_center = tx_origin - delta_x
    ty_center = ty_origin - delta_y
    return float(tx_center), float(ty_center)


def salva_grafico_mi_iterazioni(stima, pair_name, method, bins, output_dir):
    mi_history = stima.get("mi_history", [])
    if len(mi_history) == 0:
        return None

    os.makedirs(output_dir, exist_ok=True)

    iterations = [entry["iter"] if isinstance(entry, dict) else idx + 1 for idx, entry in enumerate(mi_history)]
    mi_values = [entry["mi"] if isinstance(entry, dict) else float(entry) for entry in mi_history]

    fig = plt.figure(figsize=(8, 4.5))
    plt.plot(iterations, mi_values, linewidth=1.8, marker="o", markersize=3)
    plt.xlabel("Iterazione")
    plt.ylabel("MI")
    plt.title(f"MI vs Iterazioni | {pair_name} | {method} | bins={bins}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    safe_name = pair_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_path = os.path.join(output_dir, f"mi_{safe_name}_{method}_bins{bins}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def salva_istogramma_2d(img_ref, img_mov, output_dir, base_name, bins=256, titolo=None, mask=None):
    os.makedirs(output_dir, exist_ok=True)

    if img_ref.ndim == 3:
        ref_gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = img_ref

    if img_mov.ndim == 3:
        mov_gray = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY)
    else:
        mov_gray = img_mov

    if mask is not None:
        validi = mask > 0
        ref_vals = ref_gray[validi].astype(np.float32)
        mov_vals = mov_gray[validi].astype(np.float32)
    else:
        ref_vals = ref_gray.ravel().astype(np.float32)
        mov_vals = mov_gray.ravel().astype(np.float32)

    hist_2d, _, _ = np.histogram2d(
        ref_vals,
        mov_vals,
        bins=bins,
        range=[[0, 255], [0, 255]],
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(
        np.log1p(hist_2d.T),
        origin="lower",
        cmap="viridis",
        extent=[0, 255, 0, 255],
        aspect="auto",
    )
    ax.set_xlabel("Reference")
    ax.set_ylabel("Moving")
    ax.set_title(titolo if titolo is not None else f"Istogramma 2D | bins={bins}")
    fig.colorbar(im, ax=ax, label="log(1 + conteggi)")
    fig.tight_layout()

    safe_name = base_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_path = os.path.join(output_dir, f"hist2d_{safe_name}_bins{bins}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def salva_allineata_e_differenza(img_ref, img_aligned, output_dir, base_name):
    os.makedirs(output_dir, exist_ok=True)

    if img_ref.ndim == 3:
        ref_gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = img_ref

    if img_aligned.ndim == 3:
        aligned_gray = cv2.cvtColor(img_aligned, cv2.COLOR_BGR2GRAY)
    else:
        aligned_gray = img_aligned

    diff_signed = ref_gray.astype(np.int16) - aligned_gray.astype(np.int16)
    diff_vis = np.clip(diff_signed + 128, 0, 255).astype(np.uint8)

    aligned_path = os.path.join(output_dir, f"{base_name}_aligned.png")
    diff_path = os.path.join(output_dir, f"{base_name}_diff_ref_aligned.png")

    cv2.imwrite(aligned_path, aligned_gray)
    cv2.imwrite(diff_path, diff_vis)

    return {
        "aligned_path": aligned_path,
        "diff_path": diff_path,
    }


def plot_registrazione(
    img_ref,
    img_mov,
    img_reg,
    titolo,
    # Parametri stimati
    theta_pred,
    tx_pred,
    ty_pred,
    # Ground truth
    theta_gt,
    tx_gt,
    ty_gt,
    # Errori
    errore_t,
    errore_theta,
    mi_history=None,
    num_bins=None,
):
    
    # Se c'è il GT, prepara img_gt
    if theta_gt is not None and tx_gt is not None and ty_gt is not None:
        tx_gt_center, ty_gt_center = _convert_origin_to_center_params(theta_gt, tx_gt, ty_gt, img_mov.shape)
        img_gt = applica_trasformazione(img_mov, theta_gt, tx_gt_center, ty_gt_center)
    else:
        img_gt = None

    # Differenza assoluta tra reference e moving registrata (in scala di grigi)
    ref_for_diff = img_ref
    reg_for_diff = img_reg
    if ref_for_diff.ndim == 3:
        ref_for_diff = ref_for_diff.mean(axis=2)
    if reg_for_diff.ndim == 3:
        reg_for_diff = reg_for_diff.mean(axis=2)
    diff_ref_reg = np.abs(ref_for_diff.astype(np.float32) - reg_for_diff.astype(np.float32))

    fig = plt.figure(figsize=(21, 7))
    fig.suptitle(titolo, fontsize=11, fontweight="bold", y=0.99)

    gs = gridspec.GridSpec(
        2, 5,
        figure=fig,
        height_ratios=[3, 1.2],
        hspace=0.15,
        wspace=0.06,
    )

    # ── Riga immagini ─────────────────────────────────────────────────────────

    if img_gt is not None:
        pannelli = [
            (img_ref, "Reference"),
            (img_mov, "Moving originale"),
            (img_reg, "Moving stimata"),
            (img_gt,  "Moving GT"),
            (diff_ref_reg, "Differenza |ref-reg|"),
        ]
    else:
        pannelli = [
            (img_ref, "Reference"),
            (img_mov, "Moving originale"),
            (img_reg, "Moving stimata"),
            (np.ones_like(img_ref), "—"),  # Placeholder vuoto
            (diff_ref_reg, "Differenza |ref-reg|"),
        ]

    for col, (img, label) in enumerate(pannelli):
        ax = fig.add_subplot(gs[0, col])
        if label == "—":
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.text(0.5, 0.5, "No GT", ha="center", va="center", fontsize=12, color="gray", transform=ax.transAxes)
        elif label == "Differenza |ref-reg|":
            ax.imshow(img, cmap="magma")
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=10, pad=5)
        ax.axis("off")

    # ── Riga tabella ──────────────────────────────────────────────────────────

    ax_tab = fig.add_subplot(gs[1, :])
    ax_tab.axis("off")

    if theta_gt is not None and tx_gt is not None and ty_gt is not None:
        col_labels = ["", "θ (rad)", "tx (px)", "ty (px)", "Err θ (rad)", "Err traslaz. (px)"]

        rows_data = [
            [
                "Stimato",
                f"{theta_pred:+.4f}",
                f"{tx_pred:+.2f}",
                f"{ty_pred:+.2f}",
                f"{errore_theta:.4f}",
                f"{errore_t:.3f}",
            ],
            [
                "Ground truth",
                f"{theta_gt:+.4f}",
                f"{tx_gt:+.2f}",
                f"{ty_gt:+.2f}",
                "—", "—",
            ],
        ]
    else:
        col_labels = ["", "θ (rad)", "tx (px)", "ty (px)"]

        rows_data = [
            [
                "Stimato",
                f"{theta_pred:+.4f}",
                f"{tx_pred:+.2f}",
                f"{ty_pred:+.2f}",
            ],
        ]

    table = ax_tab.table(
        cellText=rows_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 2.0)

    # Stile header
    header_color = "#1e1e2e"
    for col_idx in range(len(col_labels)):
        cell = table[0, col_idx]
        cell.set_facecolor(header_color)
        cell.set_text_props(color="white", fontweight="bold")

    # Stile righe dati
    row_styles = {
        "Stimato":       "#dce8f7",
        "Ground truth":  "#dcf7dc",
    }
    for row_idx, row_data in enumerate(rows_data, start=1):
        color = row_styles.get(row_data[0], "white")
        for col_idx in range(len(col_labels)):
            cell = table[row_idx, col_idx]
            cell.set_facecolor(color)
            if col_idx == 0:
                cell.set_text_props(fontweight="bold")

    plt.show()