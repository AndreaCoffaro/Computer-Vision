import csv
import os
import cv2

DATASET_ROOT = "DATASET"


def load_image_pair(path_ref, path_mov):

#Leggo immagini a colori
    img_ref = cv2.imread(path_ref, cv2.IMREAD_COLOR)
    img_mov = cv2.imread(path_mov, cv2.IMREAD_COLOR)

    if img_ref is None or img_mov is None:
        raise FileNotFoundError(f"Immagini non trovate:\n  {path_ref}\n  {path_mov}")

    return img_ref, img_mov

# Ho chiesto ad un agente IA come fare la seguente:
def load_gt(gt_path=os.path.join(DATASET_ROOT, "GT.csv")):
  
    with open(gt_path, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    if not rows:
        raise ValueError("GT.csv è vuoto.")

    return rows

# dict: chiave (Filename, Pair, Dataset) → riga arricchita.
# Il CSV fornisce la trasformazione Reference → Transformed (θ, tx, ty).
# Questa è la convenzione usata anche dalla stima e dal confronto con GT.

def load_gt_dict(gt_path=os.path.join(DATASET_ROOT, "GT.csv")):
    
    gt_dict = {}

    for row in load_gt(gt_path):
        
        row["theta_ref_to_trans"] = float(row["AngleRad"])
        row["tx_ref_to_trans"]    = float(row["Tx"])
        row["ty_ref_to_trans"]    = float(row["Ty"])

        

        key = (row["Filename"], row["Pair"], row["Dataset"])
        gt_dict[key] = row

    return gt_dict

# carica name, pari, subset, percorsi delle immagini, img_ref, img_mov e gt
def carica_dataset(subset):
    
    if subset not in ("val", "test"):
        raise ValueError("subset deve essere 'val' o 'test'.")

    gt_dict = load_gt_dict()
    pairs   = []

    for row in load_gt():
        if row["Dataset"] != subset:
            continue

        name = row["Filename"]
        pair = row["Pair"]
        key  = (name, pair, subset)

        # Ho chiesto ad un agente IA come fare le seguenti tre righe
        folder   = os.path.join(DATASET_ROOT, subset, pair)
        path_ref = os.path.join(folder, name + "_R.png")
        path_mov = os.path.join(folder, name + "_T.png")

    
        img_ref, img_mov = load_image_pair(path_ref, path_mov)
        

        pairs.append({
            "name":     name,
            "pair":     pair,
            "subset":   subset,
            "path_ref": path_ref,
            "path_mov": path_mov,
            "img_ref":  img_ref,
            "img_mov":  img_mov,
            "gt":       gt_dict[key],
        })

        print(f"Caricate {len(pairs)} coppie ({subset})")

    return pairs

