import cv2
import numpy as np
from scipy.optimize import minimize

from mutual_information import calcola_mutua_informazione


# Stimiamo i parametri (theta, tx, ty) a partire da reference e moving
# Ritorna i parametri stimati
def stima_trasformazione(img_ref, img_mov, num_bins, metodo, max_iter, blur, use_multistart=False):

    # Pre-processing per l'ottimizzazione (grayscale + blur opzionale)
    #utilizzo il blur per rendere la MI più regolare
    ref_proc = preprocess(img_ref, blur=blur)
    mov_proc = preprocess(img_mov, blur=blur)

    # Pre-processing senza blur per la valutazione finale (solo grayscale)
    # Perchè i parametri li stimo con l'immagine blurrata ma poi li applico sull'immagine non blurrata
    ref_gray = preprocess(img_ref, blur=False)
    mov_gray = preprocess(img_mov, blur=False)


    if use_multistart:
        # Multi-start leggero poche inizializzazioni intorno all'identità.
        # Utilizziamo altezza e larghezza dell'immagine cosi da ottenere punti diversi ma sensate con le immagini
        # Potevamo usare anche valori scelti da noi
        h, w = mov_proc.shape[:2]
        tx_step = 0.08 * float(w)
        ty_step = 0.08 * float(h)
        x0_candidates = [
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, tx_step, 0.0], dtype=np.float64),
            np.array([0.0, -tx_step, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, ty_step], dtype=np.float64),
            np.array([0.0, 0.0, -ty_step], dtype=np.float64),
        ]

        best_result = None
        best_cost = np.inf
        best_mi_history = []

        for x0 in x0_candidates:
            result, mi_history = run_minimize(x0,ref_proc,mov_proc,num_bins,metodo,max_iter)

# result.fun contiene il valore della funzione obiettivo, cioè -MI.
# Il valore più piccolo corrisponde alla MI più alta.
            if result.fun < best_cost:
                best_cost = float(result.fun)
                best_result = result
                best_mi_history = mi_history

        result = best_result
        mi_history = best_mi_history
    else:

        # singola ottimizazione
        x0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        result, mi_history = run_minimize(x0,ref_proc,mov_proc,num_bins,metodo,max_iter)

# con .x prendo i parametri (tx, ty, theta)
    theta, tx, ty = result.x

    # Applico i parametri stimati sull'immagine originale (grayscale, no blur)
    img_reg  = applica_trasformazione(mov_gray, theta, tx, ty)
    mask_fin = crea_maschera_valida(mov_gray.shape, theta, tx, ty)
    mi_finale = calcola_mutua_informazione(ref_gray, img_reg, num_bins=num_bins, mask=mask_fin)

    return {
        "theta":   float(theta),
        "tx":      float(tx),
        "ty":      float(ty),
        "mi":      float(mi_finale),
        "mi_history": mi_history,
        "img_reg": img_reg,
        "mask":    mask_fin,
    }

# Nel preprocessing ho deciso di inserire la riduzione in scala di grigio che viene fatta durante il caricamento
#  gaussianBlur per migliorare la Mutua Informazione
# Dimensione del kernel Gaussiano (deve essere dispari)
def preprocess(img, blur, ksize=5):
    
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if blur:
        img = cv2.GaussianBlur(img, (ksize, ksize), 0) # 0 significa che OpenCV calcola automaticamente il valore di $\sigma$ a partire dalla dimensione del kernel.

    return img

# Serve per far partire l'ottimizzazione a partire da x0
def run_minimize(x0, img_ref, img_mov, num_bins, metodo, max_iter):
    mi_history = []

# La seguente serve per i grafico della MI, tiene conto delle minimizzazioni e del valore MI
    def callback(xk):
        mi_history.append(
            {
                "iter": len(mi_history) + 1,
                "mi": float(-funzione_obiettivo(xk, img_ref, img_mov, num_bins)), # metto il meno dato che vogliamo la MI corretta
            }
        )

    result = minimize(
        funzione_obiettivo,
        x0,
        args=(img_ref, img_mov, num_bins),
        method=metodo,
        callback=callback, # salvo la storia della MI !!!!!!
        options={"maxiter": max_iter},
    )

    if not mi_history:
        mi_history.append({"iter": 1, "mi": float(-result.fun)})

    return result, mi_history
# i parametri della funzione obiettivo sono messi fuori per aggiornare la MI a ogni callback


# Funzione che calcola la mutua informazione e la restituisce negativa,
# così minimize può massimizzarla indirettamente.
def funzione_obiettivo(params, img_ref, img_mov, num_bins):
    try:
        theta, tx, ty = params
        warped = applica_trasformazione(img_mov, theta, tx, ty)
        mask = crea_maschera_valida(img_mov.shape, theta, tx, ty)

        mi = calcola_mutua_informazione(img_ref, warped, num_bins=num_bins, mask=mask)
        return -mi
    # Mettiamo il controllo in caso in cui la maschera non ha pixel validi
    except ValueError:
        return 1e9 # VIENE EVITATA COME -MI perchè troppo alta
    
    

# Applica la roto-traslazione creando la matrice di trasformazione con i parametri che abbiamo trovato
def applica_trasformazione(img_mov, theta, tx, ty):
    h, w = img_mov.shape[:2]

    # applico la rotazione rispetto il centro, quindi trovo il centro della moving
    # tramute i punti medi
    center = ((w - 1) / 2.0, (h - 1) / 2.0) #gli indici partono da 0

# Costruisco la matrice di trasfromazione                        
    M = build_affine_matrix(theta, tx, ty, center=center)

# Utilizziamo WarpAffine la trasformazione affine all'immagine e resttuisce l'immagine roto-traslata
    return cv2.warpAffine(
        img_mov, M, dsize=(w, h),
        flags=cv2.INTER_LINEAR, #interpolazione biliniare (oer calcolare il valore di intensità dell'output facciamo la media PESATA de 4 punti vicini al corrispettivo pixel in input)
        borderMode=cv2.BORDER_CONSTANT, # riempe i pixel fuori dal frame con 0    
        borderValue=0,
    )

# Crea una maschera binaria che indica con 1 i pixel che rimangano dentro il frame
# mentr econ zero quelli che escono, successivamente verrà passata come parametro
# nel calcola della MI
def crea_maschera_valida(img_shape, theta, tx, ty):
    h, w = img_shape[:2]

    # inizializzo un array tutto a 1 e applico la stessa trasfromazione di prima
    ones = np.ones((h, w), dtype=np.uint8)
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    M = build_affine_matrix(theta, tx, ty, center=center)

    # Cosi facendo warp affine applicherà la trasformazione e i pixel che andranno fuori sarnno convertiti in 0
    return cv2.warpAffine(
        ones, M, dsize=(w, h),
        flags=cv2.INTER_NEAREST, #migliore per maschera binaria, ci servono valori 0 o 1, non valori intermedi che potremmo ottenere con la bilineare
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

# Funzione che si occupa della costruzione della matrice di trasformazine
# utilizzando i parametri, generando la matrice per warpAffine

def build_affine_matrix(theta, tx, ty, center=None):
    
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    if center is None:
        return np.array([[cos_t, -sin_t, tx],
                         [sin_t,  cos_t, ty]], dtype=np.float32)

    cx, cy = center

    # Dovendo ruotare rispetto al centro devo fare la correzione, altrimenti la rotazione
    # avverrebbe intorno a (0,0)
    m02 = tx + cx - cos_t * cx + sin_t * cy
    m12 = ty + cy - sin_t * cx - cos_t * cy
    # Semplicemente sposto il centro all'origine, ruoto e lo riporto e aggiungo la traslazione

    return np.array([[cos_t, -sin_t, m02],
                     [sin_t,  cos_t, m12]], dtype=np.float32)


# Converte i termini di traslazione dal riferimento al centro al riferimento all'origine
# cosicchè possiamo confrontare i valori che otteniamo con quelli contenuti nel file GT
def convert_center_to_origin_params(theta, tx_center, ty_center, img_shape):
   
    h, w = img_shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    cos_t, sin_t = np.cos(theta), np.sin(theta)

# delta_x e delta_y compngono la traslazione, infatti l'unica cosa che viene aggiustata è la traslazione
    delta_x = cx - cos_t * cx + sin_t * cy
    delta_y = cy - sin_t * cx - cos_t * cy

    tx_origin = tx_center + delta_x
    ty_origin = ty_center + delta_y
    return float(tx_origin), float(ty_origin)










