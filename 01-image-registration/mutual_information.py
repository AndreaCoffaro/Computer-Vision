
import numpy as np

# i termini con 0_i = 0 vengono ignorati
# Formula H(p)= −∑_i ​p_i ​log(p_i​)
def entropia_1d(p):

    p = np.asarray(p, dtype=np.float64)
    p_pos = p[p > 0]
    return float(-np.sum(p_pos * np.log(p_pos)))

# i termini p_ij = 0 vengono ignorati
def entropia_2d(p_joint):
    
    p_joint = np.asarray(p_joint, dtype=np.float64)
    p_pos = p_joint[p_joint > 0]
    return float(-np.sum(p_pos * np.log(p_pos)))

def calcola_mutua_informazione(
    img_ref,
    img_mov,
    num_bins,
    mask=None,
):
    
    # Estrazione dei valori pixel (solo zona valida se la maschera è presente)
    if mask is not None:
        validi = mask > 0
        if validi.sum() == 0:
            raise ValueError("La maschera non contiene pixel validi.")
        ref_vals = img_ref[validi].astype(np.float32)
        mov_vals = img_mov[validi].astype(np.float32)
    else:
        ref_vals = img_ref.ravel().astype(np.float32)
        mov_vals = img_mov.ravel().astype(np.float32)

        # con ravel prendiamo utti i pixel dell’immagine in una sola lista lineare, utile per calcolare istogrammi/MI. 

    # Istogramma congiunto 2-D
    hist_2d, _, _ = np.histogram2d(
        ref_vals, mov_vals,
        bins=num_bins,
        range=[[0, 255], [0, 255]],
    )

    totale = hist_2d.sum()
    if totale == 0:
        raise ValueError("Istogramma congiunto vuoto.")

# Adesso calcolo la probabilita congiunta e le probabilita marginali di intensità 
# dei pixel delle due immagini, prese a coppie nello stesso punto.

    # Normalizzazione → probabilità congiunta e marginali
    p_joint = hist_2d / totale
    p_ref   = p_joint.sum(axis=1)   # somma ogni riga marginalizza su mov → distribuzione ref
    p_mov   = p_joint.sum(axis=0)   # somma ogni colonna marginalizza su ref → distribuzione mov

    # Calcolo entropie e MI
    h_ref   = entropia_1d(p_ref)
    h_mov   = entropia_1d(p_mov)
    h_joint = entropia_2d(p_joint)
    mi      = h_ref + h_mov - h_joint

    return float(mi)