# Registrazione multimodale con Mutua Informazione — spiegazione del progetto

## 1. Obiettivo

Il progetto implementa una **registrazione intensity-based** tra due immagini:

- `img_ref` — reference image, resta ferma;
- `img_mov` — moving image, viene trasformata.

Si cerca una roto-traslazione $T = (\theta, t_x, t_y)$ tale che l'immagine registrata $T(I_{mov})$ sia il più possibile allineata a $I_{ref}$, massimizzando la **mutua informazione (MI)**:

$$ (\theta, t_x, t_y) = \arg\max_{\theta,t_x,t_y} MI\big(I_{ref},\ T_{\theta,t_x,t_y}(I_{mov})\big) $$

> **Collegamento con la teoria (Allineamento delle immagini):** il corso distingue registrazione **feature-based** (keypoint + descrittori + RANSAC) e **intensity-based** (ottimizzazione diretta su una misura di similarità globale). Qui si usa la seconda strada perché le immagini sono multimodali (es. RGB vs infrarosso): un descrittore come SIFT fallirebbe perché la stessa struttura fisica può apparire chiara in una modalità e scura nell'altra. La MI invece richiede solo che esista una **relazione statistica stabile** tra le intensità, non che siano uguali — per questo è la misura di similarità standard per la registrazione multimodale. 
> 
> 📍 _Appunti Lezioni 4-6 (Trasformazioni Geometriche), sezione "Allineamento delle Immagini (Image Registration)" → sottosezioni "Approcci alla registrazione", "1. Feature-Based Registration", "2. Intensity-Based Registration"._

---

## 2. Pipeline generale

```text
Reference + Moving
        ↓
Preprocessing (grayscale + blur opzionale)
        ↓
Inizializzazione parametri (identità, eventuale multi-start)
        ↓
Per ogni candidato (θ, tx, ty):
   applica trasformazione → crea maschera valida → calcola -MI
        ↓
scipy.optimize.minimize sceglie i parametri che minimizzano -MI
        ↓
Applicazione dei parametri ottimi all'immagine non sfocata
        ↓
Immagine registrata + MI finale
```

---

## 3. Preprocessing: perché grigio e perché il blur solo per l'ottimizzazione

```python
ref_proc = preprocess(img_ref, blur=blur)   # per l'ottimizzazione
ref_gray = preprocess(img_ref, blur=False)  # per il risultato finale
```

- **Scala di grigi**: la MI si calcola sulle distribuzioni di intensità, quindi serve un solo canale.
- **Gaussian blur** durante l'ottimizzazione: rende la superficie di costo più regolare (meno sensibile a piccole variazioni dei parametri), facilitando la convergenza. Non viene applicato al risultato finale per non perdere dettagli.

> **Collegamento con la teoria (Filtraggio):** 
> il blur qui è un filtro gaussiano passa-basso, lo stesso descritto per smoothing/antialiasing. La sua funzione classica di "attenuare le alte frequenze" è quella che rende la MI (calcolata su istogrammi discreti, quindi intrinsecamente "rumorosa" rispetto a piccoli spostamenti) più liscia per l'ottimizzatore. 
> 
> 📍 _Appunti Lezioni 9-10 (Image Processing), sezione "2.5.1 Smoothing o Blurring" → sottosezione "Filtro Gaussiano (Gaussian Blur)"._

---

## 4. Inizializzazione: singola vs multi-start

L'ottimizzazione numerica può convergere a un massimo locale se parte da un punto sfavorevole. Il codice offre:

- **Singola**: $x_0 = (\theta=0, t_x=0, t_y=0)$, cioè la trasformazione identità.
- **Multi-start**: si prova anche l'identità spostata dell'8% di larghezza/altezza in alto, basso, destra, sinistra (5 punti di partenza in totale, solo la traslazione varia, l'angolo iniziale resta sempre 0). Si tiene il risultato con `result.fun` più basso, cioè MI più alta.

Non garantisce il massimo globale, ma riduce la dipendenza dal punto iniziale.

---

## 5. Ottimizzazione: perché restituire `-MI`

`scipy.optimize.minimize` minimizza. Poiché vogliamo massimizzare la MI, la funzione obiettivo restituisce $-MI$:

$$ J(\theta,t_x,t_y) = -MI\big(I_{ref}, T_{\theta,t_x,t_y}(I_{mov})\big) $$

`result.fun` contiene quindi $-MI$, non la MI: il valore più basso corrisponde alla MI più alta (attenzione, nel codice il commento originale diceva "MI negativa più bassa = MI più alta", che è corretto, ma va detto esplicitamente che `result.fun` **è** $-MI$, non la MI).

Se la trasformazione è talmente estrema da non lasciare pixel validi nella maschera, si restituisce un costo fittizio molto alto ($10^9$) invece di un errore, così l'ottimizzatore evita quella regione.

> **Collegamento con la teoria (Ottimizzazione numerica per la MI):** il corso confronta Powell, Nelder-Mead e BFGS. La MI costruita su istogrammi discreti può essere poco liscia (piccoli spostamenti spostano pixel tra bin diversi in modo brusco), quindi metodi **senza gradiente** come Powell o Nelder-Mead tendono a essere più robusti di BFGS, che si basa su una stima numerica del gradiente e può risentire di questa rumorosità. 
> 
> 📍 _Appunti Lezioni 4-6, sezione "Allineamento delle Immagini" → sottosezione "Ottimizzazione Numerica" (tabella metodi BFGS/CG, Nelder-Mead, Powell)._

---

## 6. Applicare la trasformazione: rotazione attorno al centro

```python
center = ((w-1)/2, (h-1)/2)
M = build_affine_matrix(theta, tx, ty, center=center)
cv2.warpAffine(img_mov, M, ...)
```

La rotazione avviene **attorno al centro dell'immagine**, non attorno all'origine (0,0). Concettualmente: si trasla il centro nell'origine, si ruota, si ritrasla nel centro, poi si somma la traslazione $(t_x, t_y)$:

$$ p' = R(p-c) + c + t = Rp + \underbrace{(c - Rc + t)}_{\text{traslazione effettiva}} $$

Da qui nascono i termini `m02`, `m12` della matrice affine.

> **Collegamento con la teoria (Trasformazioni geometriche, coordinate omogenee):** è esattamente la costruzione "rotazione attorno a un punto arbitrario" vista a lezione: $T(x_c,y_c),R(\theta),T(-x_c,-y_c)$. Le coordinate omogenee servono proprio a comporre rotazione+traslazione con una singola matrice $3\times3$ (o $2\times3$ per `warpAffine`, che sottintende la riga $[0\ 0\ 1]$). 📍 _Appunti Lezioni 4-6, sezioni "Coordinate omogenee ed eterogenee" e "Rotazione attorno a un punto arbitrario" (subito dopo "Rotazione" ed "Rotazioni in cascata")._

`warpAffine` usa:

- **inverse mapping** (per ogni pixel di output cerca la posizione corrispondente nell'input, evitando i "buchi");
- **interpolazione bilineare** per l'immagine (`INTER_LINEAR`), perché le coordinate trovate nell'input sono generalmente reali;
- **nearest neighbor** per la maschera (`INTER_NEAREST`), per non introdurre valori intermedi in una maschera che deve restare binaria (0/1).

> **Collegamento con la teoria (Forward/inverse mapping, interpolazione):** il corso spiega perché l'inverse mapping è preferito (nessun buco nell'output) e perché serve interpolazione quando le coordinate trovate nell'input non sono intere. La bilineare fa la media pesata dei 4 pixel vicini; la nearest neighbor è preferita per maschere ed etichette proprio perché non crea valori intermedi come 0.3 o 0.7. 📍 _Appunti Lezioni 4-6, sezione "Applicazione di una trasformazione a un'immagine" → "Forward mapping", "Inverse Mapping (Inverso)", "Interpolazione" → "Interpolazione Bilineare" e "Nearest Neighbor"._

---

## 7. Maschera valida

Dopo il warping, alcune zone dell'output non hanno un corrispondente reale nella moving image (sono riempite di zero da `borderValue=0`). Se questi zeri finissero nel calcolo della MI, introdurrebbero una falsa correlazione. La maschera indica quali pixel dell'output provengono realmente dalla trasformazione, e viene passata a `calcola_mutua_informazione` per limitare il calcolo alla zona di sovrapposizione reale.

---

## 8. Calcolo della Mutua Informazione

```python
mi = H(ref) + H(mov) - H(ref, mov)
```

Passaggi: istogramma congiunto delle intensità (solo sui pixel validi) → normalizzazione a distribuzione di probabilità congiunta → marginali per somma sulle righe/colonne → entropie → MI.

$$ MI(X,Y) = H(X) + H(Y) - H(X,Y) $$

- MI bassa → istogramma congiunto disperso → immagini scorrelate/disallineate.
- MI alta → istogramma congiunto concentrato/organizzato → forte dipendenza statistica → buon allineamento.

Il numero di bin (`num_bins`) è un iperparametro: pochi bin danno un istogramma più regolare ma meno dettagliato; molti bin conservano dettaglio ma rendono l'istogramma più sparso e rumoroso — per questo va scelto sul validation set.

> **Collegamento con la teoria (Entropia, joint histogram, MI):** corrisponde esattamente alla definizione data a lezione — entropia come misura di incertezza, joint histogram come base empirica per stimare $p(x,y)$, e MI come somma delle entropie marginali meno l'entropia congiunta. Il punto chiave ribadito anche nelle dispense: la MI non richiede intensità uguali, solo dipendenza statistica — motivo per cui è adatta a coppie RGB/IR. 📍 _Appunti Lezioni 4-6, sezione "Allineamento delle Immagini" → "Fondamenti Teorici: Entropia e Informazione" (Entropia, Joint Histogram, Joint Entropy, Mutual Information)._
> 
![[Pasted image 20260707114959.png]]

## Discorso dei bin:
- Con `num_bins=256`, ogni bin ha larghezza 1: praticamente ogni intensità intera ha il suo bin dedicato, quindi i=ji=j i=j (stesso bin) coincide quasi con "stesso valore esatto".
- Con `num_bins=16`, ogni bin ha larghezza 16: due pixel con intensità 130130 130 e 140140 140 finiscono **nello stesso bin** ii i pur avendo valori diversi. Quindi "stare sulla diagonale dell'istogramma" con pochi bin è una condizione più permissiva — basta essere abbastanza vicini, non identici.

Questo si collega direttamente a quello che avevi già capito prima: pochi bin rendono l'istogramma più "tollerante" e regolare (più coppie finiscono per caso nello stesso bin, anche con piccolo rumore), molti bin lo rendono più fedele ai valori esatti ma anche più sensibile a variazioni minime — è lo stesso compromesso di prima, visto ora dal lato "come si assegna ii i e jj j" invece che dal lato "che aspetto ha la griglia".

---

## 9. Conversione centro → origine (`convert_center_to_origin_params`)

Il modello ottimizza $(\theta, t_x, t_y)$ rispetto al **centro** dell'immagine (per stabilità numerica: il centro è un pivot naturale). Il ground truth invece esprime la trasformazione rispetto all'**origine** (0,0, l'angolo in alto a sinistra, coerente con la convenzione standard di array/OpenCV).

Sono la stessa trasformazione fisica, ma con traslazioni numericamente diverse. La conversione applica:

$$ t_{x,\text{origin}} = t_{x,\text{center}} + (c_x - \cos\theta, c_x + \sin\theta, c_y) $$ $$ t_{y,\text{origin}} = t_{y,\text{center}} + (c_y - \sin\theta, c_x - \cos\theta, c_y) $$

cioè $t_{origin} = t_{center} + (c - Rc)$ — lo stesso termine correttivo visto in `build_affine_matrix`, isolato e riusato per il confronto con il ground truth. Senza questa conversione, confrontare direttamente $t_x, t_y$ stimati con quelli del GT produrrebbe un errore sistematico enorme, dovuto solo alla scelta del pivot di rotazione e non a un errore reale di allineamento.

> **Collegamento con la teoria:** stessa identica logica di "rotazione attorno a un punto arbitrario" (sezione 6), applicata in senso inverso per riportare i parametri a una convenzione comune prima del confronto quantitativo. 📍 _Stesso riferimento della sezione 6: Appunti Lezioni 4-6, "Rotazione attorno a un punto arbitrario"._

---

## 10. Valutazione: errore di traslazione e rotazione

Dopo la conversione:

$$ e_t = \sqrt{(t_{x,pred}-t_{x,GT})^2 + (t_{y,pred}-t_{y,GT})^2} \qquad e_\theta = |\theta_{pred}-\theta_{GT}| $$

$e_t$ in pixel, $e_\theta$ in radianti. Una MI finale più alta della MI iniziale è un buon segno, ma **non garantisce da sola** un allineamento geometricamente corretto: per questo si calcolano anche gli errori rispetto al ground truth (quando disponibile) e si fa un controllo visivo.

---

## 11. Validation set vs test set

- **Validation**: si scelgono numero di bin (es. 64/128/256) e metodo di ottimizzazione (Powell, Nelder-Mead, BFGS) confrontando `mean_err_t`, `mean_err_theta`, `rmse_theta` su tutte le coppie.
- **Test**: si usano gli iperparametri già fissati, senza più modificarli, per la valutazione finale — altrimenti il test diventerebbe indirettamente parte del tuning (overfitting sulla scelta degli iperparametri).

Nota critica sullo score di validation:

```python
score = mean_err_t + mean_err_theta + rmse_theta
```

somma pixel e radianti, quindi non è dimensionalmente omogeneo — l'errore in pixel può dominare numericamente. È una scelta euristica accettabile, ma si potrebbe migliorare normalizzando i due termini o pesandoli esplicitamente.

---

## 12. Main "normale" vs main "custom"

|Aspetto|Main normale|Main custom|
|---|---|---|
|Dati|dataset con `carica_dataset()`|due file scelti a mano con `cv2.imread`|
|Coppie|molte, in ciclo|una sola|
|Ground truth|presente|assente|
|Errori geometrici|calcolati e mediati|non calcolabili|
|Valutazione|MI + errori + controllo visivo|solo MI (iniziale vs finale) + istogrammi + controllo visivo|

La funzione di registrazione (`stima_trasformazione`) è identica in entrambi i casi: cambia solo come si caricano i dati e come si valuta il risultato, non l'algoritmo.

---

## 13. Punti da correggere / precisare durante l'esposizione

1. `result.fun` contiene **la MI negativa**, non la MI — va detto esplicitamente, non solo "il valore più basso è la MI più alta".
2. Lo `score` di tuning somma pixel e radianti: euristico, non dimensionalmente rigoroso.
3. Nel ciclo sul dataset, se si riusano sempre gli stessi nomi file di output (es. `"custom_initial"`), si rischia di sovrascrivere risultati tra una coppia e l'altra — meglio usare il nome della coppia nel filename.

---

## 14. Domande tipiche e risposte pronte

**Perché la MI e non la differenza diretta tra pixel?** Perché nelle immagini multimodali lo stesso oggetto può avere intensità molto diverse tra i due sensori; la MI cerca una relazione statistica, non l'uguaglianza dei valori.

**Perché restituire `-mi`?** Perché `scipy.optimize.minimize` minimizza, e l'obiettivo è massimizzare la MI.

**Perché la maschera?** Per escludere le aree nere introdotte dal warping, che altrimenti falserebbero il joint histogram.

**Perché interpolazione bilineare per l'immagine e nearest neighbor per la maschera?** La bilineare produce un'intensità stimata plausibile per coordinate reali; la maschera deve restare strettamente binaria, quindi si evita qualunque valore intermedio.

**Perché ruotare attorno al centro invece che all'origine?** È un pivot più naturale per un'immagine ed evita spostamenti artificiali; il ground truth però è espresso rispetto all'origine, da cui la necessità di `convert_center_to_origin_params`.

**Il multi-start garantisce il massimo globale?** No, riduce solo la dipendenza dal punto di partenza.

**Una MI più alta garantisce un allineamento corretto?** No: è il criterio ottimizzato, ma va verificato anche con il ground truth e il controllo visivo.