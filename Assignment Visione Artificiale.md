> **DeadLine 09/04/2026 alle 23:59**
> Inviare tutto all'email community della prof.ssa. Lo Presti

Per massimizzare ka mutua informazione possiamo minimizzare il "meno" della mutua informazione

Le slide servino per descrivere quello che abbiamo fatto durante l'assignmet, descrivere il problemi e come li abbiamo risolti

L'ultima slide saranno tabelle che mostrano i vari output per i vari iperparametri

Mostrare anche le immagini trasformate con ciò che abbiamo trovato

I metodi per ottimizzare vanno provati tutti e prendiamo il migliore


Calcolare la deviazione standard
media mediana delle coppie
# Appunti

# L'Istogramma Congiunto (Joint Histogram)

## 1. Definizione e Meccanismo $(x, y)$

L'istogramma congiunto è una matrice $256 \times 256$ (per immagini a 8 bit) che rappresenta la relazione statistica tra due immagini, chiamiamole **A** e **B**.

Ogni cella della matrice alle coordinate $(x, y)$ indica:

- **$x$**: l'intensità del pixel nell'immagine A alla posizione $(i, j)$.
- **$y$**: l'intensità del pixel nell'immagine B alla **stessa** posizione $(i, j)$.

**Il processo:** Lo script scorre tutti i pixel $(i, j)$ di entrambe le immagini contemporaneamente. Se nel punto $(0,0)$ l'immagine A ha valore 100 e l'immagine B ha valore 100, il software aggiunge "+1" nella cella $(100, 100)$ dell'istogramma.

## 2. Il Caso dell'Identità: La Diagonale

Se le due immagini sono identiche, per ogni pixel avremo sempre $x = y$.

- **Risultato visivo:** Tutte le occorrenze si accumuleranno sulla **diagonale principale** della matrice (quella che va dall'angolo in basso a sinistra $(0,0)$ all'angolo in alto a destra $(255,255)$).
    
- **Significato:** Non c'è dispersione. Se conosco il valore di un pixel in A, so con certezza assoluta che in B avrà lo stesso valore.
    

## 3. Perché l'Entropia Congiunta $H(A, B)$ non aumenta?

L'Entropia misura l'incertezza (o il disordine).

- In un'immagine singola, l'**Entropia Marginale $H(A)$** misura quanto sono vari i grigi in quell'immagine.
    
- L'**Entropia Congiunta $H(A, B)$** misura l'incertezza combinata della coppia.


>[!nota] Se le immagini sono identiche, l'istogramma congiunto è "ordinatissimo" (una linea sottile). Poiché non c'è nuovo disordine aggiungendo la seconda immagine, l'entropia totale non cresce:


## 4. Cosa succede se le immagini cambiano?

1. **Immagini correlate ma diverse (es. contrasto diverso):** La diagonale diventa una "nuvola" allungata lungo la diagonale. $H(A, B)$ inizia a crescere.
    
2. **Immagini sfasate (misalignment):** Se sposti l'immagine B di 10 pixel a destra, i pixel corrispondenti non avranno più lo stesso valore. La diagonale "esplode" in una nuvola diffusa su tutto l'istogramma.
    
3. **Immagini totalmente diverse:** L'istogramma appare come una macchia informe senza una direzione precisa. In questo caso $H(A, B)$ è molto alta e la Mutua Informazione (MI) tende a zero.

>[!important] L'istogramma congiunto è come un **test di fedeltà**:
>
>- **Più i punti sono concentrati sulla diagonale**, più le immagini sono simili/allineate.
>- **Più i punti sono sparsi**, più le immagini sono diverse o mal allineate
