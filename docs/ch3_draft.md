# Chapter 3 — I Due Modelli

---

## 3.1 HRNet-W48 e OCR

### HRNet (High-Resolution Network)

HRNet è un'architettura CNN progettata da Sun et al. per la segmentazione semantica ad alta risoluzione. La sua innovazione centrale è il mantenimento di un **branch ad alta risoluzione per tutta la durata della rete**, in parallelo con branch a risoluzioni progressivamente inferiori.

Le reti convolutive tradizionali, come ResNet, comprimono progressivamente la risoluzione spaziale per aumentare il campo recettivo e ridurre il costo computazionale: al termine dell'encoder, la mappa di feature è tipicamente 1/32 dell'immagine originale. La risoluzione viene poi parzialmente recuperata nel decoder, ma le informazioni spaziali perse non sono più recuperabili interamente.

HRNet adotta una struttura radicalmente diversa: parte da un singolo branch ad alta risoluzione e aggiunge branch a risoluzione inferiore in modo incrementale, uno per stadio. A ogni stadio, tutti i branch esistenti scambiano informazioni tra loro attraverso operazioni di **fusione multi-scala**: i branch a bassa risoluzione forniscono contesto semantico globale, i branch ad alta risoluzione forniscono dettaglio spaziale preciso. Il branch ad alta risoluzione non viene mai interrotto; la sua feature map è presente e arricchita dall'inizio alla fine del forward pass.

La variante **W48** indica che il branch ad alta risoluzione ha 48 canali. I branch a risoluzione progressivamente inferiore ne hanno rispettivamente 96, 192 e 384. Questa configurazione conferisce al modello un'ampia capacità di rappresentazione, al costo di un numero totale di parametri elevato: circa **70.5 milioni**.

L'output di HRNet è una mappa di feature che combina le rappresentazioni di tutti i branch, con la risoluzione del branch più alto (1/4 dell'immagine originale). Questa mappa viene poi passata alla testa OCR.

### OCR (Object-Contextual Representations)

Anche con feature ad alta risoluzione, la rappresentazione di ogni pixel rimane prevalentemente locale: sa poco del contesto semantico della regione a cui appartiene. La testa OCR, proposta da Yuan et al., arricchisce ogni pixel con informazioni sulle regioni semantiche a cui probabilmente appartiene.

Il meccanismo funziona in tre passi. Nel primo, vengono stimate **regioni oggetto morbide** (soft object regions) a partire dalle feature intermedie dell'encoder: per ogni classe (sfondo e difetto), si calcola una mappa di probabilità che indica quanto ogni pixel appartiene a quella classe, ancora prima della decisione finale.

Nel secondo passo, per ogni pixel si calcola una **rappresentazione contestuale**: si pesa la feature media di ciascuna regione oggetto in base alla probabilità che il pixel appartenga a quella regione. Un pixel con alta probabilità di essere un difetto riceve un peso elevato dalla rappresentazione media della regione "difetto", e un peso basso dalla rappresentazione media dello sfondo.

Nel terzo passo, la rappresentazione contestuale viene concatenata alle feature originali del pixel, arricchendola con informazioni sulla classe di appartenenza. Il risultato è che ogni pixel, nel decidere la propria etichetta finale, non si basa solo sulle proprie feature locali, ma anche su una sintesi delle caratteristiche dell'intera regione semantica a cui probabilmente appartiene: questo migliora la coerenza della segmentazione, specialmente ai confini tra regioni.

### Configurazione di addestramento

HRNet-W48+OCR viene addestrato con ottimizzatore **SGD con momentum** (0.9) e weight decay. Il training include una **loss ausiliaria** applicata all'output intermedio prodotto prima della testa OCR, con peso 0.4 rispetto alla loss principale: questa tecnica supervisiona anche i livelli intermedi, facilitando l'addestramento dei layer profondi attraverso un gradiente più diretto. La loss principale e quella ausiliaria sono entrambe combinazioni di Binary Cross-Entropy e Dice Loss. Il numero totale di parametri è circa **70.5 milioni**.

---

## 3.2 SegFormer-B2

### Encoder Mix Transformer (4 stadi)

SegFormer-B2 usa un encoder gerarchico composto da quattro stadi, ognuno dei quali elabora la feature map a una risoluzione diversa.

All'ingresso di ogni stadio, una **patch embedding convoluzionale** riduce la risoluzione spaziale e aumenta la dimensionalità dei vettori. La convoluzione ha kernel più grande del suo stride, quindi le patch si sovrappongono: questo preserva la continuità ai bordi e facilita il rilevamento di confini precisi dei difetti. Le dimensioni uscenti dai quattro stadi, per input 512×512, sono: 128×128 con 64 canali (stadio 1), 64×64 con 128 canali (stadio 2), 32×32 con 320 canali (stadio 3), 16×16 con 512 canali (stadio 4).

Ogni stadio contiene N blocchi Transformer in sequenza. SegFormer-B2 usa 3, 4, 6, 3 blocchi ai quattro stadi. Ogni blocco segue la struttura: LayerNorm, poi Efficient Multi-Head Self-Attention con connessione di salto, poi LayerNorm, poi Mix-FFN con connessione di salto.

L'**attenzione efficiente** con riduzione spaziale (SRA) riduce le Key e i Value tramite una convoluzione con fattore di riduzione R prima del calcolo dell'attenzione. I fattori R sono 8, 4, 2, 1 ai quattro stadi rispettivamente. Al primo stadio, la mappa 128×128 viene ridotta a 16×16 per K e V, portando la matrice di attenzione da 16384×16384 a 16384×256: una riduzione di sessantaquattro volte. La Query rimane a piena risoluzione, quindi ogni posizione interroga comunque il contesto globale dell'immagine, ma attraverso un sommario ridotto. Agli stadi profondi, dove la risoluzione è già bassa, R=1 e l'attenzione è completa. Il numero di teste per stadio è 1, 2, 5, 8: agli stadi profondi, dove le feature sono semanticamente più ricche, più teste consentono di catturare relazioni di diversa natura simultaneamente.

Il **Mix-FFN** sostituisce il Feed-Forward Network standard con una versione che include una convoluzione 3×3 depthwise tra le due proiezioni lineari. La sequenza completa è: Linear, convoluzione 3×3 depthwise, attivazione GELU, Linear. La convoluzione locale introduce implicitamente informazioni sulla posizione spaziale relativa, eliminando la necessità di encoding posizionali fissi come in ViT originale. Questo migliora la generalizzazione a immagini di dimensioni diverse dall'addestramento, una proprietà rilevante quando si applica un modello pre-addestrato a un dominio con risoluzioni diverse.

### Decoder all-MLP

Le feature dei quattro stadi vengono unite da un decoder intenzionalmente semplice. Ogni mappa di feature viene prima proiettata a 256 canali tramite una trasformazione lineare. Le mappe vengono poi portate alla stessa risoluzione (128×128) tramite interpolazione bilineare. Le quattro mappe risultanti vengono concatenate in un tensore con 1024 canali (quattro stage da 256 canali ciascuno). Una prima trasformazione lineare riduce a 256 canali; una seconda produce i logit finali per ogni classe (sfondo e difetto). L'output a 128×128 viene infine campionato alla risoluzione originale dell'immagine tramite interpolazione bilineare.

La semplicità del decoder è intenzionale: l'encoder gerarchico con self-attention a ogni stadio produce feature già ricche e ben allineate tra le scale. Non sono necessarie connessioni di salto in stile UNet, convoluzioni trasposte, né moduli di attenzione nel decoder.

### Configurazione di addestramento

SegFormer-B2 viene addestrato con ottimizzatore **AdamW** con learning rate iniziale di 6e-5 e weight decay. Lo scheduler è **CosineAnnealingLR**: il learning rate decresce gradualmente seguendo una curva coseno fino quasi a zero nel corso delle 100 epoche massime. Il backbone è pre-addestrato su **ImageNet-22k** (circa 14 milioni di immagini, oltre 21000 classi), il che fornisce un punto di partenza semanticamente ricco: fondamentale nel regime a basso numero di dati di MVTec AD. Il numero totale di parametri è circa **27.4 milioni**.

---

## 3.3 Confronto Architetturale

Le due architetture rappresentano approcci fondamentalmente diversi allo stesso problema. La tabella seguente riassume le differenze principali.

| Aspetto | HRNet-W48+OCR | SegFormer-B2 |
|---|---|---|
| Paradigma | CNN | Transformer |
| Parametri | ~70.5 M | ~27.4 M |
| Contesto globale | Indiretto (fusione tra branch) | Diretto (self-attention) |
| Multi-scala | Branch paralleli sempre attivi | Stadi sequenziali a risoluzione decrescente |
| Decoder | OCR (contestuale, complesso) | MLP (lineare, semplice) |
| Bias induttivo | Forte (località, equivarianza) | Debole (appreso dai dati) |
| Ottimizzatore | SGD con momentum | AdamW |
| Pre-training | ImageNet-1k | ImageNet-22k |

Il **bias induttivo** è la differenza concettuale più profonda. Una CNN assume, per costruzione, che i pixel vicini siano più informativi di quelli lontani: il filtro 3×3 guarda un intorno locale e questo vincolo è incorporato nell'architettura stessa, non nei pesi. Questa assunzione è quasi sempre valida per immagini naturali, e permette alle CNN di apprendere buone rappresentazioni anche con dataset relativamente piccoli: l'architettura "guida" l'apprendimento verso le relazioni locali, riducendo lo spazio di ipotesi da esplorare.

Un Transformer non ha questo vincolo. La self-attention tratta tutte le posizioni dell'immagine come potenzialmente ugualmente rilevanti, indipendentemente dalla loro distanza. Questo rende l'architettura più flessibile: può catturare relazioni a lungo raggio in un singolo passo, senza la propagazione indiretta attraverso strati multipli che caratterizza le CNN. Per contro, ha bisogno di più dati per imparare quali relazioni sono rilevanti, poiché non parte con ipotesi incorporate sulla struttura dello spazio visivo.

Nel contesto di MVTec AD, questo tradeoff è particolarmente interessante. Il dataset è piccolo (poche decine di immagini difettose per categoria), il che dovrebbe teoricamente favorire la CNN. Tuttavia, SegFormer compensa con un pre-addestramento su ImageNet-22k, un dataset enormemente più grande di quello usato per HRNet: le rappresentazioni apprese su milioni di immagini variate forniscono un punto di partenza robusto per il fine-tuning su piccoli dataset industriali, riducendo la dipendenza dal bias induttivo strutturale.

Diversi tipi di difetti su MVTec AD presentano caratteristiche non locali: un graffio su una vite si estende per decine di pixel, una deviazione in una struttura a griglia è definita dal pattern globale, un cavo mancante è rilevabile solo comprendendo la struttura completa del fascio. Questi difetti beneficiano direttamente della capacità della self-attention di integrare contesto globale in un singolo strato, piuttosto che ricostruirlo indirettamente attraverso la fusione multi-scala di HRNet.

La scelta dell'ottimizzatore riflette la natura dei due modelli: SGD con momentum converge in modo più aggressivo e tende a trovare soluzioni in regioni piatte dello spazio dei parametri, ed è storicamente preferito per addestrare CNN su task di visione. AdamW adatta il learning rate per ogni parametro e risulta più efficace per il fine-tuning di modelli pre-addestrati su nuovi domini, dove i pesi di partenza sono già ben calibrati e aggiornamenti adattativi permettono di preservarli laddove già funzionano.
