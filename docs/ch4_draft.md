# Chapter 4 — Dataset e Metodologia

---

## 4.1 Il Dataset MVTec AD

MVTec Anomaly Detection (MVTec AD) è il benchmark di riferimento per la segmentazione e il rilevamento di anomalie in contesti industriali. Il dataset comprende **15 categorie di prodotti industriali**, suddivise in oggetti (bottiglia, vite, transistor, ecc.) e texture (tappeto, griglia, piastrella, ecc.), per un totale di oltre 5000 immagini ad alta risoluzione acquisite in condizioni controllate.

Ogni categoria è strutturata in due insiemi: `train/good/` contiene immagini di prodotti privi di difetti, usate tradizionalmente per l'addestramento in regime non supervisionato; `test/` contiene sia immagini normali sia immagini difettose, ognuna corredata da una maschera binaria annotata a mano in `ground_truth/`, che identifica i pixel difettosi con precisione sub-pixel.

In questo lavoro vengono utilizzate **13 delle 15 categorie disponibili**. La categoria leather è esclusa per indisponibilità del dato sperimentale al momento della raccolta, un confine noto e dichiarato dello studio. La categoria toothbrush ha evidenziato un risultato di interesse metodologico: HRNet+OCR non ha raggiunto la convergenza su questa categoria, un fallimento consistente con il comportamento generale del modello nel regime a basso numero di dati e con il deficit di recall osservato nelle categorie più difficili. Per mantenere il confronto a coppie, ovvero con risultati validi per entrambi i modelli su ogni categoria inclusa, SegFormer non è stato valutato su toothbrush. Le 13 categorie incluse coprono un'ampia varietà di materiali (metallo, plastica, tessuto, legno) e tipologie di difetto: rotture, graffi, contaminazioni, deformazioni, difetti di assemblaggio e anomalie di texture.

Il numero di immagini difettose per categoria varia da circa 20 a 70, configurando un regime di dati scarsi (low-data regime) che costituisce una delle sfide principali di questo benchmark. La varietà morfologica dei difetti è elevata anche all'interno della stessa categoria: per la capsule, ad esempio, i difetti includono ammaccature, graffi, sbavature di colore e rotture del rivestimento.

---

## 4.2 Preparazione dei Dati

Poiché l'obiettivo è la segmentazione supervisionata, le immagini di addestramento utilizzate provengono dal sottoinsieme `test/` di MVTec AD, che è l'unico a fornire maschere annotate. Per ogni categoria, lo script `prepare_splits.py` raccoglie le immagini difettose con le relative maschere da `ground_truth/` e aggiunge una quota di immagini normali pari a circa il 20% rispetto alle immagini difettose, in modo da esporre il modello anche a esempi privi di anomalie.

Il dataset così composto viene suddiviso con uno **split stratificato 60/20/20** (training/validazione/test). La stratificazione garantisce che ogni tipo di difetto sia rappresentato proporzionalmente in tutti e tre gli insiemi, evitando che alcune classi di difetto compaiano solo in validazione o test. L'output è costituito da tre file JSON (train, val, test), ognuno contenente per ciascuna immagine: il percorso dell'immagine, il percorso della maschera, la categoria e il tipo di difetto.

La classe `MVTecADDataset` carica immagini e maschere, le ridimensiona a **512×512 pixel** e normalizza i valori RGB con le statistiche ImageNet (media e deviazione standard per canale), necessarie per entrambi i backbone pre-addestrati. Durante l'addestramento vengono applicate le seguenti augmentazioni:

- flip orizzontale e verticale (probabilità 50% ciascuno)
- rotazione casuale di 90°
- shift e rotazione fino a 45°
- variazioni di luminosità, contrasto e saturazione
- rumore casuale

In validazione e test non viene applicata alcuna augmentazione, in modo che le metriche riflettano le prestazioni reali del modello su input non modificati.

---

## 4.3 Configurazione di Addestramento

Entrambi i modelli sono addestrati con la stessa **loss combinata BCE + Dice**. La Binary Cross-Entropy (BCE) penalizza ogni pixel individualmente, ma in presenza di forte sbilanciamento delle classi, dove i pixel difettosi occupano tipicamente il 2-3% dell'immagine, un modello che predice sempre lo sfondo ottimizza comunque la BCE. La Dice Loss misura la sovrapposizione tra maschera predetta e maschera reale come rapporto tra l'intersezione e la somma delle aree, penalizzando direttamente la mancanza di rilevamento dei difetti anche quando questi sono rari. La combinazione delle due funzioni forza il modello a trovare i difetti pur mantenendo la calibrazione sul fondo.

Per HRNet+OCR, la funzione di loss include un contributo ausiliario (peso 0.4) applicato all'output intermedio del modulo OCR, in aggiunta alla loss principale sull'output finale. Questo termine ausiliario è parte integrante dell'architettura originale e migliora la stabilità dell'addestramento.

Le configurazioni di ottimizzazione adottate corrispondono alle impostazioni di riferimento indicate dagli autori originali di ciascun modello: AdamW con cosine annealing per SegFormer (Xie et al., 2021) e SGD con momentum per HRNet+OCR (Sun et al., 2019). Questa scelta segue la prassi consolidata negli studi comparativi di architetture: valutare i modelli nelle loro configurazioni canoniche permette di isolare le differenze architetturali piuttosto che confonderle con gli effetti del tuning degli iperparametri. I risultati riflettono pertanto le architetture come progettate e ottimizzate dai rispettivi autori.

Ogni esperimento utilizza le seguenti impostazioni:

- **Ottimizzatore:** AdamW (lr = 6e-5) per SegFormer; SGD con momentum 0.9 per HRNet+OCR
- **Learning rate schedule:** CosineAnnealingLR per SegFormer; decadimento costante per HRNet+OCR
- **Mixed precision (float16):** abilitata dove possibile, riduce l'utilizzo di memoria GPU e accelera il training senza impatto misurabile sulla qualità
- **Gradient accumulation:** consente batch virtuali più grandi su hardware con memoria limitata (ambiente Colab)
- **Massimo 100 epoche** per ciascun esperimento
- **Early stopping** con patience di 20 epoche; viene salvato il checkpoint con il miglior IoU di validazione

---

## 4.4 Metriche di Valutazione

Le metriche di segmentazione sono calcolate sul test split al checkpoint selezionato dal miglior IoU di validazione. Tutte le metriche operano a livello di pixel e confrontano la maschera binaria predetta con la maschera annotata.

**IoU (Intersection over Union):** area di intersezione tra maschera predetta e maschera reale, divisa per la loro unione. È la metrica principale del benchmark: un modello che predice perfettamente ottiene IoU = 1, un modello che non trova mai il difetto ottiene IoU = 0.

**Dice coefficient:** definito come 2 × |P ∩ R| / (|P| + |R|), è equivalente all'F1 score a livello di pixel. Dà peso doppio ai veri positivi rispetto a IoU ed è spesso più intuitivo per la valutazione clinica e industriale.

**Precision:** dei pixel predetti come difettosi, la frazione che lo è effettivamente. Una precision alta indica pochi falsi allarmi.

**Recall:** dei pixel effettivamente difettosi, la frazione che viene rilevata. Un recall alto indica che il modello trova la maggior parte del difetto, anche a costo di qualche falso positivo.

Le quattro metriche sono complementari: IoU e Dice sintetizzano la qualità complessiva della segmentazione; precision e recall scompongono la natura degli errori, distinguendo tra modelli che segnalano troppo (bassa precision) e modelli che segnalano troppo poco (basso recall).
