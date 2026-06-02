# Chapter 1 — Introduzione

---

## 1.1 Contesto e Motivazione

L'ispezione visiva è una fase critica nei processi di produzione industriale. Rilevare difetti su prodotti come bottiglie, cavi, capsule o viti garantisce la qualità del prodotto finale, riduce i costi legati ai resi e alle rilavorazioni, e previene guasti a valle nella catena di distribuzione. Tradizionalmente, questo compito è affidato a operatori umani che esaminano i prodotti su una linea di montaggio, ma questo approccio presenta limiti evidenti: la fatica dell'operatore degrada l'accuratezza nel tempo, la velocità delle linee moderne supera la capacità di attenzione umana sostenuta, e il costo del lavoro qualificato è significativo.

I sistemi automatici di visione artificiale offrono un'alternativa affidabile. I primi sistemi si basavano su regole scritte a mano, soglie di intensità o analisi statistiche di texture. Con l'avvento del deep learning, i classificatori neurali hanno reso possibile distinguere pezzi difettosi da quelli normali con accuratezza elevata. Tuttavia, la classificazione risponde solo alla domanda "c'è un difetto?": non dice dove si trova, né quanto è esteso.

Per molte applicazioni industriali, una risposta del tipo "difetto rilevato" non è sufficiente. Gli operatori devono sapere dove si trova esattamente il difetto per decidere se scartare il pezzo, ripararlo, o investigare la causa radice nel processo produttivo. Questo richiede la **segmentazione semantica**: l'assegnazione di un'etichetta a ogni singolo pixel dell'immagine, con il risultato di una mappa binaria che identifica con precisione i pixel difettosi.

La segmentazione pixel-per-pixel pone sfide specifiche nel contesto industriale. I dataset di difetti reali sono piccoli: raccogliere immagini di prodotti difettosi richiede tempo, e non sempre è possibile generare difetti artificialmente in modo realistico. Le categorie di difetti sono spesso numerose e morfologicamente diverse anche all'interno dello stesso prodotto. La variabilità dei prodotti tra categorie (metalli, tessuti, componenti elettronici) fa sì che un sistema addestrato su una categoria non si trasferisca direttamente a un'altra.

Il benchmark accademico di riferimento per questo problema è **MVTec Anomaly Detection (MVTec AD)**, composto da 15 categorie di prodotti industriali, ciascuna con immagini normali e immagini difettose corredate da maschere pixel-per-pixel annotate a mano. MVTec AD è il dataset standard per valutare e confrontare algoritmi di anomaly detection e segmentazione industriale. In questo lavoro vengono utilizzate **13 delle 15 categorie** disponibili. La categoria leather è esclusa per indisponibilità del dato sperimentale al momento della raccolta. La categoria toothbrush ha prodotto un risultato metodologicamente rilevante: HRNet+OCR non ha raggiunto la convergenza su questa categoria, un comportamento coerente con la difficoltà generale del modello nel regime a basso numero di dati, discusso nel Capitolo 4; SegFormer non è stato valutato su toothbrush per mantenere il confronto strettamente a coppie, garantendo che ogni categoria inclusa disponga di risultati validi per entrambi i modelli.

---

## 1.2 Domande di Ricerca

Il panorama della segmentazione semantica è stato dominato per anni dalle reti convoluzionali (CNN). Negli ultimi anni, le architetture Transformer, nate nell'elaborazione del linguaggio naturale, sono state adattate al dominio della visione e hanno mostrato risultati competitivi su benchmark di grandi dimensioni. La domanda naturale, in un contesto industriale a dati limitati come MVTec AD, è se questo vantaggio si mantenga.

Questa tesi si concentra su due domande di ricerca:

**RQ1:** Le architetture Transformer superano le CNN classiche nella segmentazione di difetti su dataset industriali di piccole dimensioni?

**RQ2:** A parità di qualità della segmentazione, qual è il costo computazionale di ciascun approccio?

La prima domanda chiede se la self-attention globale, che permette a ogni pixel di consultare direttamente ogni altro pixel dell'immagine, sia più vantaggiosa rispetto alla convoluzione locale in un regime di dati scarsi. I modelli basati su Transformer apprendono le proprie rappresentazioni dai dati senza assumere a priori che i pixel vicini siano più rilevanti di quelli lontani: questa mancanza di bias induttivo strutturale può essere uno svantaggio quando i dati sono pochi. Tuttavia, il pre-addestramento su dataset di grandi dimensioni può compensare questa debolezza.

La seconda domanda è rilevante per la pratica industriale: un modello che ottiene il 2% in più di IoU ma richiede molte più risorse computazionali potrebbe non essere la scelta giusta per una linea di produzione ad alta velocità. In questo lavoro vengono confrontati il tempo totale di addestramento e il numero di parametri dei due modelli.

I due modelli messi a confronto sono **HRNet-W48 con OCR** (CNN) e **SegFormer-B2** (Transformer). Entrambi sono addestrati e valutati nelle stesse condizioni su tutte e 13 le categorie.

---

## 1.3 Struttura della Tesi

Il **Capitolo 2** introduce il background teorico necessario: le reti convoluzionali per la segmentazione, il meccanismo di self-attention, l'evoluzione da ViT a SegFormer, e il contesto dell'anomaly detection industriale con una rassegna dei lavori correlati.

Il **Capitolo 3** descrive in dettaglio i due modelli confrontati: l'architettura di HRNet-W48+OCR con la testa OCR, quella di SegFormer-B2 con il decoder all-MLP, e un confronto strutturato tra i due approcci che mette in luce le differenze fondamentali di paradigma.

Il **Capitolo 4** presenta il dataset MVTec AD, la pipeline di preparazione dei dati, le augmentazioni, e la metodologia di addestramento e valutazione condivisa dai due modelli.

Il **Capitolo 5** riporta e analizza i risultati sperimentali: metriche di segmentazione per categoria, confronto computazionale, e un'analisi degli errori che mette in relazione le caratteristiche dei difetti con i punti di forza e debolezza di ciascun modello.

Il **Capitolo 6** conclude la tesi con una sintesi dei risultati, le limitazioni del lavoro, e le direzioni future.
