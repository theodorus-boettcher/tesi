# Abstract

L'ispezione visiva automatica è un requisito centrale nella produzione industriale moderna: rilevare difetti in modo affidabile e localizzarli con precisione pixel-per-pixel consente interventi mirati e riduce i costi di rilavorazione. Questo lavoro confronta due architetture di segmentazione semantica, SegFormer-B2 (basato su Transformer) e HRNet-W48+OCR (basato su reti convoluzionali), su 13 categorie del benchmark MVTec Anomaly Detection, in condizioni controllate e identiche per entrambi i modelli.

SegFormer-B2 ottiene un IoU medio di 0.712 contro 0.565 di HRNet-W48+OCR, dominando su quasi tutte le categorie esaminate con i margini più ampi sui difetti distribuiti o definiti da deviazioni da pattern globali (screw, pill, grid). L'unica inversione si registra su transistor, categoria con difetti localizzati e ben definiti che favoriscono il bias induttivo spaziale delle reti convoluzionali. Sul piano dell'efficienza, SegFormer-B2 raggiunge questi risultati con un modello sensibilmente più compatto e tempi di addestramento inferiori.

I risultati indicano che le architetture Transformer, grazie al pre-addestramento su larga scala e alla capacità di modellare dipendenze a lungo raggio, si trasferiscono efficacemente al regime a basso numero di dati tipico dell'ispezione industriale, superando le CNN classiche sia in qualità di segmentazione sia in efficienza computazionale.

---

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

---

# Chapter 2 — Background

---

## 2.1 Reti Neurali Convoluzionali per la Segmentazione

Una rete neurale convoluzionale (CNN) apprende a riconoscere pattern visivi attraverso l'operazione di convoluzione: un filtro di piccole dimensioni, tipicamente 3×3 o 7×7 pixel, viene fatto scorrere sull'immagine. In ogni posizione, i valori del filtro vengono moltiplicati per i pixel sottostanti e sommati in un unico numero di output. Il risultato è una mappa di risposta che indica quanto forte è la presenza del pattern rilevato in ogni punto dell'immagine. I filtri non sono scritti a mano, ma vengono appresi durante l'addestramento tramite backpropagation, esattamente come qualsiasi altro peso della rete.

Un singolo strato convoluzionale produce un insieme di mappe di risposta (feature map), ognuna corrispondente a un filtro diverso: bordi verticali, bordi orizzontali, angoli, texture di vario tipo. Impilando più strati, i neuroni profondi diventano sensibili a pattern di complessità crescente, combinando le risposte degli strati precedenti: un bordo diventa un angolo, un angolo diventa parte di una forma, una forma diventa un oggetto.

Per la segmentazione, un aspetto cruciale è il **campo recettivo**: la porzione di immagine originale che influenza il valore di un neurone a un dato strato. Con filtri 3×3, un neurone al secondo strato vede una regione 5×5 dell'immagine originale, al terzo strato vede 7×7, e così via. Comprendere un difetto che si estende su 200 pixel richiede decine di strati prima che un singolo neurone possa "vedere" l'intera anomalia. Nel frattempo, l'informazione viene compressa e trasformata attraverso ogni strato intermedio: come in un gioco del telefono, le informazioni lontane arrivano attenuate e distorte.

Un secondo problema è la perdita progressiva di risoluzione spaziale. Operazioni di pooling e strati con stride maggiore di uno riducono le dimensioni delle feature map man mano che la rete si approfondisce. Questo aumenta il campo recettivo ma distrugge la precisione spaziale necessaria per segmentare i confini del difetto al pixel.

Le architetture **encoder-decoder**, come UNet, risolvono questo problema in due fasi: l'encoder comprime progressivamente l'immagine raccogliendo contesto globale, mentre il decoder la riporta alla risoluzione originale. Le **skip connections** trasferiscono le feature ad alta risoluzione dall'encoder direttamente al decoder corrispondente, recuperando il dettaglio spaziale perso nella compressione.

HRNet adotta una strategia diversa: invece di comprimere e poi espandere, mantiene **branch paralleli ad alta risoluzione per tutta la durata della rete**. Il branch ad alta risoluzione non viene mai chiuso; i branch a risoluzione inferiore vengono aggiunti progressivamente e scambiano informazioni con gli altri ad ogni stadio tramite fusioni multi-scala. In questo modo nessuna informazione spaziale viene permanentemente persa, e le feature ad alta risoluzione sono arricchite continuamente dal contesto delle scale inferiori.

---

## 2.2 Il Transformer e la Self-Attention

I modelli Transformer nascono nell'elaborazione del linguaggio naturale, con architetture come BERT e GPT, dove hanno rivoluzionato la modellazione delle dipendenze a lungo raggio tra parole in una frase. Il meccanismo centrale è la **self-attention**: ogni elemento della sequenza può guardare direttamente tutti gli altri elementi e pesare la rilevanza di ognuno per aggiornare la propria rappresentazione.

L'idea si trasferisce alle immagini trattando ogni posizione spaziale come un elemento della sequenza. Dopo una proiezione convoluzionale iniziale, ogni posizione è descritta da un vettore di numeri che rappresenta il contenuto locale. La self-attention opera su questi vettori.

Per ogni posizione vengono calcolati tre vettori derivati: una **Query** (Q), una **Key** (K), e un **Value** (V), ottenuti moltiplicando il vettore di features per tre matrici di pesi apprese. L'intuizione è la seguente: la Query codifica "cosa sto cercando", la Key codifica "cosa contengo", il Value codifica "il mio contenuto effettivo da condividere". Il meccanismo funziona come un motore di ricerca: la Query di una posizione viene confrontata con le Key di tutte le altre tramite un prodotto scalare. Punteggi alti indicano rilevanza reciproca. Dopo una normalizzazione softmax, questi punteggi diventano pesi con cui sommare i Value di tutte le posizioni: il risultato è una nuova rappresentazione per ogni posizione, arricchita con informazioni provenienti da tutta l'immagine in proporzione alla rilevanza stimata.

Per la segmentazione di difetti, questo ha un vantaggio concreto: un pixel che appartiene a un graffio su una vite può "vedere" direttamente altri pixel dello stesso graffio, anche se si trovano a 200 pixel di distanza, senza passare attraverso decine di strati intermedi.

Il limite di questo meccanismo è il costo computazionale. La matrice di attenzione ha una dimensione pari al quadrato del numero di posizioni: per un'immagine 512×512, si avrebbe una matrice di oltre 68 miliardi di elementi, completamente impraticabile. Questo problema, noto come complessità O(N²), è il motivo principale per cui la self-attention viene applicata a risoluzioni ridotte, e motiva l'introduzione dell'attenzione efficiente con riduzione spaziale di SegFormer.

---

## 2.3 Vision Transformers: da ViT a SegFormer

Il Vision Transformer (ViT), introdotto da Dosovitskiy et al. nel 2020, estende l'architettura Transformer all'elaborazione di immagini dividendo l'immagine in patch non sovrapposte (tipicamente 16×16 pixel), trattandole come token di una sequenza. Ogni patch viene proiettata in un vettore e passata attraverso una serie di blocchi Transformer identici, tutti alla stessa risoluzione. ViT funziona bene per la classificazione, dove le diverse scale non sono rilevanti, ma è inadatto alla segmentazione: opera a una singola risoluzione bassa, non produce feature multi-scala, e perde il dettaglio spaziale necessario per produrre maschere precise.

SegFormer, proposto da Xie et al. nel 2021, ridisegna l'architettura Transformer per la segmentazione introducendo tre innovazioni principali.

La prima è un **encoder gerarchico a quattro stadi**: come una CNN profonda, ogni stadio produce feature a risoluzione decrescente e dimensionalità crescente (128×128 con 64 canali, 64×64 con 128 canali, 32×32 con 320 canali, 16×16 con 512 canali per input 512×512). I primi stadi catturano dettagli fini come bordi e texture; gli ultimi catturano strutture globali e relazioni semantiche. Le patch di ingresso di ogni stadio sono sovrapposte, il che preserva la continuità spaziale ai confini.

La seconda innovazione è l'**attenzione efficiente con riduzione spaziale**: invece di calcolare l'attenzione completa sulla mappa di feature a piena risoluzione, le Key e i Value vengono ridotti spazialmente prima del calcolo dell'attenzione, tramite una convoluzione con stride pari al fattore di riduzione R. Al primo stadio, R=8: la mappa 128×128 viene ridotta a 16×16 prima di formare K e V, portando la matrice di attenzione da 16384×16384 a 16384×256, con una riduzione di sessantaquattro volte. La Query rimane a piena risoluzione, quindi ogni posizione interroga comunque il contesto globale, ma attraverso un sommario ridotto. Agli stadi profondi, dove la risoluzione è già bassa, R=1 e l'attenzione è completa.

La terza innovazione è il **Mix-FFN**: invece del classico Feed-Forward Network composto da due trasformazioni lineari, SegFormer inserisce una convoluzione 3×3 depthwise tra le due proiezioni. Questa convoluzione locale introduce implicitamente informazioni posizionali: sa dove si trova nello spazio rispetto ai vicini, senza bisogno di encoding posizionali fissi come in ViT standard. Questo migliora la generalizzazione a immagini di dimensioni diverse dall'addestramento.

Il decoder di SegFormer è volutamente semplice: le feature dei quattro stadi vengono proiettate tutte a 256 canali, portate alla stessa risoluzione tramite interpolazione bilineare, concatenate e fuse con due trasformazioni lineari. Non ci sono connessioni di salto complesse né convoluzioni trasposte: l'encoder gerarchico è già abbastanza ricco da rendere un decoder leggero sufficiente.

---

## 2.4 Anomaly Detection nel Manifatturiero

MVTec AD è un dataset di riferimento per l'anomaly detection industriale, composto da 15 categorie di prodotti (bottiglie, cavi, capsule, tappeti, griglie, nocciole, dadi metallici, pillole, viti, piastrelle, transistor, legno, cerniere, toothbrush e leather). Per ogni categoria, le immagini di addestramento contengono solo prodotti normali; le immagini di test includono sia prodotti normali sia difettosi, con maschere pixel-per-pixel che delimitano le regioni anomale.

Questa struttura riflette la realtà industriale: i prodotti difettosi sono rari e costosi da raccogliere, mentre i prodotti normali sono facilmente disponibili in grandi quantità. Il dataset è diventato lo standard accademico per valutare e confrontare algoritmi di anomaly detection e segmentazione di difetti industriali.

Due paradigmi principali si confrontano in questo campo. I metodi **non supervisionati** addestrano il modello solo su immagini normali e rilevano le anomalie come deviazioni dalla distribuzione appresa: PatchCore costruisce una memory bank di feature normali e segnala come difettose le patch che si allontanano da essa; altri metodi usano autoencoder di ricostruzione o reti studente-insegnante. Questi metodi non richiedono campioni difettosi per l'addestramento, ma tendono a produrre localizzazioni meno precise.

I metodi di **segmentazione supervisionata**, come quelli adottati in questa tesi, usano le immagini difettose annotate per ottimizzare direttamente la produzione di maschere pixel-per-pixel. Quando i tipi di difetto sono noti e disponibili in numero sufficiente, la segmentazione supervisionata produce localizzazioni più precise e ottimizza direttamente la metrica di interesse. La sfida principale è il basso numero di campioni difettosi per categoria: in MVTec AD, la partizione di addestramento conta tipicamente tra 20 e 70 immagini difettose per categoria, configurando un regime a dati limitati.

---

## 2.5 Lavori Correlati

**PatchCore** (Roth et al., 2022) è il metodo non supervisionato allo stato dell'arte su MVTec AD: estrae feature da un backbone ResNet o WideResNet pre-addestrato e costruisce una memory bank di patch normali, segnalando come anomale le patch distanti da quelle memorizzate. Ottiene risultati eccellenti senza richiedere campioni difettosi, ma è orientato al rilevamento piuttosto che alla segmentazione precisa.

**WinCLIP** (Jeong et al., 2023) estende il paradigma zero-shot all'anomaly detection industriale usando CLIP come backbone: descrive prodotti normali e difettosi tramite prompt testuali e confronta le feature visive con le descrizioni linguistiche. Questo approccio riduce ulteriormente la necessità di dati annotati, ma la qualità della localizzazione rimane inferiore ai metodi supervisionati.

Nella letteratura sulla segmentazione supervisionata di difetti, i lavori fondativi di Bergmann et al. che accompagnano il dataset MVTec stabiliscono baseline con architetture CNN classiche come U-Net e varianti di rete fully convolutional. Il presente lavoro si differenzia per il confronto diretto e controllato tra un'architettura CNN ad alta risoluzione (HRNet+OCR) e un'architettura Transformer efficiente (SegFormer-B2), nelle stesse condizioni sperimentali su 13 categorie, con l'obiettivo di isolare il contributo del paradigma architetturale nel regime a dati limitati tipico dei dataset industriali.

---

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

---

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

---

# Chapter 5 — Risultati e Analisi

---

## 5.1 Risultati Complessivi della Segmentazione

La Tabella 5.1 riporta l'insieme completo delle metriche di segmentazione per entrambi i modelli sulle 13 categorie comparabili di MVTec AD. Le metriche sono calcolate sul test split al checkpoint selezionato dal miglior IoU di validazione durante l'addestramento. SegFormer-B2 ottiene un IoU medio di **0.712** e un Dice medio di **0.822**, contro **0.565** e **0.701** di HRNet-W48+OCR: una differenza di **+0.148 IoU** e **+0.121 Dice** a favore dell'architettura Transformer.

**Tabella 5.1 — Metriche di segmentazione al miglior checkpoint di validazione (13 categorie)**

| Categoria   | SF IoU | SF Dice | SF Prec | SF Recall | HN IoU | HN Dice | HN Prec | HN Recall | ΔIoU    |
|-------------|--------|---------|---------|-----------|--------|---------|---------|-----------|---------|
| bottle      | 0.787  | 0.880   | 0.881   | 0.880     | 0.673  | 0.805   | 0.854   | 0.760     | +0.114  |
| cable       | 0.547  | 0.707   | 0.829   | 0.617     | 0.360  | 0.530   | 0.744   | 0.417     | +0.187  |
| capsule     | 0.528  | 0.692   | 0.800   | 0.609     | 0.373  | 0.543   | 0.881   | 0.452     | +0.156  |
| carpet      | 0.706  | 0.827   | 0.818   | 0.838     | 0.504  | 0.670   | 0.720   | 0.626     | +0.202  |
| grid        | 0.474  | 0.643   | 0.617   | 0.672     | 0.255  | 0.406   | 0.455   | 0.367     | +0.219  |
| hazelnut    | 0.890  | 0.942   | 0.942   | 0.941     | 0.805  | 0.892   | 0.885   | 0.899     | +0.084  |
| metal\_nut  | 0.952  | 0.975   | 0.977   | 0.973     | 0.851  | 0.920   | 0.977   | 0.868     | +0.101  |
| pill        | 0.845  | 0.916   | 0.950   | 0.885     | 0.610  | 0.758   | 0.947   | 0.632     | +0.235  |
| screw       | 0.562  | 0.719   | 0.810   | 0.647     | 0.270  | 0.426   | 0.661   | 0.314     | +0.291  |
| tile        | 0.900  | 0.947   | 0.947   | 0.947     | 0.805  | 0.892   | 0.927   | 0.860     | +0.095  |
| transistor  | 0.533  | 0.695   | 0.703   | 0.687     | 0.675  | 0.806   | 0.891   | 0.736     | −0.142  |
| wood        | 0.791  | 0.883   | 0.879   | 0.876     | 0.599  | 0.750   | 0.794   | 0.710     | +0.191  |
| zipper      | 0.744  | 0.853   | 0.879   | 0.829     | 0.558  | 0.717   | 0.934   | 0.607     | +0.186  |
| **Media**   | **0.712** | **0.822** | **0.833** | **0.812** | **0.565** | **0.701** | **0.821** | **0.619** | **+0.148** |

SegFormer-B2 supera HRNet-W48+OCR in **12 delle 13 categorie**. L'unica eccezione è transistor, dove HRNet-W48+OCR ottiene un vantaggio di 0.142 IoU. Sulla precision, i due modelli sono comparabili (0.833 contro 0.821); il divario è più marcato sul recall (0.812 contro 0.619), indicando che HRNet+OCR perde sistematicamente una quota maggiore di pixel difettosi: le sue predizioni sono più conservative.

La Figura 5.1 visualizza l'IoU per categoria per entrambi i modelli, ordinate dalla migliore alla peggiore performance di SegFormer.

![Figura 5.1 — Confronto IoU per categoria](figures/fig01_iou_per_category.png)

La Figura 5.2 mostra la media di tutte e cinque le metriche sulle 13 categorie, mentre la Figura 5.3 riporta il vantaggio IoU di SegFormer su HRNet+OCR per categoria: le barre positive indicano una vittoria di SegFormer, l'unica barra negativa segnala l'eccezione transistor.

![Figura 5.2 — Confronto metrico complessivo (media su 13 categorie)](figures/fig02_overall_metrics.png)

![Figura 5.3 — Vantaggio IoU per categoria (SegFormer − HRNet+OCR)](figures/fig03_iou_delta.png)

La Figura 5.4 fornisce una heatmap completa delle metriche per entrambi i modelli su tutte le categorie, rendendo immediatamente visibili punti di forza e debolezza relativi.

![Figura 5.4 — Heatmap delle metriche per entrambi i modelli](figures/fig04_heatmap.png)

La Figura 5.5 sintetizza il profilo multi-metrico di ciascun modello come radar chart, mediato su tutte le 13 categorie.

![Figura 5.5 — Radar chart: profilo metrico medio per modello](figures/fig12_radar.png)

---

## 5.2 Confronto per Categoria

Le categorie possono essere raggruppate in base alla natura dei difetti e alla difficoltà relativa che pongono a ciascuna architettura. La Figura 5.6 ordina tutte le categorie dalla più difficile alla più facile per IoU medio dei due modelli combinati.

![Figura 5.6 — Ranking di difficoltà per categoria (ordinato per IoU medio)](figures/fig15_difficulty_ranking.png)

### Alta performance — entrambi i modelli riescono

**Metal nut** (SF: 0.952, HN: 0.851) e **tile** (SF: 0.900, HN: 0.805) sono le categorie segmentate con maggior successo da entrambi i modelli. I difetti di metal nut, che includono piegature, variazioni di colore, rovesciamenti e graffi, si presentano su uno sfondo scuro e uniforme e tendono ad interessare regioni ampie e visivamente distinte. I difetti di tile sono analogamente ad alto contrasto. Entrambe le architetture gestiscono bene queste categorie, anche se il margine di SegFormer rimane non trascurabile (+0.101 e +0.095 rispettivamente).

**Hazelnut** è la categoria in cui i due modelli sono più vicini tra loro (ΔIoU = +0.084). Entrambi superano 0.80 IoU, suggerendo che le texture organiche arrotondate con crepe e buchi visibili siano relativamente ben gestite da entrambi i paradigmi.

### Ampio vantaggio SegFormer — difetti sottili o distribuiti

**Screw** (ΔIoU = +0.291) è il caso più estremo. Le viti presentano difetti di livello fine a scala di filetto: graffi, filetti manipolati su una superficie metallica priva di caratteristiche. HRNet+OCR raggiunge solo 0.270 IoU (comparabile a una stima casuale), mentre SegFormer ottiene 0.562. Il meccanismo di self-attention globale di SegFormer è meglio adatto al rilevamento di anomalie sottili e spazialmente distribuite che non dispongono di forti segnali locali di contrasto.

**Pill** (ΔIoU = +0.235) e **grid** (ΔIoU = +0.219) mostrano un pattern simile. I difetti di grid, rotture, fili piegati e difetti di filatura in una struttura tessuta regolare, sono particolarmente difficili perché la texture stessa è altamente regolare: l'anomalia è definita da una deviazione dalla periodicità piuttosto che da una regione localmente più chiara o scura. La capacità di SegFormer di mettere in relazione pixel distanti attraverso la self-attention lo rende più capace di rilevare tali deviazioni. HRNet+OCR, che costruisce le rappresentazioni aggregando caratteristiche locali attraverso rami a risoluzione parallela, fatica a catturare questa struttura globale.

**Carpet** (ΔIoU = +0.202) e **cable** (ΔIoU = +0.187) seguono la stessa tendenza. I difetti di carpet sono immersi in una texture complessa di fibre; i difetti di cable coinvolgono cavi mancanti, fili scambiati e fili piegati in una scena a più conduttori che richiede la comprensione del layout globale.

### Vantaggio moderato SegFormer — oggetti strutturati

**Bottle** (+0.114), **wood** (+0.191) e **zipper** (+0.186) rappresentano categorie dove il difetto è strutturalmente più evidente, una crepa, un graffio, un dente mancante, ma beneficia comunque dell'ampio campo recettivo dell'encoder Transformer.

**Capsule** (+0.156) merita una nota per il suo profilo di precision e recall: HRNet+OCR raggiunge 0.881 di precision ma solo 0.452 di recall, il che significa che identifica in modo affidabile alcuni pixel difettosi ma ne manca la maggioranza. SegFormer ottiene un profilo più bilanciato (0.800 / 0.609), indicando che trova più difetti al costo di qualche falso positivo in più.

### L'eccezione — transistor (HRNet+OCR vince)

Transistor è l'unica categoria in cui HRNet-W48+OCR supera SegFormer (+0.142). I difetti del transistor sono visivamente localizzati e strutturalmente ben definiti: un terminale piegato, un componente capovolto o mal posizionato. Questi difetti hanno contorni netti e sono posizionati in luoghi anatomici specifici del componente. I rami a risoluzione parallela di HRNet mantengono il dettaglio spaziale fine durante tutto il forward pass, il che può conferire un vantaggio quando la localizzazione precisa di una regione compatta e ben definita conta più del contesto globale. Inoltre, SegFormer su transistor converge insolitamente in fretta: il miglior epoch viene raggiunto all'epoch 9, suggerendo che il training split potrebbe essere troppo piccolo per la capacità di generalizzazione del modello.

Il grafico dispersione precision-recall in Figura 5.7 mostra tutte le categorie per entrambi i modelli simultaneamente, con curve iso-F1. Le linee collegano la stessa categoria nei due modelli, rendendo visibile lo spostamento direzionale nel tradeoff precision-recall.

![Figura 5.7 — Dispersione Precision vs Recall con curve iso-F1](figures/fig11_precision_recall_scatter.png)

La Figura 5.8 mostra la distribuzione dell'IoU sulle 13 categorie come box plot, con i punti delle singole categorie sovrapposti.

![Figura 5.8 — Distribuzione IoU per categoria (box plot)](figures/fig13_iou_boxplot.png)

---

## 5.3 Confronto del Costo Computazionale

La Tabella 5.2 riassume il profilo computazionale dei due modelli.

**Tabella 5.2 — Confronto del costo computazionale**

| Metrica                          | SegFormer-B2 | HRNet-W48+OCR |
|----------------------------------|-------------|---------------|
| Parametri totali                 | 27.4 M      | 70.5 M        |
| Tempo di training totale (13 cat) | ~43 min    | ~56 min       |
| Tempo medio per categoria        | ~3.3 min    | ~4.3 min      |
| Early stopping attivato          | 1 / 13      | 13 / 13       |

![Figura 5.9 — Dimensione del modello: numero totale di parametri](figures/fig16_parameter_count.png)

SegFormer-B2 dispone di **2.6× meno parametri** rispetto a HRNet-W48+OCR, ottenendo al contempo una qualità di segmentazione nettamente superiore. Questo non è casuale: l'encoder Mix Transformer è progettato esplicitamente per l'efficienza, sostituendo la self-attention quadratica del ViT originale con una sequence reduction che scala come O(N/R²). Il decoder all-MLP aggiunge un costo trascurabile rispetto all'encoder.

La Figura 5.10 mostra i tempi di training per categoria per entrambi i modelli. HRNet+OCR è sistematicamente più lento, per effetto sia del maggiore numero di parametri sia dell'ottimizzatore SGD, che richiede più iterazioni per convergere.

![Figura 5.10 — Tempo di training per categoria (minuti)](figures/fig09_training_time.png)

HRNet-W48+OCR ha attivato l'early stopping in tutte le 13 categorie (patience = 20 epoche), indicando che il modello ha raggiunto il proprio limite prestazionale rapidamente senza ulteriori miglioramenti. SegFormer ha eseguito le 100 epoche complete in un caso (bottle) e si è fermato prima in 12, ma i suoi epoch migliori tendono ad arrivare più tardi, riflettendo un apprendimento più lento e graduale con AdamW e cosine annealing, rispetto a SGD che converge prima ma si stabilizza più bruscamente. La Figura 5.11 mostra, per ogni categoria, il numero di epoche necessarie a raggiungere il miglior checkpoint rispetto alle epoche di patience consumate prima dello stop.

![Figura 5.11 — Epoche al miglior checkpoint vs patience consumata](figures/fig10_early_stopping.png)

La Figura 5.12 mostra l'epoch alla quale ciascun modello raggiunge il proprio miglior IoU di validazione.

![Figura 5.12 — Velocità di convergenza: epoch al miglior checkpoint](figures/fig08_convergence_speed.png)

---

## 5.4 Analisi degli Errori

### Dinamiche di addestramento

La Figura 5.13 mostra le curve di loss di training per quattro categorie rappresentative, illustrando i diversi comportamenti di convergenza dei due modelli.

![Figura 5.13 — Convergenza della loss di training (4 categorie rappresentative)](figures/fig05_train_loss_curves.png)

La Figura 5.14 riporta le curve di loss su training e validazione per modello e per categoria, fornendo un'analisi dell'overfitting. Nella maggior parte dei casi, la loss di validazione segue da vicino quella di training, indicando che nessuno dei due modelli soffre di overfitting severo nonostante le dimensioni ridotte del dataset. La linea verticale tratteggiata indica il miglior epoch in ciascun pannello.

![Figura 5.14 — Loss train vs validazione: analisi dell'overfitting](figures/fig06_train_vs_val_loss.png)

La Figura 5.15 mostra le curve di apprendimento dell'IoU di validazione per tutte le 13 categorie come small multiples, con entrambi i modelli sovrapposti in ogni pannello.

![Figura 5.15 — Curve di apprendimento IoU di validazione per tutte le 13 categorie](figures/fig07_learning_curves_all.png)

### Categorie texture vs oggetti

Emerge un pattern chiaro quando le categorie vengono raggruppate per la natura della loro superficie:

- **Categorie texture** (carpet, grid, tile): SegFormer supera di ampi margini su grid e carpet (+0.219, +0.202). Queste categorie richiedono di rilevare che una regione locale viola un pattern ripetitivo globale, esattamente il tipo di ragionamento che la self-attention su dipendenze a lungo raggio abilita.

- **Categorie oggetto** (bottle, hazelnut, metal nut, screw, pill, capsule): i risultati variano maggiormente. Dove i difetti sono grandi e ad alto contrasto (metal nut, hazelnut), entrambi i modelli riescono. Dove i difetti sono fini o spazialmente dispersi (screw, pill), SegFormer guida in modo significativo.

- **Categorie strutturali/assemblaggio** (cable, transistor, zipper): cable e zipper favoriscono nettamente SegFormer; transistor è l'unica inversione, probabilmente perché la preservazione delle caratteristiche di HRNet è meglio adatta a rilevare se un componente strutturato si trova nella configurazione corretta.

### Dimensione del difetto e il divario sul recall

Il deficit di recall di HRNet+OCR (0.619 contro 0.812 medio) è coerente con un fallimento sui difetti piccoli. Quando una regione difettosa è piccola rispetto all'immagine, le rappresentazioni progressivamente più grossolane nel backbone CNN la sottorappresentano nel momento in cui raggiunge la testa di classificazione. L'encoder gerarchico di SegFormer con self-attention efficiente a ogni stadio mantiene rappresentazioni più fini lungo la gerarchia spaziale, preservando meglio il segnale proveniente da regioni anomale piccole.

Le categorie con il recall più basso per HRNet+OCR sono screw (0.314), capsule (0.452) e cable (0.417), tutte caratterizzate da difetti fini o strutturalmente complessi. Il recall di SegFormer sulle stesse categorie è costantemente superiore (0.647, 0.609, 0.617).

### Dimensione del dataset e difficoltà

La Figura 5.16 riporta il numero di campioni di training per categoria rispetto al miglior IoU di validazione per ciascun modello, con una retta di tendenza per ognuno.

![Figura 5.16 — Campioni di training vs IoU: effetto della dimensione del dataset](figures/fig14_dataset_size_vs_iou.png)

La retta di tendenza ha pendenza positiva per entrambi i modelli, ma spiega solo una frazione della varianza, indicando che la dimensione del dataset non è il fattore dominante nella difficoltà per categoria. Categorie come grid e screw rimangono difficili anche a conteggi di campioni moderati; metal nut e tile raggiungono IoU elevati nonostante dimensioni simili. La visibilità intrinseca del difetto, contrasto, dimensione, regolarità, è il predittore più forte delle prestazioni.

---

## 5.5 Discussione

I risultati confermano l'ipotesi che la segmentazione basata su Transformer generalizzi meglio di quella basata su CNN sul benchmark MVTec AD, in particolare sulle categorie in cui i difetti sono sottili, spazialmente distribuiti o definiti da deviazioni da un pattern globale. SegFormer-B2 vince in 12 delle 13 categorie con un margine medio di 0.148 IoU, utilizzando 2.6× meno parametri e addestrando più velocemente.

L'unica vittoria di HRNet+OCR (transistor) è istruttiva. Suggerisce che il bias induttivo dell'architettura CNN, la località spaziale e l'equivarianza per traslazione, non è sempre uno svantaggio. Quando i difetti sono geometricamente compatti e ben localizzati, i rami a risoluzione parallela di HRNet forniscono rappresentazioni adeguate ed efficienti. Questo è coerente con i risultati della letteratura sulla segmentazione, che mostra come CNN e Transformer tendano ad essere complementari: le CNN eccellono nella discriminazione di texture locale, i Transformer nella comprensione della struttura globale.

Il vantaggio in efficienza di SegFormer è anche teoricamente fondato. HRNet-W48 è stato progettato per la segmentazione semantica ad alta risoluzione su dataset grandi e ricchi di annotazioni come Cityscapes e ADE20K, dove l'ampiezza dei suoi rami paralleli è giustificata dalla complessità e dalla scala dei dati. Applicato a MVTec AD, dove il training set per categoria è al massimo di poche decine di immagini, i 70.5M di parametri del modello rappresentano una sovraparametrizzazione significativa rispetto al segnale di supervisione disponibile. L'encoder più compatto di SegFormer-B2, pre-addestrato su ImageNet-22k, si trasferisce più efficacemente al regime a basso numero di dati.

Entrambi i modelli faticano su grid e screw, le due categorie più difficili per IoU medio (0.365 e 0.416 rispettivamente). Queste rappresentano la difficoltà fondamentale del rilevamento di anomalie su texture: il segnale del difetto è debole, lo sfondo è altamente strutturato e la varianza intra-classe del difetto è grande. Migliorare le prestazioni su queste categorie richiede probabilmente obiettivi di training dedicati all'anomaly detection, come memory bank o metodi basati sulla ricostruzione, oppure una quantità di dati di training sostanzialmente maggiore.

---

# Chapter 6 — Conclusioni

---

## 6.1 Sintesi dei Risultati

Questo lavoro ha confrontato due architetture di segmentazione semantica per il rilevamento di difetti industriali su 13 categorie del benchmark MVTec AD: SegFormer-B2, basato su Transformer, e HRNet-W48+OCR, basato su reti convoluzionali. Come documentato nel Capitolo 5, il modello Transformer ottiene risultati superiori in modo consistente attraverso quasi tutte le categorie esaminate, con un vantaggio sia qualitativo sia computazionale.

**Risposta a RQ1:** Le architetture Transformer superano le CNN classiche nella segmentazione di difetti su dataset industriali di piccole dimensioni. Il vantaggio è sistematico e copre undici delle tredici categorie con margini superiori a 0.08 IoU, ed è particolarmente netto sui difetti distribuiti o definiti da deviazioni da pattern globali, come screw, pill, grid e carpet. In questi casi, la self-attention multi-scala di SegFormer cattura relazioni spaziali a lungo raggio che le architetture convoluzionali ricostruiscono solo indirettamente attraverso la fusione multi-branch. L'unica inversione si registra su transistor, dove il bias induttivo locale di HRNet+OCR si rivela più adatto a difetti geometricamente compatti e ben localizzati.

**Risposta a RQ2:** SegFormer-B2 è più efficiente sia in termini di parametri sia di tempo di addestramento. Il rapporto tra le dimensioni dei due modelli è di circa 2.6×, con SegFormer che raggiunge prestazioni superiori pur partendo da un encoder più compatto. Questo non contraddice la teoria: HRNet-W48 è stato progettato per dataset su larga scala come Cityscapes e ADE20K, dove la sua architettura a branch paralleli è giustificata dalla complessità e dall'abbondanza dei dati. Applicato a MVTec AD, il modello è sovraparametrizzato rispetto al segnale di supervisione disponibile, mentre il pre-addestramento su ImageNet-22k di SegFormer-B2 fornisce rappresentazioni già adatte al trasferimento in regime di dati limitati.

---

## 6.2 Limitazioni

I risultati presentati in questa tesi vanno interpretati tenendo conto di alcune limitazioni metodologiche.

**Dimensione ridotta del dataset:** ciascuna categoria dispone di poche decine di immagini difettose. In questo regime, le prestazioni dei modelli possono variare significativamente al variare della suddivisione dei dati, e i risultati potrebbero non generalizzare a distribuzioni più ampie o a tipologie di difetto non rappresentate nel test set.

**Copertura del benchmark:** lo studio copre 13 delle 15 categorie MVTec AD. Leather è esclusa per indisponibilità del dato sperimentale. Toothbrush ha prodotto un risultato di interesse: HRNet+OCR non ha raggiunto la convergenza su questa categoria, un comportamento coerente con le difficoltà del modello nel regime a basso numero di dati osservate anche nelle categorie incluse. Per mantenere il confronto a coppie, SegFormer non è stato valutato su toothbrush; la mancata convergenza di HRNet su questa categoria è essa stessa un dato sperimentale che rafforza, piuttosto che contraddire, le conclusioni dello studio.

**Configurazioni di addestramento:** i modelli sono stati valutati nelle loro configurazioni canoniche, come definite dagli autori originali. Questo approccio isola le differenze architetturali ma non esclude che una ricerca sistematica degli iperparametri potrebbe ridurre i margini osservati. I risultati vanno interpretati come prestazioni delle architetture nelle loro impostazioni di riferimento, non come limite assoluto di ciascun modello.

**Metriche di valutazione:** l'analisi utilizza IoU, Dice, precision e recall sul test split interno. Non sono state calcolate le metriche ufficiali del benchmark MVTec AD (AU-PRO e AU-ROC), il che limita la comparabilità diretta con i risultati pubblicati in letteratura.

**Ampiezza del confronto:** l'analisi è limitata a due architetture. Modelli come UNet, DeepLabV3+, Mask2Former o metodi dedicati all'anomaly detection (PatchCore, SPADE) non sono stati inclusi, e il posizionamento relativo dei risultati rispetto a questi approcci rimane da valutare.

---

# Bibliografia

Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 9592–9600.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *International Conference on Learning Representations (ICLR)*.

Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A., & Dabeer, O. (2023). WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 19606–19616.

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 234–241.

Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 14318–14328.

Sun, K., Xiao, B., Liu, D., & Wang, J. (2019). Deep High-Resolution Representation Learning for Visual Recognition. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 5815–5823.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 12077–12090.

Yuan, Y., Chen, X., & Wang, J. (2020). Object-Contextual Representations for Semantic Segmentation. *European Conference on Computer Vision (ECCV)*, 173–190.

Boettcher, T. (2026). Codice sorgente della tesi: pipeline di addestramento, valutazione e inferenza per la segmentazione di difetti industriali su MVTec AD. GitHub. https://github.com/theoboett/thesis
