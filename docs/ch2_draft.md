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
