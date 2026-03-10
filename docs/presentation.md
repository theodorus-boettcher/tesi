# Pipeline di Segmentazione dei Difetti: CNN vs Transformer
## Presentazione dell'avanzamento — Febbraio 2026

---

## Di cosa si tratta

La tesi è composta da due parti:

1. **Ricerca** — confronto tra un'architettura CNN (HRNet+OCR) e un'architettura Transformer (SegFormer) per la segmentazione di difetti industriali sul benchmark MVTec AD
2. **Sistema** — costruzione di una pipeline di ispezione completa e deployabile attorno al modello migliore

Il dataset utilizzato è **MVTec AD** — 15 categorie di prodotti (bottiglia, cavo, capsula, ..., cerniera), ognuna con immagini normali e difettose e annotazioni a livello di pixel. È il benchmark standard nel campo dell'anomaly detection industriale.

---

## Parte I — Lavoro Svolto: Ricerca

### Motivazione della scelta dei modelli

L'obiettivo della parte sperimentale è rispondere a una domanda concreta: *le architetture Transformer riescono a superare le CNN classiche nella segmentazione di difetti visivi, e a quale costo computazionale?*

HRNet+OCR rappresenta lo stato dell'arte CNN per la segmentazione semantica ad alta risoluzione. SegFormer è uno dei modelli Transformer più efficienti per lo stesso task. Il confronto è quindi significativo sia da un punto di vista accademico che applicativo.

### Modelli Implementati

**HRNet-W48 + OCR** (basato su CNN)
- Mantiene mappe di features ad alta risoluzione per tutto il forward pass tramite branch paralleli a più scale — questo è il vantaggio chiave rispetto a reti come ResNet che degradano progressivamente la risoluzione
- La testa OCR (Object-Contextual Representations) descrive ogni pixel in relazione alle regioni oggetto: migliora la coerenza semantica della segmentazione
- Implementato da zero in PyTorch (`models/hrnet_ocr/`)

**SegFormer-B2** (basato su Transformer)
- Encoder Mix Transformer: stadi gerarchici con self-attention efficiente che riduce la complessità da O(N²) a O(N/R²) — fondamentale per lavorare su immagini ad alta risoluzione
- Decoder all-MLP leggero — assenza di positional encoding fissi, il che migliora la generalizzazione a immagini di dimensioni diverse
- Costruito su Hugging Face `transformers` (`models/segformer/`)

Entrambi i modelli condividono un'interfaccia comune `BaseSegmentationModel`, così il codice di training e valutazione è identico per i due — nessuna duplicazione.

### Pipeline dei Dati

**Il punto di partenza: la struttura di MVTec AD**

MVTec AD ha una struttura particolare che richiede un po' di attenzione. La cartella `train/` di ogni categoria contiene solo immagini normali (senza difetti). Le immagini difettose con le relative annotazioni si trovano invece in `test/`. Per fare training supervisionato — cioè mostrare al modello esempi di difetti — bisogna quindi usare le immagini di `test/` come dataset principale.

**`prepare_splits.py` — Come si preparano i dati**

Questo script risolve esattamente quel problema. Funziona così:

1. Scansiona le cartelle di ogni categoria e raccoglie tutte le immagini difettose (es. `broken_large`, `contamination`, ecc.)
2. Per ogni immagine difettosa, trova automaticamente la maschera corrispondente nella cartella `ground_truth/` — la maschera è un'immagine in bianco e nero dove il bianco indica i pixel difettosi
3. Aggiunge anche una quota di immagini normali al dataset (circa il 20% rispetto alle difettose): il modello deve imparare anche come appare un prodotto privo di difetti. Per queste immagini, la "maschera" è tutta nera — nessun pixel difettoso
4. Divide tutto in tre insiemi: **training** (60%), **validazione** (20%), **test** (20%), in modo stratificato: ogni tipo di difetto è presente con la stessa proporzione in tutti e tre gli insiemi
5. Salva il risultato in tre file JSON — uno per split — dove ogni voce è un record con il percorso dell'immagine, il percorso della maschera, la categoria e il tipo di difetto

Il risultato è un indice leggero che la classe Dataset userà per caricare le immagini al momento del training.

**`MVTecADDataset` — Come vengono caricate le immagini**

La classe Dataset è il componente che il Trainer interroga durante il training. Per ogni immagine richiesta:

1. Legge il percorso dal file JSON e carica foto e maschera da disco
2. Applica le augmentazioni (solo durante il training) — operazioni casuali che rendono ogni immagine leggermente diversa ogni volta che viene vista
3. Ridimensiona tutto a 512×512 pixel
4. Normalizza i valori dei pixel usando le statistiche di ImageNet (media e deviazione standard): questo è necessario perché i backbone di entrambi i modelli sono stati pre-addestrati su ImageNet con quella normalizzazione
5. Restituisce un dizionario con `pixel_values` (l'immagine come tensore numerico) e `labels` (la maschera binaria: 0 per sfondo, 1 per difetto)

**Augmentazioni — Perché servono**

Il dataset MVTec è relativamente piccolo (poche centinaia di immagini per categoria). Le augmentazioni sono trasformazioni casuali applicate a ogni immagine durante il training per fare sembrare il dataset artificialmente più grande e vario, e soprattutto per evitare che il modello memorizzi le immagini invece di imparare a generalizzare.

Le trasformazioni applicate in training sono: flip orizzontale e verticale (50% di probabilità ciascuna), rotazione casuale di 90°, shift e rotazione fina a 45°, variazioni di luminosità/contrasto/saturazione, e aggiunta di rumore casuale. In validazione e test non si applica nessuna augmentazione: solo resize e normalizzazione.

**Sistema di configurazione YAML**

Tutti i parametri di ogni esperimento — batch size, learning rate, numero di epoche, dimensione delle immagini, percorsi dei dati — sono definiti in un file YAML per ogni combinazione modello/categoria. Questo significa che non c'è nulla di hardcodato nel codice: per cambiare un parametro basta modificare il file di config, senza toccare il codice. Ogni config eredita da una config base condivisa e sovrascrive solo quello che cambia.

---

### Infrastruttura di Training

**Come funziona il ciclo di training — in modo semplice**

Il training procede per epoche: un'epoca significa che il modello ha visto tutte le immagini del training set una volta. Le immagini vengono passate in gruppi (batch di 8 per SegFormer) per efficienza.

Per ogni batch, il ciclo è sempre lo stesso:
1. Le immagini passano attraverso il modello → il modello produce una mappa di probabilità per ogni pixel (quanto è probabile che quel pixel sia un difetto)
2. Si confronta questa mappa con la maschera reale → si calcola la loss, cioè una misura dell'errore
3. Si calcolano i gradienti (in quale direzione modificare ogni peso per ridurre l'errore) e si aggiornano i pesi del modello

**Perché la loss è combinata (BCE + Dice)**

I difetti occupano tipicamente una piccola frazione di ogni immagine — magari il 2-3% dei pixel. Con una loss semplice, il modello potrebbe imparare a predire "tutto sfondo" e avere comunque un errore basso, perché in effetti il 97% dei pixel è sfondo.

La **Binary Cross-Entropy (BCE)** penalizza ogni pixel classificato in modo errato. La **Dice Loss** misura la sovrapposizione tra la maschera predetta e quella reale: se il modello predice tutto sfondo, la sovrapposizione con la maschera del difetto è zero, e la Dice Loss è massima. Usandole insieme si obbliga il modello a trovare i difetti anche quando occupano pochi pixel.

Nel caso di HRNet+OCR, il Trainer gestisce anche una loss ausiliaria: la rete ha un output secondario (non solo quello finale) che viene supervisionato con peso 0.4 — una tecnica comune nelle reti profonde per favorire l'addestramento degli strati intermedi.

**Learning rate con schedule coseno**

Il learning rate (la velocità con cui il modello aggiorna i suoi pesi) non è costante. Parte da un valore iniziale (6e-5 per SegFormer) e decresce gradualmente seguendo una curva coseno fino quasi a zero. L'intuizione è: all'inizio il modello è molto lontano dalla soluzione e può fare passi grandi; verso la fine si trova vicino a una buona soluzione e conviene fare aggiustamenti piccoli e precisi.

**Early stopping — Quando fermarsi**

Dopo ogni epoca il modello viene valutato sul set di validazione (immagini che non ha mai usato per aggiornarsi) e si calcola l'IoU. Se l'IoU migliora rispetto al massimo visto finora, si salva il checkpoint come "miglior modello". Se invece non migliora per 20 epoche consecutive, il training si ferma automaticamente: continuare sarebbe inutile, il modello starebbe solo iniziando a overfittare (memorizzare i dati di training invece di generalizzare). Al momento dell'uso, si carica il checkpoint migliore, non quello dell'ultima epoca.

**Mixed precision — Velocità senza perdere qualità**

Normalmente i calcoli si fanno in float32 (numeri a 32 bit). Con la mixed precision, dove il risultato non dipende dalla precisione, si usano float16 (16 bit): occupa metà memoria sulla GPU e i calcoli sono più veloci sulle GPU moderne. Questo non impatta la qualità del modello finale.

**Gradient accumulation — Batch virtuali più grandi**

Google Colab offre GPU con poca memoria (tipicamente 15 GB). Con batch di 8 immagini a 512×512 si arriva già vicino al limite. La gradient accumulation permette di accumulare i gradienti di più batch prima di aggiornare i pesi, simulando un batch più grande senza aumentare la memoria usata — utile su hardware limitato.

**Checkpointing e ripresa del training**

Il Trainer salva automaticamente: il miglior modello (`best_model.pth`), checkpoint periodici ogni 10 epoche, e un checkpoint finale. Ogni checkpoint include non solo i pesi del modello, ma anche lo stato dell'ottimizzatore e dello scheduler — questo permette di riprendere il training esattamente da dove si era interrotto, utile su Colab dove le sessioni hanno un limite di tempo.

**Notebook Google Colab** (`notebooks/train_colab.ipynb`) — Wrapper completo che configura l'ambiente, monta Google Drive per salvare i checkpoint, e lancia il training con un solo click. I risultati sopravvivono alla chiusura della sessione Colab perché vengono scritti su Drive.

### Valutazione — Due Tracce

**Metriche di segmentazione custom** (a soglia fissa):
- IoU (Intersection over Union)
- Dice coefficient
- F1, Precision, Recall

**Valutazione ufficiale MVTec** (indipendente dalla soglia, standard accademico):
- **AU-ROC** — performance di rilevamento anomalie a livello di immagine
- **AU-PRO** — qualità della localizzazione a livello di pixel (area sotto la curva Per-Region Overlap); è la metrica principale usata nei paper sul benchmark MVTec
- Uno script adattatore (`scripts/evaluate_mvtec.py`) salva le mappe di probabilità softmax come file `.tiff` nel formato esatto richiesto dal toolkit ufficiale MVTec, e poi lo invoca direttamente

### Benchmarking Computazionale

Script (`scripts/benchmark.py`) che profila entrambi i modelli sullo stesso hardware e riporta:
- Latenza di inferenza (ms/immagine), con warmup
- Throughput (immagini/secondo)
- FLOPs per forward pass
- Numero totale di parametri e parametri trainabili
- Picco di memoria GPU durante l'inferenza
- Dimensione del checkpoint su disco

Questo è necessario perché per un'applicazione industriale le prestazioni in termini di velocità e memoria sono importanti quanto l'accuratezza.

---

## Parte II — Lavoro Svolto: Sistema

### Motivazione del Sistema

L'obiettivo della seconda parte è dimostrare che il lavoro di ricerca può tradursi in un sistema reale, deployabile in produzione. Il sistema gestisce immagini in input senza sapere a priori quale categoria di prodotto rappresentano.

### Router di Categoria

Un classificatore **MobileNetV3-Small** addestrato sulle immagini `train/good/` di tutte e 15 le categorie MVTec.
- 15 classi in output — predice a quale categoria appartiene l'immagine
- Soglia di confidenza (default: 0.8) — gli input sotto soglia vengono rifiutati come "sconosciuti" invece di generare una predizione inaffidabile
- Checkpoint: `experiments/router/checkpoints/router_best.pth`
- MobileNetV3-Small è stato scelto per la sua efficienza: è molto leggero e aggiunge latenza minima alla pipeline

### Pipeline di Inferenza

Due componenti sotto `pipeline/`:

**`ModelManager`**
- Scopre le configurazioni dei modelli disponibili all'avvio
- Carica i checkpoint di segmentazione **in modo lazy** (solo alla prima richiesta per quella categoria)
- **Cache LRU** (massimo 3 modelli in memoria GPU) — non è possibile mantenere tutti i 30 checkpoint caricati contemporaneamente
- Solleva eccezioni custom (`ModelNotFoundError`) se un checkpoint non è disponibile

**`Inspector`**
- Orchestrare il flusso completo: immagine → Router → ModelManager → segmentazione → risultato
- Restituisce: categoria predetta, score di confidenza, maschera binaria del difetto, percentuale di area difettosa
- Gestisce i casi limite: categoria sconosciuta, bassa confidenza, checkpoint mancante

### REST API (FastAPI)

| Endpoint | Descrizione |
|---|---|
| `POST /inspect` | Carica immagine → restituisce categoria + maschera difetti in base64 + % area difettosa |
| `POST /inspect?category=bottle` | Salta il router, specifica la categoria manualmente |
| `GET /health` | Health check |
| `GET /models` | Lista tutti i modelli disponibili e il loro stato (caricato/non caricato) |

La risposta JSON include la maschera di segmentazione codificata in base64, così può essere integrata facilmente in qualsiasi frontend o sistema di visione.

### Deployment Docker

- `Dockerfile` basato su `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`
- `docker-compose.yml` con passthrough GPU NVIDIA
- I checkpoint dei modelli sono **montati come volumi** — non inclusi nell'immagine, così l'immagine rimane leggera e i checkpoint possono essere sostituiti senza ricostruire l'immagine
- Configurabile tramite variabili d'ambiente: `PIPELINE_CONFIG`, `PORT`, `LOG_LEVEL`

---

## Riepilogo: Cosa è Completo

| Componente | Stato |
|---|---|
| Implementazione SegFormer-B2 | Fatto |
| Implementazione HRNet-W48+OCR | Fatto |
| Pipeline di training unificata | Fatto |
| Sistema di configurazione YAML | Fatto |
| Metriche di valutazione custom | Fatto |
| Adattatore valutazione ufficiale MVTec (AU-PRO, AU-ROC) | Fatto |
| Script di benchmarking computazionale | Fatto |
| Router di categoria (MobileNetV3-Small) | Fatto |
| Pipeline di inferenza (Inspector + ModelManager) | Fatto |
| Servizio REST FastAPI | Fatto |
| Containerizzazione Docker | Fatto |
| Notebook di training Colab | Fatto |

---

## Cosa Resta da Fare

### 1. Eseguire il Training su Tutte e 15 le Categorie (GPU necessaria — Colab)

L'architettura è validata e tutto il codice è pronto. Il training completo su tutte le 15 categorie × 2 modelli non è ancora stato eseguito a causa di vincoli di compute. Questo è il singolo task più grande rimasto. Il piano è usare Google Colab con GPU per eseguire il training in sessioni sequenziali.

### 2. Raccogliere e Analizzare i Risultati

Una volta completato il training:
- Eseguire `scripts/evaluate.py` e `scripts/evaluate_mvtec.py` su tutti i checkpoint
- Eseguire `scripts/benchmark.py` su tutti i modelli
- Produrre tabelle di confronto per categoria e visualizzazioni
- Eseguire `scripts/compare_models.py` per un confronto statistico

L'analisi coprirà: qualità della segmentazione, metriche ufficiali MVTec, costo computazionale, analisi degli errori (quali tipi di difetti ogni modello gestisce meglio o peggio).

### 3. Scrivere la Tesi

La struttura è già definita (`docs/thesis_outline.md`):

**Parte I — Ricerca:**
1. Introduzione
2. Background (CNN, Transformer, anomaly detection nel manifatturiero)
3. I Due Modelli (HRNet+OCR, SegFormer — analisi approfondita dell'architettura)
4. Dataset e Metodologia
5. Risultati e Analisi (qualità di segmentazione, metriche ufficiali MVTec, costo computazionale, analisi degli errori)

**Parte II — Sistema:**

6. Pipeline di Inferenza (router, model manager, inspector)
7. API e Deployment (FastAPI, Docker)
8. Conclusione

---

## Stack Tecnologico

| Componente | Tecnologia |
|---|---|
| Deep learning | PyTorch ≥ 2.0 |
| Backbone SegFormer | Hugging Face Transformers |
| Augmentazioni | Albumentations |
| API | FastAPI + Uvicorn |
| Container | Docker + NVIDIA Container Toolkit |
| Benchmarking | thop (FLOPs), profiling custom |
| Valutazione ufficiale | MVTec AD evaluation toolkit |
| Ambiente di training | Google Colab (GPU) |
