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
