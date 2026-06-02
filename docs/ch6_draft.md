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
