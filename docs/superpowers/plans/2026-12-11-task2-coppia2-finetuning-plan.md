# Piano di Implementazione Task 2 Parte 2 - Fine-tuning HaMeR su DexYCB (Coppia 2)

> **Per agenti:** SUB-SKILL RICHIESTA: superpowers:subagent-driven-development (consigliato) o superpowers:executing-plans per implementare questo piano task-by-task. Gli step usano la sintassi checkbox (`- [ ]`) per il tracciamento.

**Obiettivo:** Completare la seconda riga della Tabella 1 del progetto (HaMeR fine-tuned su DexYCB) implementando la loss function, il training loop completo e la valutazione finale sul test set, usando il modello HaMeR e le metriche già sviluppati dalla Coppia 1.

**Architettura:** Il fine-tuning parte dai pesi pre-addestrati ufficiali di HaMeR (ViT-H backbone + MANO Transformer head) e addestra l'intero modello (o con backbone parzialmente congelato) sul subset DexYCB 10% (subject-01) con split 80/10/10 per sequenza. La loss combina termini per giunti 3D (assoluti e root-relative), proiezione 2D normalizzata, parametri MANO (rotazioni come matrici 3x3 + betas), con maschera `hand_visible` per escludere frame senza mano visibile.

**Tech Stack:** PyTorch, timm (ViT backbone), OmegaConf (config), Weights & Biases (logging), pytest (test), Colab T4 GPU con mixed precision e gradient accumulation.

**Spec:** 
- Traccia progetto: `resource/project_1_HOI_AML2026.md` (sezione "Second Mandatory Part: Run HaMeR in DexYCB dataset", Tabella 1)
- Contratto interfaccia: `docs/LAVORO_SVOLTO.md` (blocchi 7-9, contratti 1-3)
- Codice base: branch `main` aggiornato con commit 89911d2 (Coppia 1)

## Vincoli Globali

- **Split dati:** Deterministico per sequenza (seed 42), 80% train / 10% val / 10% test. La seconda riga della Tabella 1 DEVE essere calcolata sullo STESSO test set della prima riga, con lo STESSO filtro `hand_visible`.
- **Formato MANO GT:** Il batch fornisce `mano_rotmat` (B, 16, 3, 3) già nel formato di HaMeR (indice 0 = global_orient, 1-15 = hand_pose), con posa media inclusa. Il confronto nella loss è diretto.
- **Mani sinistre:** HaMeR ricostruisce solo mani destre. Il Dataset NON specchia le immagini sinistre; il modello (Coppia 1) lo fa internamente. La loss lavora su output già corretti.
- **Sistema di riferimento:** Tutte le coordinate 3D in mm nel sistema camera DexYCB. La conversione da crop camera (focale fissa 5000 px) a camera reale è dentro `PretrainedHaMeR` / `HaMeR` (Coppia 1).
- **GPU T4:** Memoria limitata → mixed precision obbligatoria, batch size 32 (config), gradient accumulation (config: 1 per HaMeR), eventuale congelamento parziale backbone.
- **Checkpoint:** Ogni modello salva in `${checkpoint_dir}/<checkpoint_subdir>` separato (`hamer_finetuned` per HaMeR). Il resume è automatico per modello.
- **Metriche:** 8 colonne Tabella 1 (MPVPE, RRV, PAV, AUCV, MPJPE, RRJ, PAJ, AUCJ) calcolate SOLO su frame con `hand_visible=True` tramite `evaluate_hand_metrics` (Coppia 1). Le AUC sono su errori assoluti (non allineati), come la Baseline della traccia.

## Focus della Revisione

1. **Frame senza mano / mano non visibile:** Il 5% dei frame non ha mano annotata (`hand_valid=False`), un altro ~5% ha mano annotata ma fuori inquadratura (`hand_visible=False`). La loss e le metriche devono ignorarli completamente (maschera booleana).
2. **Conversione posa MANO GT:** Il Dataset converte i 48 parametri DexYCB (3 axis-angle + 45 PCA) in 16 matrici di rotazione 3x3 via `dexycb_pose_to_rotmat`. Verificare che l'ordine degli indici (0=global_orient, 1-15=hand_pose) corrisponda esattamente all'output di HaMeR.
3. **Normalizzazione loss 2D:** L'errore 2D (`joints_2d` predetti vs GT) va normalizzato con il lato del crop (`crop_box[2]`) per renderlo invariante alla scala della mano nell'immagine.
4. **Regolarizzazione betas MANO:** Le betas (forma mano) vanno regolarizzate con L2 per evitare derive dalla posa media; il peso è in `config.train.hamer.loss_weights` (da definire).
5. **Resume checkpoint corretto:** Il Trainer deve riprendere SOLO dai checkpoint di HaMeR (`hamer_finetuned`), non da quelli HOI o pretrained. Verificare che `resume_from_checkpoint` punti alla cartella giusta.

---

## Sezione 1: Inquadramento del Lavoro Coppia 2 su Task 2 Parte 2

Il Task 2 del progetto richiede due esperimenti da riportare nella Tabella 1: la prima riga (HaMeR-pretrained) è già stata completata dalla Coppia 1, che ha integrato il modello ufficiale pre-addestrato, ha definito le metriche di valutazione (8 colonne) e ha prodotto i risultati sul test set (MPVPE 38.39, RRV 5.48, PAV 3.48, AUCV 0.373, MPJPE 38.49, RRJ 5.65, PAJ 3.53, AUCJ 0.372 su 5.301 frame valutati).

La nostra responsabilità come Coppia 2 è la **seconda riga**: addestrare (fine-tunare) l'architettura HaMeR sul dataset DexYCB (split train) e valutarla sullo stesso test set per ottenere i valori mancanti della Tabella 1. Questo implica tre macro-attività strettamente connesse:

1. **Implementare la loss function completa per HaMeR** (`src/models/losses.py`): una loss multi-task che supervisiona giunti 3D (posizione assoluta e root-relative), proiezione 2D normalizzata, parametri MANO (rotazioni come matrici 3x3 confrontabili direttamente con `batch["mano_rotmat"]` e betas con regolarizzazione L2). Ogni termine si applica solo sui campioni con `hand_visible=True`.

2. **Completare il training loop generico** (`src/training/trainer.py`): implementare `train_epoch`, `validate` e `fit` con supporto per mixed precision (AMP), gradient accumulation, salvataggio checkpoint periodico e resume automatico, logging su Weights & Biases, learning rate scheduling (cosine con warmup), gradient clipping. La validazione deve usare `hand_errors` + `summarize` (metriche per-sample aggregate) per monitorare le 8 colonne Tabella 1 durante l'addestramento.

3. **Eseguire il fine-tuning e produrre la seconda riga della Tabella 1**: configurare modello, optimizer, dataloader (celle 4.1-4.2 del notebook), lanciare l'addestramento sul train set con validazione sul val set, selezionare il best checkpoint (in base a MPJPE o loss complessiva), valutarlo sul test set con `evaluate_hand_metrics` e salvare i risultati per il report.

Tutto il codice deve rispettare i contratti d'interfaccia definiti dalla Coppia 1: il batch del Dataset (Contratto 1), l'output del modello HaMeR (Contratto 2), le funzioni metriche (Contratto 3). Il modello HaMeR addestrabile è in `src/models/hamer/model.py` (classe `HaMeR`), che espone lo stesso forward del `PretrainedHaMeR` ma con pesi addestrabili e backbone inizializzato da timm (non dai pesi ufficiali — quelli vanno caricati come starting point nel fine-tuning).

---

## Sezione 2: Mini-Obiettivi / Task Dettagliati

### Task A: Loss Function HaMeR (`src/models/losses.py`)

**Perché:** La traccia richiede esplicitamente di "training HaMeR architecture using DexYCB dataset" e la Tabella 1 riporta 8 metriche che coprono posizione 3D (assoluta, root-relative, Procrustes), forma (vertici), e accuratezza complessiva (AUC). La loss deve guidare l'ottimizzazione verso questi stessi obiettivi. Il contratto (sezione 6 del documento di interfaccia) indica i termini necessari: L3D giunti (assoluto e root-relative), L2D normalizzata, LMANO (rotazioni + betas + regolarizzazione).

**Come:** Implementare una classe `HaMeRLoss(nn.Module)` in `src/models/losses.py` (accanto a `HOILoss` già presente). La loss riceve `pred` (output del modello: `joints_3d`, `vertices`, `joints_2d`, `global_orient`, `hand_pose`, `betas`, `cam_t`) e `batch` (ground truth: `joints_3d`, `verts_3d`, `joints_2d`, `mano_rotmat`, `mano_betas`, `hand_visible`, `crop_box`, `camera_intrinsics`). 

- **Termine L3D assoluto:** MSE tra `pred["joints_3d"]` e `batch["joints_3d"]` (mm), maschera `hand_visible`.
- **Termine L3D root-relative:** Stesso MSE ma dopo aver sottratto il polso (giunto 0) sia a predizione che a GT; questo rende la loss invariante alla traslazione globale e stabilizza l'addestramento.
- **Termine L2D:** MSE tra `pred["joints_2d"]` e `batch["joints_2d"]` (pixel), normalizzato dividendo per `batch["crop_box"][:, 2]` (lato del crop in pixel) per rendere l'errore adimensionale e confrontabile across scale diverse.
- **Termine LMANO rotazioni:** MSE elemento-per-elemento tra le matrici di rotazione predette (`global_orient` + `hand_pose` concatenati in (B, 16, 3, 3)) e `batch["mano_rotmat"]`. Essendo matrici di rotazione, si potrebbe usare anche una loss geodetica, ma MSE su elementi è standard e compatibile con `strict=True` nel caricamento pesi.
- **Termine LMANO betas:** MSE tra `pred["betas"]` e `batch["mano_betas"]` più regolarizzazione L2 sulle betas (peso configurabile) per mantenerle vicine alla media del dataset.
- **Pesi:** Tutti i pesi dei termini vengono da `config.train.hamer.loss_weights` (da estendere nel config se necessario).

**Alternative considerate:**
- Usare loss geodetica per rotazioni (angolo tra matrici) invece di MSE elemento-per-elemento: più corretta geometricamente ma più costosa e meno stabile all'inizio dell'addestramento. MSE è sufficiente dato che le matrici sono vicine all'identità (posa media inclusa).
- Aggiungere termine sui vertici (`vertices` vs `verts_3d`): ridondante con L3D sui giunti dato che i vertici sono funzione deterministica dei parametri MANO; i giunti sono supervisione più diretta.
- Non normalizzare L2D: l'errore in pixel dipende dalla distanza della mano dalla camera; la normalizzazione col lato del crop rende la loss scale-invariante.

**Output atteso:** Dizionario con `loss` (totale pesato) e componenti individuali per logging (`l3d_abs`, `l3d_rel`, `l2d`, `lmano_rot`, `lmano_betas`, `lmano_betas_reg`).

---

### Task B: Training Loop Completo (`src/training/trainer.py`)

**Perché:** Il notebook (celle 4.1-4.2) istanzia un `Trainer` generico che deve gestire l'intero ciclo di addestramento: epoch di training, validazione periodica, checkpointing, resume, logging W&B, scheduling LR. Attualmente `train_epoch`, `validate`, `fit` sollevano `NotImplementedError`.

**Come:** Implementare i tre metodi della classe `Trainer` rispettando la configurazione in `config.train.hamer`:

- **`train_epoch(epoch)`**: 
  - Imposta modello in `train()`.
  - Loop sui batch del `train_loader`: sposta tensori su device, forward con `autocast` (mixed precision), calcolo loss via `loss_fn`, backward con `scaler.scale(loss).backward()`, gradient accumulation ogni `grad_accum_steps` step (`scaler.step(optimizer)`, `scaler.update()`, `optimizer.zero_grad()`), gradient clipping (`clip_grad_norm`), logging step metrics su W&B (loss totale + componenti + LR corrente).
  - Restituisce dizionario metriche medie dell'epoch (loss media, componenti loss medie).

- **`validate(epoch)`**:
  - Imposta modello in `eval()`, `torch.no_grad()`.
  - Loop sui batch del `val_loader`: forward, accumula errori per-sample via `hand_errors(pred, batch)` (da `src.utils.metrics`), che restituisce MPJPE, RRJ, PAJ, MPVPE, RRV, PAV per campione + distanze per joint/vertice per AUC.
  - A fine loop, chiama `summarize(all_errors)` per ottenere le 8 metriche Tabella 1 + AUC paper-style.
  - Logga su W&B tutte le metriche di validazione con prefisso `val/`.
  - Restituisce dizionario metriche validation.

- **`fit(epochs, run_name)`**:
  - Inizializza W&B run se `run_name` fornito (usa `config.wandb`).
  - Loop epoch da `start_epoch` (da resume) a `epochs`:
    - Chiama `train_epoch`, logga metriche train.
    - Se `epoch % save_every == 0` o epoch finale: salva checkpoint in `checkpoint_dir` con `epoch`, `model_state_dict`, `optimizer_state_dict`, `scaler_state_dict`, `best_metric` (es. MPJPE validation).
    - Chiama `validate`, logga metriche val.
    - Step dello scheduler LR (cosine con warmup: implementare o usare `torch.optim.lr_scheduler.LambdaLR` / `CosineAnnealingLR` con warmup manuale).
    - Traccia `best_metric` per salvare `best.pth` separato.
  - A fine training, chiude W&B run.

**Dettagli implementativi:**
- **Mixed precision:** `self.scaler = torch.cuda.amp.GradScaler(enabled=self.train_cfg.get("mixed_precision", True))` già nel `__init__`.
- **Gradient accumulation:** `self.grad_accum_steps` già nel `__init__`; il backward accumula, lo step optimizer avviene solo ogni N step.
- **Scheduler:** `cosine` con `warmup_epochs` dal config. Implementare una lambda che fa linear warmup per `warmup_epochs` poi cosine decay fino a `epochs`.
- **Checkpoint naming:** `epoch_{epoch:03d}.pth` per checkpoint periodici, `best.pth` per il migliore (in base a `val_MPJPE` o `val_loss`).
- **Resume:** `resume_from_checkpoint` (già chiamato in `__init__`) cerca `best.pth` o l'ultimo `epoch_*.pth` in `checkpoint_dir` e ripristina modello, optimizer, scaler, epoch.

**Alternative considerate:**
- Validazione ogni N step invece che ogni epoch: più granularità ma rallenta il training; ogni epoch è standard e sufficiente.
- Early stopping: non richiesto dalla traccia, ma si può aggiungere come estensione nel config (`patience`); per ora si fa training fisso a `epochs`.

**Output atteso:** Trainer completamente funzionale che può essere istanziato nella cella 4.1 e addestrare HaMeR per 50 epoch (config) producendo checkpoint in `checkpoint_dir/hamer_finetuned/` e curve su W&B.

---

### Task C: Caricamento Pesi Pre-addestrati nel Modello Addestrabile

**Perché:** Il fine-tuning deve partire dai pesi ufficiali di HaMeR (ViT-H backbone + MANO head), non da inizializzazione random. La classe `HaMeR` in `src/models/hamer/model.py` ha un metodo `load_from_checkpoint` che carica con `strict=False`, ma per il fine-tuning serve un caricamento mirato: i pesi del backbone e delle head ufficiali vanno mappati sull'architettura `HaMeR` (che usa lo stesso backbone timm e head MLP equivalenti).

**Come:** 
- In `src/models/hamer/model.py`, estendere `load_from_checkpoint` o creare un metodo `load_pretrained_weights(ckpt_path)` che:
  1. Carica il checkpoint ufficiale (`hamer.ckpt` scaricato da `scripts/setup_hamer.py`).
  2. Estrae lo state_dict del modello ufficiale (chiavi tipo `hamer.backbone...`, `hamer.mano_head...`, ecc.).
  3. Mappa i nomi dei parametri allo state_dict della classe `HaMeR` (backbone: `backbone.vit...`, mani_head: `mano_head.mlp...`, joints_head: `joints_head.mlp...`, trans_head: `trans_head.mlp...`).
  4. Carica con `strict=True` per verificare corrispondenza esatta (zero approssimazioni).
- In alternativa, se la mappatura nomi è complessa, usare `strict=False` ma loggare chiavi mancanti/inesatte per verifica manuale.
- Il notebook cella 4.1 chiamerà questo metodo dopo aver istanziato `HaMeR(config)` e prima di creare l'optimizer.

**Alternative considerate:**
- Congelare il backbone e addestrare solo le head: più veloce e meno memoria, ma la traccia parla di "training HaMeR architecture" (full-trained version). Si può decidere in base a VRAM T4: se OOM, congelare primi layer ViT (es. primi 6 blocchi su 12) via `config.hamer.freeze_backbone_layers` (da aggiungere).
- Usare direttamente `PretrainedHaMeR` per il fine-tuning: non possibile perché `PretrainedHaMeR` wrappa il modello ufficiale che ha dipendenze esterne e non espone i parametri in modo pulito per optimizer PyTorch standard.

**Output atteso:** Metodo funzionante che carica i pesi ufficiali nel modello `HaMeR` addestrabile, verificabile stampando chiavi caricate/mancanti.

---

### Task D: Esecuzione Fine-tuning e Valutazione Finale (Notebook Celle 4.1-4.2)

**Perché:** Questo è il deliverable finale della Coppia 2: la seconda riga della Tabella 1. Richiede orchestrazione di tutti i componenti precedenti.

**Come:**
1. **Cella 4.1 (già presente nel notebook, da completare):**
   - Istanzia `HaMeR(config)`, chiama `load_pretrained_weights` per caricare pesi ufficiali.
   - Crea optimizer `AdamW` con LR e weight_decay da config.
   - Crea `HaMeRLoss(config)` (Task A).
   - Crea train/val dataset e dataloader (già codice presente).
   - Istanzia `Trainer` con `compute_metrics_fn` che usa `hand_errors` + `summarize` per validazione.
   - **Da aggiungere:** LR scheduler (cosine con warmup) passato al Trainer o gestito internamente.

2. **Cella 4.2 (già presente, da scommentare/completare):**
   - `trainer.fit(hamer_cfg.epochs, run_name="hamer-finetuned")` lancia training.
   - Al termine, carica `best.pth` da `checkpoint_dir/hamer_finetuned/`.
   - Chiama `evaluate_hand_metrics(model, test_loader, device)` (già implementata da Coppia 1) sul test set.
   - Stampa e salva i risultati (8 metriche Tabella 1) in JSON per il report.

**Gestione GPU T4:**
- Batch size 32 (config), mixed precision True, grad_accum_steps 1.
- Se OOM: ridurre batch size a 16 e aumentare grad_accum_steps a 2 (equivalente), oppure congelare backbone parzialmente.
- Monitorare memoria con `nvidia-smi` durante prime epoch.

**Output atteso:** Seconda riga Tabella 1 completata con valori numerici, salvati in `output_dir/table1_hamer_finetuned.json`, confrontabili con prima riga (pretrained) e Baseline (traccia).

---

### Task E: Test Unitari e Verifiche (pytest)

**Perché:** Garantire correttezza di loss, metriche, Dataset, e Trainer prima dell'addestramento lungo. Il progetto ha già `tests/` (cella 2B.8); vanno estesi per coprire il nuovo codice.

**Come:**
- **Test Loss (`tests/test_losses.py`):** Crea tensori sintetici pred/GT con offset noto (es. traslazione +5mm, rotazione nota). Verifica che:
  - L3D assoluto cattura l'offset.
  - L3D root-relative è zero se solo traslazione globale.
  - LMANO rotazioni è zero se matrici identiche.
  - Maschera `hand_visible` esclude correttamente campioni.
- **Test Metriche (`tests/test_metrics.py`):** Già parzialmente presenti; verificare che `summarize` aggrega correttamente per-sample errors, che AUC calcola area sotto PCK curve, che Procrustes allineamento rimuove scala/rotazione/traslazione.
- **Test Dataset (`tests/test_dataset.py`):** Verifica che batch ha tutti i campi Contratto 1, che `hand_visible` calcolato correttamente (almeno 50% giunti in immagine), che `mano_rotmat` ha shape (16, 3, 3) e proprietà rotazione (ortogonale, det=1).
- **Test Trainer (`tests/test_trainer.py`):** Mock model/loss/dataloader piccoli; verifica che `train_epoch` fa forward/backward/step, che `validate` chiama `hand_errors`+`summarize`, che checkpoint salva/ripristina stato.

**Alternative:** Usare `pytest -q tests` (cella 2B.8) come smoke test prima di ogni training run.

---

## Sezione 3: Divisione Equa del Lavoro tra i Due Componenti

Considerando che siamo in due e dobbiamo lavorare in parallelo senza dipendenze strette, dividiamo i task in due "pacchetti" ortogonali che coprono aspetti complementari del pipeline: uno si occupa della **parte dati/loss/validazione** (tutto ciò che riguarda ground truth, calcolo errori, metriche), l'altro della **parte modello/training/orchestrazione** (tutto ciò che riguarda forward, backward, ottimizzazione, checkpointing, esecuzione).

### Persona A: "Data & Loss Specialist" — Focus su Ground Truth, Loss, Metriche, Dataset

**Responsabilità principali:**
- **Task A completo:** Implementazione `HaMeRLoss` in `src/models/losses.py` con tutti i termini (L3D assoluto, L3D root-relative, L2D normalizzata, LMANO rotazioni, LMANO betas + regolarizzazione), pesi da config, maschera `hand_visible`.
- **Task E parziale (Data/Metrics):** Test per `HaMeRLoss` (tensori sintetici con offset noti), test per `hand_errors`/`summarize`/`evaluate_hand_metrics` (verifica aggregazione corretta, AUC, Procrustes), test per Dataset (campi batch, `hand_visible`, `mano_rotmat` proprietà).
- **Verifica contratti:** Controllare che `batch["mano_rotmat"]` dal Dataset corrisponda esattamente al formato atteso dalla loss (indice 0=global_orient, 1-15=hand_pose, posa media inclusa, matrici ortogonali). Verificare che `pred["global_orient"]` + `pred["hand_pose"]` dal modello HaMeR abbiano stesso layout.
- **Config loss weights:** Estendere `config.train.hamer.loss_weights` nel config.yaml con chiavi per ogni termine (es. `l3d_abs`, `l3d_rel`, `l2d`, `lmano_rot`, `lmano_betas`, `lmano_betas_reg`) e valori di default ragionevoli (es. 1.0 per tutti, 0.1 per reg betas).

**Perché questa divisione:** Tutti questi task ruotano attorno al "lato target" del training: ground truth, calcolo errori, funzioni di costo. Lavorano su file separati (`losses.py`, `metrics.py`, `dataset.py`, `tests/`) e non toccano il training loop né il modello. La Persona A può sviluppare e testare la loss indipendentemente usando tensori sintetici, senza aver bisogno che il Trainer funzioni.

**Deliverable Persona A:**
- `src/models/losses.py` → `HaMeRLoss` completa e testata.
- `tests/test_losses.py`, `tests/test_metrics_extended.py`, `tests/test_dataset_contract.py` passanti.
- Config aggiornato con `loss_weights` per HaMeR.
- Documentazione inline dei termini loss e loro motivazione.

---

### Persona B: "Model & Training Specialist" — Focus su Modello, Training Loop, Checkpoint, Esecuzione

**Responsabilità principali:**
- **Task B completo:** Implementazione `train_epoch`, `validate`, `fit` in `src/training/trainer.py` con mixed precision, gradient accumulation, LR scheduling (cosine + warmup), gradient clipping, checkpointing (periodico + best), W&B logging, resume automatico.
- **Task C completo:** Implementazione `load_pretrained_weights` in `src/models/hamer/model.py` per mappare pesi ufficiali HaMeR → modello `HaMeR` addestrabile (backbone ViT + 3 head MLP), verifica `strict=True` o log mismatch.
- **Task D completo:** Completamento celle 4.1-4.2 notebook: istanziazione modello con pesi pre-addestrati, optimizer, loss, Trainer, lancio training, valutazione finale su test set con `evaluate_hand_metrics`, salvataggio risultati Tabella 1.
- **Task E parziale (Trainer):** Test per `Trainer` (mock model/loss/loader, verifica forward/backward/step, checkpoint save/load, validate chiama metriche corrette).
- **Gestione GPU/OOM:** Monitoraggio memoria durante prime epoch, eventuale aggiustamento batch size / grad_accum / freeze backbone parziale (parametro config).

**Perché questa divisione:** Tutti questi task ruotano attorno al "lato modello/ottimizzazione": forward pass, backward, update parametri, gestione stato training. Lavorano su `trainer.py`, `model.py`, notebook, e richiedono GPU per test reali. La Persona B può sviluppare il Trainer con model/loss mockati, poi integrare la loss reale (Task A) quando pronta — l'interfaccia è il dizionario `loss` restituito da `HaMeRLoss.forward`.

**Deliverable Persona B:**
- `src/training/trainer.py` → `Trainer` completa e testata.
- `src/models/hamer/model.py` → `load_pretrained_weights` funzionante.
- Notebook celle 4.1-4.2 eseguibili end-to-end.
- `tests/test_trainer.py` passante.
- Checkpoint `best.pth` in `checkpoint_dir/hamer_finetuned/` e risultati Tabella 1 in `output_dir/table1_hamer_finetuned.json`.

---

### Punti di Sincronizzazione (Minimi, Ben Definiti)

1. **Interfaccia Loss:** Persona A definisce la firma `HaMeRLoss.forward(pred, batch) -> dict[str, Tensor]` con chiavi fisse (`loss`, `l3d_abs`, `l3d_rel`, `l2d`, `lmano_rot`, `lmano_betas`, `lmano_betas_reg`). Persona B la usa in `train_epoch` senza conoscere l'implementazione interna. **Sync point:** Appena Persona A ha la firma definita (anche con implementazione dummy che restituisce zeri), Persona B può completare `train_epoch`.

2. **Formato `mano_rotmat`:** Persona A verifica che `batch["mano_rotmat"]` dal Dataset ha layout corretto. Persona B verifica che `HaMeR.forward` restituisca `global_orient` (B,1,3,3) e `hand_pose` (B,15,3,3) concatenabili in (B,16,3,3) per confronto diretto. **Sync point:** Test congiunto su un batch reale (cella 2.3 notebook) che stampa shapes e verifica ortogonalità.

3. **Config `loss_weights`:** Persona A propone nomi chiavi e default; Persona B li usa nel Trainer per logging. **Sync point:** Commit unico su `configs/config.yaml` con sezione `train.hamer.loss_weights`.

4. **Checkpoint `best.pth`:** Persona B decide metrica di selezione (es. `val_MPJPE`); Persona A conferma che `validate` restituisce quella metrica via `summarize`. **Sync point:** Accordo su nome chiave nel dizionario returned da `validate` (es. `MPJPE`).

---

### Ordine di Esecuzione Suggerito (Parallelo dove possibile)

| Settimana | Persona A | Persona B |
|-----------|-----------|-----------|
| 1 | Task A: `HaMeRLoss` implementazione + test sintetici | Task B: `Trainer.train_epoch`/`validate`/`fit` scheletro con mock loss |
| 2 | Task E: Test loss/metriche/dataset completi | Task C: `load_pretrained_weights` mapping pesi ufficiali |
| 3 | Config `loss_weights` + verifica `mano_rotmat` layout | Integrazione: Trainer usa `HaMeRLoss` reale, test Trainer end-to-end mock |
| 4 | Supporto debugging training (se loss non converge) | Task D: Esecuzione fine-tuning reale su Colab T4, monitoraggio, aggiustamenti |
| 5 | Analisi risultati, confronto Tabella 1 pretrained vs finetuned | Valutazione finale `evaluate_hand_metrics` su test, salvataggio JSON |

---

## Note Finali per il Report

- **Fine-tuning vs Training da zero:** La traccia parla di "training HaMeR architecture" e "full-trained version". Partire dai pesi pre-addestrati è l'unica scelta realistica su T4 (HaMeR ViT-H ≈ 630M parametri). Nel report va motivato: transfer learning da dataset ampi (HaMeR pre-addestrato su DexYCB tra gli altri, paper Sec. 3.5) → fine-tuning sul nostro subset 10% per adattamento dominio.
- **Stesso split per tutto:** Ribadire nel report che entrambe le righe Tabella 1 usano identico test set, identico filtro `hand_visible`, identiche metriche. Riportare `n_evaluated` e `n_excluded` per trasparenza.
- **Analisi errori:** Confrontare le due righe: dove migliora il fine-tuning? (Probabilmente MPJPE/MPVPE per adattamento a subject-01 specifico, lighting, background). Dove no? (Forse RRJ/RRV se forma mano già ben catturata dal pretrained). Discutere nel report.

---

*Piano salvato in `docs/superpowers/plans/2026-12-11-task2-coppia2-finetuning-plan.md`. Pronto per revisione e scelta modalità esecuzione (subagent-driven vs native).*