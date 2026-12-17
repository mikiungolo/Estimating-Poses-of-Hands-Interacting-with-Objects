# Diario del lavoro – Project 1 HOI (AML 2026-27)

Questo documento tiene traccia di **cosa abbiamo fatto, perché, e a quale richiesta della traccia si riferisce**.
Si aggiorna ogni volta che si aggiunge o si modifica codice: una sezione per ogni blocco di lavoro, la più recente in fondo.

Per ogni blocco trovi:
- **Riferimento alla traccia**: la frase del PDF `project_1_HOI_AML2026` a cui risponde;
- **Cosa abbiamo fatto** e in quali file;
- **Come funziona**, spiegato in parole semplici;
- **Come lo abbiamo verificato**;
- **Scelte da motivare nel report**;
- **Cosa resta aperto**.

## Come aprire il notebook su Colab

- **Ramo `main`:** pulsante **Open In Colab** in cima al README della repo.
- **Un altro ramo:** stesso link, cambiando solo il nome del ramo:
  `https://colab.research.google.com/github/mikiungolo/Estimating-Poses-of-Hands-Interacting-with-Objects/blob/NOME-DEL-RAMO/main.ipynb`
  (cioè l'indirizzo del file su GitHub con `colab.research.google.com/github/` al posto di `github.com/`).
- **In alternativa, da Colab:** File → Apri notebook → scheda GitHub → `mikiungolo/Estimating-Poses-of-Hands-Interacting-with-Objects` → scegli il ramo → `main.ipynb`.
- In ogni caso, nella cella **1.1** metti lo stesso nome del ramo in `BRANCH`.

## Indice

| # | Blocco | Data | Ramo |
|---|---|---|---|
| 1 | [Setup del progetto (Fase 0)](#1-setup-del-progetto-fase-0) | 28/11/2026 | `main` |
| 2 | [Funzione condivisa di lettura del dataset](#2-funzione-condivisa-di-lettura-del-dataset) | 29/11/2026 | `main` |
| 3 | [Parte 1 · Coppia 2: rappresentazione di mano e oggetti, active object](#3-parte-1--coppia-2-rappresentazione-di-mano-e-oggetti-active-object) | 30/11/2026 | `task1---coppia2` |
| 4 | [Revisione del ramo task1-fra: oggetti senza posa](#4-revisione-del-ramo-task1-fra-oggetti-senza-posa) | 04/12/2026 | `task1-fra` |
| 5 | [Parte 1 · Coppia 2: risultati sui dati veri](#5-parte-1--coppia-2-risultati-sui-dati-veri) | 04/12/2026 | `task1-fra` |
| 6 | [Parte 1 completa in main: unione delle due coppie](#6-parte-1-completa-in-main-unione-delle-due-coppie) | 09/12/2026 | `main` |
| 7 | [Parte 2 · passo 0 comune: batch per HaMeR](#7-parte-2--passo-0-comune-batch-per-hamer) | 10/12/2026 | `main` |
| 8 | [Parte 2 · Coppia 1: metriche della Tabella 1](#8-parte-2--coppia-1-metriche-della-tabella-1) | 11/12/2026 | `task2--coppia1-gaffo` |
| 9 | [Parte 2 · Coppia 1: HaMeR pre-addestrato, prima riga della Tabella 1](#9-parte-2--coppia-1-hamer-pre-addestrato-prima-riga-della-tabella-1) | 11/12/2026 | `task2--coppia1-gaffo` |
| 10 | [Parte 2 · Coppia 2: fine-tuning di HaMeR, revisione e correzioni](#10-parte-2--coppia-2-fine-tuning-di-hamer-revisione-e-correzioni) | 13/12/2026 | `task2-finetuning` |
| 11 | [Split con test mai visto da HaMeR e crop jitter (indicazioni della TA)](#11-split-con-test-mai-visto-da-hamer-e-crop-jitter-indicazioni-della-ta) | 15/12/2026 | `task2-finetuning` |
| 12 | [Due versioni di "HaMeR" allenato: fine-tuning e da zero](#12-due-versioni-di-hamer-allenato-fine-tuning-e-da-zero) | 16/12/2026 | `main` |

---

## 1. Setup del progetto (Fase 0)

**Riferimento alla traccia:** *"Deliver the PyTorch code for all the steps of the project, with the notebooks or scripts needed to reproduce your results."*

### Il problema
Colab è un computer **temporaneo**: quando la sessione si chiude cancella tutto, cioè dataset, modelli allenati e figure. Inoltre il dataset (circa 14 GB) e il modello MANO (licenza personale) non possono andare su GitHub.

### Come lavoriamo
| Cosa | Dove | Perché |
|---|---|---|
| Codice | **GitHub**, ognuno sul suo ramo e poi pull request verso `main` | Versioni, lavoro in parallelo, consegna |
| Dataset, MANO, checkpoint, figure | **Drive personale** di ognuno: `MyDrive/HOI_Project` | Restano anche quando Colab si chiude |
| Calcoli con GPU | **Colab**, un solo notebook: `main.ipynb` | GPU gratuita |
| Grafici e metriche | **Weights & Biases** | Usato nei lab, raccoglie i run di tutti |

### Cosa abbiamo fatto
| File | Modifica |
|---|---|
| `configs/config.yaml` | Percorsi sul Drive personale, ID dei 3 file DexYCB (dati, calibrazione, modelli degli oggetti), sezione `wandb`, una cartella di checkpoint per ogni modello |
| `scripts/download_dataset.py` | La prima volta scarica gli archivi nel Drive; a ogni sessione li copia sul disco di Colab e li estrae in `/content/dexycb`; controlla che MANO ci sia |
| `main.ipynb`, sezione 1 | Setup in 6 celle: clone/pull del ramo scelto, dipendenze, Drive, dati, login a Wandb, controllo dell'ambiente |
| `src/training/trainer.py` | Ogni modello salva e riprende i checkpoint dalla **sua** cartella (prima si rischiava di riprendere il checkpoint di un altro modello) |
| `pyproject.toml`, `.gitignore`, `README.md` | `wandb` tra le dipendenze; dataset, MANO e output esclusi da Git; istruzioni aggiornate |

### Scelte da motivare
- **Il dataset si copia e si estrae sul disco di Colab a ogni sessione (10–15 minuti).** Leggere migliaia di file piccoli direttamente da Drive renderebbe il training molto più lento, perché ogni file passa via rete. Se più avanti servirà, lo si può accelerare con un dataset preprocessato in pochi file grandi.
- **Un Drive per persona**, deciso dal gruppo: ognuno ha la sua copia dei dati, e i risultati non si sovrascrivono.

---

## 2. Funzione condivisa di lettura del dataset

**Riferimento alla traccia:** *"First, create a dataset class to load the images and annotations of the dataset."* Questa è la **base comune** su cui le due coppie costruiscono la classe Dataset.

### Com'è fatto DexYCB (soggetto 1, il "10%" del progetto)
```
20200709-subject-01/
├── <sequenza>/                      100 sequenze = 100 prese di oggetti
│   ├── meta.yml                     oggetti sul tavolo, oggetto afferrato, mano destra/sinistra
│   └── <camera>/                    8 camere
│       ├── color_XXXXXX.jpg         immagine RGB 640x480
│       ├── aligned_depth_to_color_XXXXXX.png   profondità
│       └── labels_XXXXXX.npz        annotazioni del frame
calibration/                         parametri delle camere, forma della mano di ogni soggetto
models/                              mesh 3D degli oggetti YCB
```
In totale circa 58.000 immagini, contando le 8 camere.

### Cosa abbiamo fatto
`src/data/dexycb_io.py`, con:
- `build_index()`: l'elenco di tutte le immagini come (sequenza, camera, frame);
- `load_frame()`: un'immagine con tutte le sue annotazioni;
- `project_points()`: da punti 3D a pixel.

### Il "contratto": cosa restituisce `load_frame`
| Chiave | Forma | Unità e significato |
|---|---|---|
| `rgb` | (480, 640, 3) | immagine |
| `depth` | (480, 640) | profondità in **mm** (verificato sui dati veri, vedi blocco 5); 0 = non misurata |
| `joints_2d` | (21, 2) | giunti della mano in pixel |
| `joints_3d` | (21, 3) | giunti in 3D, **millimetri**, sistema della camera |
| `mano_pose` | (48,) | 3 rotazione globale + 45 coefficienti PCA delle dita |
| `mano_trans` | (3,) | traslazione della mano, **metri** (come la vuole MANO) |
| `mano_betas` | (10,) | forma della mano del soggetto |
| `K` | (3, 3) | parametri della camera |
| `ycb_ids`, `obj_poses` | (N,), (N, 3, 4) | oggetti sul tavolo e loro posa [R \| t], t in **millimetri** |
| `grasp_ind`, `grasped_name` | – | oggetto che DexYCB indica come afferrato |
| `hand_valid` | bool | `False` se la mano non è annotata in quella vista |

### Trappole risolte
- I file di calibrazione usano un formato YAML (`!!python/tuple`) che il lettore standard rifiuta.
- Il dataset è in **metri**, il progetto chiede i **millimetri**.
- Ognuna delle 8 camere ha i suoi parametri.

### Verifica
Proiettando `joints_3d` con `K` si ottiene `joints_2d` con un errore **sotto mezzo pixel**. Test: `tests/test_dexycb_io.py`.

---

## 3. Parte 1 · Coppia 2: rappresentazione di mano e oggetti, active object

**Riferimenti alla traccia (Parte 1, Data inspection):**
- *"Explore the dataset and recognize the representation of the information needed for the project (e.g joint and mesh representation)."*
- *"The RGB and the Depth frames are available but also the translation and rotation of each object in the scene. The joints of the hands in 2D and 3D are available too."* (Figura 2)
- *"An active object is strictly defined as an object in direct contact with the hand in a given frame. Frames without active contact must be identified and handled accordingly."*

### I concetti in breve
- **Rappresentazione a giunti:** la mano descritta da 21 punti (polso + 4 per dito).
- **Rappresentazione a mesh (MANO):** la mano descritta dalla sua "pelle", una superficie di **778 vertici** e 1538 triangoli. MANO è un modello parametrico: dati pochi numeri (posa, forma, traslazione), genera la mesh e i giunti.
- **Oggetti YCB:** ogni oggetto ha la sua mesh 3D; la **posa 6D** (rotazione R + traslazione t) dice dove si trova nella scena.
- **Active object:** l'oggetto che la mano sta toccando. Si misura la distanza tra i vertici della mano e la superficie di ogni oggetto.

### Step e file
| Step | Cosa | File | Cella del notebook |
|---|---|---|---|
| 0 | Rendere MANO caricabile | `scripts/convert_mano.py` | 2B.1 |
| 1 | Mano con MANO, confronto giunti/mesh | `src/utils/mano.py` | 2B.2 |
| 2 | Figura di ispezione: RGB, profondità, giunti 2D/3D, pose degli oggetti | `src/utils/visualization.py` | 2B.3 |
| 3 | Mesh di mano e oggetti sull'immagine | `src/utils/objects.py`, `visualization.py` | 2B.4 |
| 4 | Active object per ogni frame | `src/utils/contact.py`, `scripts/compute_active_object.py` | 2B.5 |
| 5 | Statistiche ed esempi per il report | – | 2B.6, 2B.7 |
| – | Test automatici | `tests/test_mano.py`, `tests/test_contact.py` | 2B.8 |

### Step 0 – Perché serve convertire MANO
`MANO_RIGHT.pkl` contiene oggetti di `chumpy`, una vecchia libreria che con Python 3.13 (quello di Colab) non si installa più. `convert_mano.py` legge il file senza chumpy e salva una copia con soli array numpy, `MANO_RIGHT_clean.pkl`, nel Drive. Va fatto una volta sola.

### Step 1 – MANO con le impostazioni di DexYCB (verificate)
| Parametro | Valore | Cosa succede se è sbagliato |
|---|---|---|
| Posa | `mano_pose[:3]` rotazione globale, `mano_pose[3:]` **45 coefficienti PCA** | – |
| `flat_hand_mean` | **False**: si somma la posa media della mano | errore di circa **32 mm** |
| Forma `betas` | quella del soggetto, dalla calibrazione | errore di circa **5 mm** |
| Traslazione | `mano_trans`, in **metri**, sommata alla fine | – |
| Giunti | 16 di MANO + 5 punte delle dita (vertici 745, 317, 444, 556, 673), **riordinati** nell'ordine DexYCB | giunti scambiati tra le dita |

**Verifica:** su un frame reale, con i numeri copiati arrotondati a 3 decimali, i 21 giunti ricostruiti coincidono con `joints_3d` con un errore medio di **0,7 mm**, dovuto solo all'arrotondamento. Nel notebook (2B.2) lo stesso controllo si fa su 300 immagini a caso: sui dati veri l'errore è **0,11 mm** (blocco 5).

### Step 2–3 – Figure
- **2B.3 (Figura 2 della traccia):** RGB con i giunti 2D, mappa di profondità, giunti 3D, e per ogni oggetto posizione e rotazione (frecce degli assi x, y, z). Salvata in `outputs/data_inspection.png`.
- **2B.4:** mesh MANO della mano e mesh degli oggetti, proiettate sull'immagine con i parametri della camera.

### Step 4 – Active object
Per ogni (sequenza, frame):
1. si prende **una** vista in cui la mano è annotata: la distanza in 3D non dipende dalla camera, quindi circa 7.000 calcoli invece di 58.000;
2. si ricostruisce la mano con MANO (778 vertici, in mm);
3. si misura la distanza della mano da **ogni oggetto sul tavolo**;
4. **active object = l'oggetto più vicino, se la distanza è sotto 5 mm**; altrimenti il frame non ha active object (`-1`).

**Come si misura la distanza:** la superficie di ogni oggetto è campionata con 50.000 punti (circa 1 mm di distanza tra uno e l'altro), e si cerca il punto più vicino con un KD-tree. Per velocità, invece di spostare l'oggetto si porta la mano nel sistema di riferimento dell'oggetto, R^T (p − t): così il KD-tree di ogni oggetto si costruisce una volta sola.

**Output:** `<Drive>/HOI_Project/outputs/active_object.npz`, una riga per frame:

| Campo | Significato |
|---|---|
| `sequence`, `frame`, `serial` | frame e vista usata |
| `hand_valid` | se la mano è annotata |
| `ycb_ids`, `obj_dist_mm` | oggetti sul tavolo e distanza della mano da ognuno |
| `min_dist_mm` | distanza dall'oggetto più vicino |
| `active_ycb_id` | active object, oppure `-1` |
| `grasped_id` | oggetto "afferrato" secondo DexYCB, solo per confronto |

Il Dataset lo legge con `src.utils.contact.active_lookup()`.

### Scelte da motivare nel report
1. **Soglia di 5 mm:** la traccia usa 5 mm come esempio di contatto nell'estensione "Contact pose estimation". In 2B.6 mostriamo anche 2, 10 e 20 mm.
2. **Distanza punto-superficie:** è la definizione della traccia (*"Euclidean point-to-surface distance"*); la superficie è approssimata con campioni a circa 1 mm.
3. **Tutti gli oggetti della scena:** la traccia definisce l'active object come *"an object in direct contact"*, non come l'oggetto afferrato. Usiamo quello afferrato da DexYCB solo come controllo (2B.6 stampa in che percentuale coincidono).
4. **Una vista per frame:** la distanza 3D è la stessa da qualsiasi camera.

### Cosa resta aperto
- **Come gestire i frame senza active object**, da decidere nel Dataset (Coppia 1): scartarli dal training dell'oggetto o tenerli con un'etichetta. Va scritto nel report.
- ~~Da confermare sui dati veri~~ Confermati nel blocco 5: profondità in mm, mani non annotate riconosciute, mesh caricate correttamente, 50 sequenze con la mano sinistra.

### Cosa NON fa questa parte
Classe Dataset, ritaglio sulla mano, split 80/10/10, augmentation: sono della **Coppia 1**.

---

## 4. Revisione del ramo task1-fra: oggetti senza posa

**Riferimento alla traccia:** stessa del blocco 3 (*"an active object is strictly defined as an object in direct contact with the hand in a given frame"*).

### Cosa è emerso sui dati veri
Eseguendo la sezione 2B sui dati veri, Frattox ha scoperto che in alcuni frame DexYCB **non ha la posa di un oggetto** e la scrive come una matrice di **tutti zeri**. Il codice del blocco 3 la trattava come una posa vera: con una rotazione fatta di soli zeri tutta la mano "collassa" in un punto, la distanza calcolata non ha senso, e poteva far scegliere l'active object sbagliato.

### Modifiche (ramo `task1-fra`)
| Chi | File | Modifica |
|---|---|---|
| Frattox | `scripts/compute_active_object.py` | Gli oggetti senza posa vengono esclusi dal calcolo della distanza |
| Frattox | `src/utils/contact.py` | `select_active_object` gestisce il caso in cui nessun oggetto ha una distanza valida: niente active object |
| Frattox | `tests/test_mano.py` | Il test trova MANO anche quando c'è solo il file "clean" |
| Revisione | `src/utils/objects.py` | Nuova funzione `is_valid_pose()`: una posa è valida se è finita e la rotazione ha determinante 1. Un controllo unico, usato ovunque |
| Revisione | `scripts/compute_active_object.py` | Per un oggetto senza posa la distanza è `nan` ("non misurabile") invece di `inf` ("infinitamente lontano") |
| Revisione | `src/utils/contact.py` | Le statistiche distinguono i frame con la mano (`frames_with_hand`) da quelli davvero misurati, con mano e almeno un oggetto con posa (`frames_measured`) |
| Revisione | `main.ipynb` | Le celle 2B.3 e 2B.4 non disegnano gli oggetti senza posa, che altrimenti comparirebbero come "fantasmi"; 2B.6 usa solo i frame misurati; `BRANCH` torna `"main"` |
| Revisione | `tests/test_contact.py` | Test per pose mancanti e per `is_valid_pose`; rimosso un import inutilizzato in `tests/test_mano.py` |

### Verifica
Mini-dataset con pose azzerate di proposito (un oggetto in 10 frame, tutti gli oggetti in 3 frame): l'oggetto senza posa viene ignorato; i frame senza alcuna posa risultano non misurati e senza active object; tutte le celle 2B girano; 16 test su 16 passati.

### Da scrivere nel report
Che gli oggetti senza posa (tutti zeri) vengono esclusi dalla ricerca dell'active object. Sui dati veri del soggetto 1, nei frame con la mano annotata non ce ne sono (`frames_measured` = `frames_with_hand` = 6.928, blocco 5): la protezione resta per i frame senza mano e per eventuali altri soggetti.

---

## 5. Parte 1 · Coppia 2: risultati sui dati veri

Esecuzione completa della sezione 2B su Colab (04/12/2026, commit `5ea032c`; figura della profondità rigenerata con il commit `006ed27`), soggetto 1 di DexYCB. Le figure sono in `<Drive>/HOI_Project/outputs/`: `data_inspection.png`, `active_object_stats.png`, `active_object_examples.png`; la tabella è `active_object.npz`.

### I numeri
| Cosa | Valore |
|---|---|
| Sequenze | 100: **50 con la mano destra, 50 con la sinistra** |
| Frame (sequenza × frame) | 7.270, di cui **6.928 (95%) con la mano annotata**; i 342 senza mano sono soprattutto i primi frame delle sequenze |
| Errore MANO (giunti ricostruiti vs `joint_3d`, 300 immagini) | **media 0,11 mm, massimo 0,24 mm** |
| Frame con active object (soglia 5 mm) | **4.792 su 6.928 (69%)** |
| Active object = oggetto afferrato secondo DexYCB | **100%** dei frame con active object |
| Sequenze con almeno un contatto | 100 su 100 |
| Primo contatto | in media al **32%** della sequenza (tra il 19% e il 54%) |
| Frame che perdono il contatto dopo la presa | 15 su più di 4.700 |
| Oggetti senza posa nei frame misurati | 0 (la protezione del blocco 4 qui non entra in gioco) |
| Quota di frame con active object per oggetto | dal 62% (pennarello) al 75% (trapano) |

### Scelta della soglia
| Soglia | 2 mm | 5 mm | 10 mm | 20 mm |
|---|---|---|---|---|
| Frame con active object | 66,2% | **69,2%** | 71,4% | 74,8% |

Le distanze si dividono in due gruppi netti: 4.509 frame **sotto 1 mm** (mano sull'oggetto) e 1.749 **oltre 20 mm** (mano lontana), con pochi frame in mezzo (circa 670 tra 1 e 20 mm). Per questo il risultato cambia poco con la soglia: 5 mm, il valore usato nella traccia per il contatto, è una scelta solida.

### Cosa mostrano le figure
- **Figura di ispezione (2B.3):** giunti 2D sulla mano, mappa di profondità, giunti 3D e assi di ogni oggetto.
  - **Profondità in millimetri** (confermato): i giunti della mano sono a circa 850 mm dalla camera (`joints_3d`) e nella mappa la mano risulta intorno ai 1.000 mm.
  - **Scala dei colori:** con la scala automatica alcuni pixel non validi (fino a circa 60.000 mm) rendevano tutta la mappa viola. Lo sfondo del laboratorio arriva a 8–14 m, quindi anche togliendo quei pixel mano e oggetti restavano schiacciati in un solo colore. La scala è quindi fissata sulla **zona dell'interazione, fino a 2 m**: mano, oggetti e tavolo hanno colori distinti, lo sfondo lontano diventa un colore unico.
- **Mesh (2B.4):** la mesh MANO e le mesh YCB combaciano con mano e oggetti veri.
- **Distanza nel tempo (2B.6):** in ogni sequenza la distanza scende (avvicinamento), va sotto 5 mm (presa) e ci resta (sollevamento).
- **Esempi (2B.7):** banana tenuta in mano a 0,3 mm. Nell'altro esempio la mano *sembra* sulla caraffa nell'immagine, ma in 3D è a 72 mm: la sequenza è a metà avvicinamento (135 → 108 → 87 → 72 → 62 mm…) e il contatto arriva 9 frame dopo. Sovrapporsi in 2D non vuol dire toccarsi in 3D: è l'ambiguità di profondità di cui parla la traccia.

### Frase pronta per il report
*"We reconstruct the MANO hand mesh with a mean joint error of 0.11 mm with respect to the DexYCB annotations, for both right- and left-hand sequences. We define the active object as the YCB object whose surface is within 5 mm of the hand mesh: 69% of the 6,928 frames with an annotated hand have an active object, which always coincides with the grasped object annotated in DexYCB. The hand-object distance is bimodal (below 1 mm vs. above 20 mm), so the result is robust to the threshold (66-75% for 2-20 mm)."*

### Cosa resta per la Parte 1
Unione con il lavoro della Coppia 1: vedi blocco 6.

---

## 6. Parte 1 completa in main: unione delle due coppie

**Riferimento alla traccia:** *"First, create a dataset class to load the images and annotations of the dataset"* e *"Frames without active contact must be identified and handled accordingly."*

### Cosa era successo
Il ramo della Coppia 1 (`task1.1`, con Dataset, EDA e split) è stato unito in `main` insieme a una versione di `task1-fra` **precedente** agli ultimi 5 commit della Coppia 2 (blocchi 4 e 5). Inoltre il Dataset ricalcolava l'active object per conto suo, con regole diverse da quelle del blocco 3.

### Modifiche (direttamente su `main`)
| File | Modifica |
|---|---|
| `src/utils/objects.py`, `src/utils/contact.py`, `scripts/compute_active_object.py`, `tests/test_contact.py`, `tests/test_mano.py`, `README.md`, questo diario | Riportati alla versione finale della Coppia 2 (blocchi 4 e 5): pose valide, statistiche sui frame misurati, pulsante Colab |
| `main.ipynb` | Tenuta la versione di `main`, con la cella 2.0 (EDA) della Coppia 1, e applicate solo le 5 righe della Coppia 2 (scala della profondità a 2 m, pose valide in 2B.3 e 2B.4, frame misurati in 2B.6). Il file non è stato riformattato |
| `src/data/dataset.py` | **Active object unificato:** `_is_active_object` legge la tabella `active_object.npz` (una sola volta, all'avvio del Dataset) invece di ricalcolare la distanza a ogni immagine |
| `src/data/dataset.py` | **Parametri della camera:** `__getitem__` restituisce il K **della camera di quell'immagine**. Prima usava il K della prima camera per tutte e 8, che hanno parametri diversi, e le proiezioni 3D→2D sarebbero state sbagliate per 7 camere su 8 |
| `src/data/eda.py` | Il controllo dell'errore di riproiezione (cella 2.0) usa il primo frame **con la mano**. Prima usava il primo frame in assoluto, che non ha la mano: i giunti valevano −1000 (valore segnaposto) e l'errore stampato era circa 10¹¹ pixel, un numero privo di significato |
| `src/utils/geometry.py`, `src/utils/__init__.py` | Rimosse `load_obj_mesh` e `compute_min_vertex_distance`, che servivano solo al vecchio calcolo e duplicavano `objects.py` e `contact.py` |

### Perché un'unica definizione di active object
| | Calcolo precedente nel Dataset | Definizione unica (blocco 3) |
|---|---|---|
| Soglia | 3 mm | **5 mm** (valore della traccia, `config.active_object.threshold_mm`) |
| Distanza | vertice-vertice | punto-superficie (campioni a circa 1 mm) |
| Oggetti considerati | solo quello afferrato | tutti quelli sul tavolo |
| Quando | a ogni immagine caricata (MANO + mesh ogni volta) | una volta per tutto il dataset (cella 2B.5) |

- Con la distanza **vertice-vertice** una mano appoggiata al centro di una faccia grande dell'oggetto risulta lontana, perché i vertici della mesh possono essere distanti diversi millimetri; con una soglia piccola si perdono contatti veri. La distanza dalla superficie evita il problema.
- Sui dati veri la scelta della soglia cambia poco: 66% dei frame con active object a 2 mm, 69% a 5 mm (blocco 5). Per cambiarla basta modificare `threshold_mm` e rilanciare la cella 2B.5.
- Il Dataset ora richiede che `active_object.npz` esista: se manca, dà un errore che dice di eseguire la cella 2B.5.

### Verifica
- Mini-dataset finto con 10 sequenze, 2 camere con parametri diversi e una tabella dell'active object nota:
  - lo split è per sequenza, senza sovrapposizioni (8/1/1);
  - l'active object letto dal Dataset coincide con la tabella su tutte le 80 immagini;
  - se la tabella manca, l'errore spiega cosa fare;
  - ogni immagine usa il K della sua camera.
- Test: 13 passati; i 3 che richiedono il file MANO sono stati verificati su Colab con i dati veri (blocco 5).
- **Su Colab con i dati veri** (09/12): tutte le celle delle sezioni 1, 2 e 2B eseguite senza errori; 22 test passati e 6 saltati; 46.512 immagini di train da 80 sequenze; 8 K diversi in un batch, con errore 3D→2D di 0.0 px su ogni immagine con la mano; 69% dei frame con active object a 5 mm.

### Da decidere per il training (Parte 3)
- **Frame senza active object:** il Dataset li segnala con `is_active = False`. Per esempio si può escluderli dalla loss dell'oggetto, oppure dare loro un peso minore. Va deciso quando si scrive la loss e motivato nel report.
- **Frame senza mano** (circa il 5%: 6928 frame su 7270 hanno la mano; dal blocco 7 il batch ha `hand_valid`): i giunti 2D valgono −1 e quelli 3D −1000, che sono valori segnaposto. Il Dataset oggi **non** restituisce un flag per riconoscerli. Prima di scrivere la loss bisogna escluderli, altrimenti la rete impara a predire −1000. Si può aggiungere `"hand_valid"` al dizionario di `__getitem__` (il valore c'è già in `load_frame`), oppure riconoscere i −1000 nella loss.

---

## 7. Parte 2 · passo 0 comune: batch per HaMeR

**Riferimento alla traccia:** *"Second Mandatory Part: Run HaMeR in DexYCB dataset"*: valutare HaMeR pre-addestrato (Tabella 1, prima riga) e allenarlo su DexYCB (seconda riga). Le due coppie lavorano in parallelo e usano lo stesso batch; il contratto completo è in `spiegazioni_progetto/Task2_Contratto_corretto.pdf`.

### Perché un passo comune prima di separarsi
Il batch della Parte 1 non bastava per HaMeR:
- HaMeR prende in input un **ritaglio centrato sulla mano**, non l'immagine intera;
- metriche e loss devono ignorare i **frame senza mano**;
- le metriche sui vertici (MPVPE, RRV, PAV, AUCV) richiedono la **mesh vera**, che il batch non aveva;
- la loss sui parametri MANO deve confrontare **rotazioni**, mentre DexYCB dà coefficienti PCA.

### Modifiche (direttamente su `main`)
| File | Modifica |
|---|---|
| `src/data/crop.py` (nuovo) | `visible_fraction`: quota di giunti dentro l'immagine (usata per `hand_visible`). Ritaglio come nel codice ufficiale di HaMeR: riquadro attorno ai giunti 2D, ingrandito ×2 (`data.crop_scale`), adattato alle proporzioni 192:256 dell'input di HaMeR e reso quadrato; poi ridimensionato a 256×256 (`data.image_size`). Il modello tiene le 192 colonne centrali. Funzioni per passare da coordinate dell'immagine intera a coordinate del ritaglio e viceversa |
| `src/utils/mano.py` | `dexycb_full_pose` e `dexycb_pose_to_rotmat`: dalla posa di DexYCB (3 + 45 PCA, con la posa media) alle 16 matrici di rotazione, nello stesso formato dell'output di HaMeR. `mano_forward_np` ora usa la stessa funzione, così non c'è codice doppio |
| `src/data/dataset.py` | `rgb` è il ritaglio 256×256. Nuovi campi: `crop_box`, `hand_valid`, `hand_visible`, `is_right`, `verts_3d` (mesh vera in mm), `mano_pose` (prima si chiamava `mano_params`), `mano_rotmat`, `mano_betas`, `mano_trans`. Il Dataset carica i modelli MANO all'avvio e, se mancano, dà un errore chiaro |
| `configs/config.yaml` | `data.crop_scale: 2.0`, `data.min_visible_fraction: 0.5` |
| `tests/test_crop.py` (nuovo), `tests/test_mano.py`, `tests/test_dataset.py` | Test del ritaglio, della conversione in rotazioni e dei nuovi nomi |

### Scelte da motivare nel report
- **Ritaglio:** è la stessa preparazione dell'immagine usata da HaMeR, così il modello pre-addestrato vede immagini simili a quelle su cui è stato allenato. Il riquadro viene dai giunti 2D veri, non da un detector: la valutazione misura la ricostruzione della mano, non la sua localizzazione nell'immagine.
- **Mani sinistre:** il ritaglio **non** è specchiato. Lo specchia il modello (Coppia 1), che poi ri-specchia il risultato; così fuori dal modello tutto è nel verso giusto.
- **Frame senza mano:** restano nel Dataset (servono alla Parte 3 per l'oggetto), con `hand_valid = False` e un ritaglio centrale.
- **Mani fuori dall'inquadratura** (`hand_visible`): DexYCB ricostruisce la mano in 3D una volta per scena e la proietta in tutte le 8 telecamere. In alcune telecamere la mano cade **fuori dall'immagine** (per esempio giunti alle righe 574–703 in un'immagine alta 480): l'annotazione esiste (`hand_valid = True`), ma il ritaglio è nero perché la mano non si vede. Su un campione di 98 immagini con la mano: 5% con la mano tutta fuori, 11% con almeno un giunto fuori. Il gruppo ha deciso di **escluderle da metriche e loss**: `hand_visible = True` solo se almeno metà dei 21 giunti è dentro l'immagine (`data.min_visible_fraction: 0.5`). Restano nel Dataset, come i frame senza mano.

### Verifica
Mini-dataset finto con il **modello MANO vero**: una sequenza con la mano destra, una con la sinistra, una senza mano; un pallino bianco disegnato sul polso.
- Il batch ha tutti i campi del contratto, con le forme giuste.
- `verts_3d` coincide con la mesh MANO (in mm), ed è coerente con `joints_3d` (0.0000 mm).
- `mano_rotmat` sono rotazioni vere e corrispondono a `mano_pose`.
- I 21 giunti cadono dentro il ritaglio, e il pallino del polso finisce proprio sul giunto del polso nel ritaglio.
- Senza mano: `hand_valid = False`, giunti a −1000 / −1, mesh a zero.
- Il DataLoader funziona anche con la data augmentation.
- Test: 29 passati, 6 saltati (quelli che richiedono il dataset vero).
- **Su Colab con i dati veri** (10/12, commit `a1ae912`): batch con tutti i campi; su 104 immagini (47 mano destra, 51 sinistra, 6 senza mano) i giunti cadono dentro il ritaglio nel 100% dei casi; mesh da `mano_pose` contro `joints_3d`: 0.12 mm in media; ritagli centrati sulla mano (figura controllata a vista); 28 test passati.

### Da verificare quando si integra HaMeR (Coppia 1)
`mano_rotmat` contiene le rotazioni **complete** delle articolazioni (posa media già aggiunta). È il formato di un MANO con `flat_hand_mean=True`. Quando si integra il codice ufficiale va controllato che HaMeR usi lo stesso; altrimenti va tolta la posa media prima di confrontare.

---

## 8. Parte 2 · Coppia 1: metriche della Tabella 1

**Riferimento alla traccia:** *"implement and evaluate MPJPE, RRJ, PAJ (PA-MPJPE), and AUCJ across all 21 hand joints"* e *"MPVPE, RRV, PAV, and AUCV"* sui 778 vertici MANO (sezione Metrics); la Tabella 1 della Parte 2 usa le stesse 8 colonne.

### Da dove parte
Il codice delle metriche è stato scritto dall'altro componente della coppia (branch `task2---coppia1`). È stato controllato ed è corretto: MPJPE, MPVPE, RRJ, RRV, PAJ, PAV; Procrustes confrontato con un'implementazione di riferimento (Umeyama) su 200 casi con rumore, differenza massima 0.00001 mm; nessuna riflessione permessa (una mano specchiata non risulta allineata); filtro `hand_visible`. Su questo branch (`task2--coppia1-gaffo`) ci sono solo le correzioni elencate sotto.

### Le 8 colonne (solo frame con `hand_visible`)
| Colonna | Cosa misura |
|---|---|
| MPJPE / MPVPE | distanza media tra giunti / vertici predetti e veri, nel sistema camera (posizione assoluta) |
| RRJ / RRV | come sopra dopo aver tolto a predizione e verità la posizione del polso (giunto 0): misura la forma, non dove si trova la mano |
| PAJ / PAV | come sopra dopo l'allineamento di Procrustes (scala, rotazione e traslazione migliori per ogni immagine) |
| AUCJ / AUCV | area sotto la curva PCK da 0 a 50 mm (passo 1 mm) dell'errore di **ogni giunto** / **ogni vertice**, nel sistema camera; valore tra 0 e 1 |

### Correzioni
| File | Modifica |
|---|---|
| `src/utils/metrics.py` | **AUCJ e AUCV** calcolate sull'errore di ogni singolo giunto (21 per immagine) e di ogni vertice (778 per immagine), senza allineamento. Prima erano calcolate sulla media per immagine dopo Procrustes, come scritto (per errore) nella prima versione del contratto |
| `src/utils/metrics.py` | `evaluate_hand_metrics` restituisce anche `n_evaluated` e `n_excluded`: quanti frame sono stati valutati e quanti esclusi perché la mano non è visibile |
| `tests/test_metrics.py` | Valore atteso dell'AUC aggiornato (errore costante di 10 mm → AUC 0.81) e due controlli nuovi: l'AUC usa i singoli giunti e non la media per immagine; i conteggi dei frame |

### Perché l'AUC sugli errori assoluti dei singoli giunti
La traccia dice "AUC 0–50 mm" senza specificare su quali errori. I suoi valori di riferimento (Tabella 2, riga Baseline: AUCJ 0.11 con MPJPE 57.6 mm e PAJ 11.0 mm) permettono di capirlo:

| AUC calcolata su… | Valore atteso con gli errori della Baseline |
|---|---|
| errori dopo Procrustes (circa 11 mm) | circa 0.78 |
| errori root-relative (circa 21 mm) | circa 0.59 |
| errori assoluti nella camera (circa 58 mm) | circa 0.2 |

Solo la terza è compatibile con 0.11 (AUCJ) e 0.17 (AUCV). Usare la stessa definizione rende i nostri numeri confrontabili con quelli della traccia. Va scritto nel report.

### Due AUC: quella della traccia (in tabella) e quella del paper (solo nel testo)
**Cos'è l'AUC.** Per ogni soglia t da 0 a 50 mm si conta la percentuale di giunti (o vertici) con errore ≤ t: è la curva PCK. L'AUC è l'area sotto questa curva, divisa per 50: vale 1 se tutti i punti hanno errore 0 e vale 0 se tutti sbagliano di più di 50 mm.

**Il punto è su quale errore si calcola:**

| | AUCJ / AUCV (**traccia**, colonne della Tabella 1) | AUCJ_PA / AUCV_PA (**paper di HaMeR**, extra) |
|---|---|---|
| Errore usato | quello nella camera, **senza allineamento** (lo stesso di MPJPE / MPVPE) | quello **dopo l'allineamento di Procrustes** (lo stesso di PAJ / PAV) |
| Cosa giudica | forma **e** posizione della mano | **solo la forma** (posizione, rotazione e scala tolte) |
| Esempio: mano perfetta ma 4 cm troppo lontana | ogni punto sbaglia di 40 mm → AUC 0.21 | errore 0 → AUC 1 |
| Da dove viene | valori della riga Baseline della traccia (vedi sopra) | protocolli FreiHAND / HO3D usati nel paper di HaMeR (Ref9, sez. 5.1, Tabelle 1 e 2), dove l'AUC sta insieme alle PA-MPJPE |

**Cosa si mette dove:**
- nella **Tabella 1** vanno solo le 8 colonne della traccia, con l'AUC senza allineamento. La seconda riga (HaMeR allenato, Coppia 2) va calcolata nello stesso modo;
- `AUCJ_PA` / `AUCV_PA` non sono colonne della tabella: servono solo per una frase nel report, per spiegare perché le nostre AUC sono più basse di quelle pubblicate da HaMeR. È solo una differenza di definizione, non un risultato peggiore.

`evaluate_hand_metrics` restituisce entrambe; la cella 3.3 stampa la riga della tabella e, separate, le AUC "come il paper". Un test controlla l'esempio della mano spostata di 4 cm: AUC della tabella 0.21, AUC del paper circa 1.

### Verifica
30 test passati e 8 saltati (quelli che richiedono il dataset vero o il modello). I test usano dati sintetici con risultato noto: traslazione nota → RRJ = RRV = 0; scala + rotazione + traslazione → PAJ = PAV = 0; frame non visibili ignorati; AUC calcolata sui singoli giunti.

### Cosa manca alla Coppia 1
L'integrazione di HaMeR ufficiale e la prima riga della Tabella 1: vedi blocco 9.

---

## 9. Parte 2 · Coppia 1: HaMeR pre-addestrato, prima riga della Tabella 1

**Riferimento alla traccia:** *"initial experiments focus on using the pre-trained HaMeR model directly to predict hand poses on the new dataset and evaluate the corresponding 3D hand position metrics"*, prima riga della Tabella 1 ("HaMeR-pretrained").

### Cosa è stato fatto
| File | Contenuto |
|---|---|
| `scripts/setup_hamer.py` (nuovo) | Installa il **codice ufficiale** di HaMeR (github.com/geopavlakos/hamer) e solo le librerie che servono al modello (niente detector, niente demo). Scarica i **pesi ufficiali** (`hamer_demo_data.tar.gz`, 6 GB) **una sola volta** nel proprio Drive (`checkpoints/hamer_pretrained`) e li estrae a ogni sessione. Crea una copia di `MANO_RIGHT.pkl` leggibile senza chumpy (stessa tecnica della Parte 1) |
| `src/models/hamer/official.py` (nuovo) | `PretrainedHaMeR`: prende il batch del Dataset e restituisce il dizionario del contratto (giunti, vertici, giunti 2D, traslazione, parametri MANO), nel sistema camera di DexYCB e in mm |
| `configs/config.yaml` | Sezione `hamer`: dove mettere codice e pesi, URL ufficiali |
| `main.ipynb`, celle 3.1–3.3 | 3.1 installazione e caricamento del modello; 3.2 **split di test**; 3.3 valutazione con `evaluate_hand_metrics`, stampa della riga e salvataggio in `outputs/table1_hamer_pretrained.json` |
| `tests/test_hamer_official.py` (nuovo) | Test delle conversioni (camera, specchiamento), senza bisogno dei pesi |

### Le tre "traduzioni" tra HaMeR e DexYCB
1. **Ingresso:** il ritaglio 256×256 del Dataset (blocco 7), con la stessa normalizzazione di HaMeR (ImageNet). HaMeR tiene da solo le 192 colonne centrali (256×192).
2. **Mani sinistre** (metà del dataset): HaMeR ricostruisce solo mani destre. Il ritaglio della sinistra viene specchiato prima della rete, e il risultato viene ri-specchiato: x → −x per punti e vertici, M·R·M per le rotazioni (M = specchio sull'asse x). È lo stesso procedimento della demo ufficiale.
3. **Camera:** HaMeR dice dov'è la mano rispetto al ritaglio, con una telecamera fittizia (focale 5000 pixel per un ritaglio di 256). `crop_cam_to_camera` porta la mano nella camera vera di DexYCB: profondità `tz = 2·fx / (b·s)` (b = lato del ritaglio in pixel, s = scala predetta), poi spostamento del centro del ritaglio nella sua posizione nell'immagine. È la formula `cam_crop_to_full` della demo ufficiale, ma con i parametri veri K invece di una focale approssimata.

**Giunti:** si usano i 21 giunti che HaMeR restituisce, nello stesso ordine di DexYCB. Le punte delle dita di HaMeR sono vertici MANO leggermente diversi da quelli di DexYCB (744/320/443/554/671 invece di 745/317/444/556/673). Nella prova su 8 immagini la PAJ era 3.2 mm con i giunti di HaMeR e 4.1 mm ricalcolandoli con le punte di DexYCB: abbiamo tenuto l'uscita originale del modello.

### Verifica
- **Test**: 34 passati (metriche, conversioni, Dataset). Sulle conversioni:
  - la mano messa nella camera vera cade sullo stesso pixel e ha la stessa grandezza che ha nel ritaglio di HaMeR (differenza verticale massima 0.01 pixel, dovuta a fx ≠ fy dello 0.05%);
  - lo specchiamento di punti e rotazioni è coerente, le rotazioni restano rotazioni, e specchiare due volte riporta all'originale.
- **Prova sui dati veri** (8 immagini del test, 4 mani destre e 4 sinistre, figura `outputs/hamer_spike.png`): i giunti predetti cadono sulla mano. Mani sinistre e destre hanno errori simili (MPJPE 63 e 56 mm, PAJ 4.3 e 4.0 mm): se lo specchiamento fosse sbagliato, le sinistre avrebbero errori enormi.
- **Posa media MANO:** HaMeR (smplx, `MANOLayer` con matrici di rotazione) usa le rotazioni complete, senza aggiungere la posa media. È lo stesso formato di `mano_rotmat` del Dataset (blocco 7): la Coppia 2 può confrontarli direttamente nella loss.

### Risultato: prima riga della Tabella 1
Split di test (10 sequenze, 5.824 frame): **5.301 valutati**, **523 esclusi** (9.0%) perché la mano non è visibile (`hand_visible`). Valori in mm, AUC tra 0 e 1. Tempo: circa 9 minuti su una T4.

| Model | MPVPE | RRV | PAV | AUCV | MPJPE | RRJ | PAJ | AUCJ |
|---|---|---|---|---|---|---|---|---|
| HaMeR-pretrained | 38.39 | 5.48 | 3.48 | 0.373 | 38.49 | 5.65 | 3.53 | 0.372 |

Fuori dalla tabella, l'AUC calcolata come nel paper di HaMeR (errori dopo l'allineamento, blocco 8) vale **AUCJ_PA = 0.929** e **AUCV_PA = 0.930**: è questo il numero da confrontare con le AUC pubblicate nel paper.

### Come leggere i numeri (per il report)
- **La forma della mano è quasi perfetta** (PAJ/PAV circa 3.5 mm, RRJ/RRV circa 5.5 mm). **L'errore viene quasi tutto dalla posizione assoluta** (MPJPE/MPVPE circa 38 mm), cioè dalla **profondità**: da una sola immagine la distanza della mano dalla camera è ambigua. Per questo le AUC della tabella, calcolate sugli errori assoluti, sono basse (circa 0.37), mentre con la definizione del paper, che guarda solo la forma, salgono a circa 0.93.
- **Attenzione nel confronto: HaMeR è stato allenato anche su DexYCB.** Il paper (sezione 3.5, "Training data") cita esplicitamente DexYCB tra i 10 dataset di allenamento, e il codice ufficiale lo usa (`DEX-TRAIN`, circa 407.000 esempi). Il modello "pre-addestrato" quindi non vede DexYCB per la prima volta, e alcune immagini del nostro test potrebbero essere state viste durante il suo allenamento. Va scritto nel report, perché spiega gli errori di forma molto bassi e va tenuto presente nel confronto con la seconda riga (HaMeR allenato da noi, Coppia 2).
- Rispetto alla riga Baseline della Tabella 2 della traccia (MPJPE 57.6, PAJ 11.0), HaMeR pre-addestrato è migliore sulla mano. La traccia non descrive la Baseline; presumibilmente è un modello come quello della Parte 3 (backbone congelato e teste MLP), quindi più semplice di HaMeR completo.

### Da sapere per chi usa il modello
- La prima volta `setup_hamer.py` scarica 6 GB nel proprio Drive (circa 1 minuto su Colab); poi solo estrazione.
- `setup_hamer.py` legge il file **originale** `MANO_RIGHT.pkl` in `HOI_Project/mano` (non la copia `MANO_RIGHT_clean.pkl` della Parte 1, che ha le chiavi rinominate: smplx vuole quelle originali). Chi ha fatto la Parte 1 lo ha già; se manca, lo script si ferma con un messaggio che dice cosa caricare.
- `PretrainedHaMeR` non blocca i gradienti: la Coppia 2 può usarlo come punto di partenza per il fine-tuning (`model.hamer` è il modello ufficiale).
- **Per il fine-tuning (Coppia 2):** dentro `model.hamer`, oltre alla rete, c'è anche il **discriminatore** di HaMeR (`model.hamer.discriminator`), che serve solo per la loss avversaria con cui gli autori allenavano su immagini con annotazioni solo 2D. Per allenare su DexYCB conviene passare all'ottimizzatore solo `model.hamer.backbone` e `model.hamer.mano_head`, come fa il codice ufficiale per la rete (`get_parameters()` in `hamer/models/hamer.py`).
- Nella cella 3.3 gli errori sono stampati con 2 decimali e le AUC con 3; il file `outputs/table1_hamer_pretrained.json` contiene i valori completi.
- Il vecchio segnaposto `src/models/hamer/model.py` (`HaMeR`) resta, perché lo usa ancora lo scheletro del modello HOI della Parte 3.

---

## 10. Parte 2 · Coppia 2: fine-tuning di HaMeR, revisione e correzioni

**Riferimento alla traccia:** *"A second round of experiments consist of training HaMeR architecture using DexYCB dataset"*, seconda riga della Tabella 1 ("HaMeR").

### Da dove parte
La Coppia 2 (branch `task2-finetuning`) ha scritto loss, Trainer e celle 4.1–4.2 sopra il lavoro della Coppia 1: modello `PretrainedHaMeR`, filtro `hand_visible`, rotazioni confrontate con `mano_rotmat`, giunti 2D normalizzati con il ritaglio, scelta del checkpoint sul validation, valutazione finale con `evaluate_hand_metrics`. Questa impostazione è corretta ed è rimasta. Nella revisione sono emersi quattro problemi, corretti come segue; in più il branch è stato allineato a `main`.

### Correzioni
| Problema | Prima | Dopo | Fonte |
|---|---|---|---|
| **Loss sbilanciata** | MSE in mm² con tutti i pesi a 1: il termine sulla posizione assoluta valeva circa 480 (38 mm²), gli altri tra 0.001 e 10, quindi decideva quasi tutto il gradiente | Loss del paper: **L1** sui giunti 3D **root-relative** in metri e sui giunti 2D normalizzati con il ritaglio, **MSE** su rotazioni MANO e betas, con i **pesi ufficiali** (0.05, 0.01, 0.001, 0.001, 0.0005). Tolto il termine che spingeva le betas verso 0 (contrario alle betas vere). Posizione 3D assoluta disponibile come opzione, peso 0 | paper Ref9 sez. 3.4 eq. 1–2; codice ufficiale `losses.py`, `hamer_vit_transformer.yaml` |
| **Cosa si allena e learning rate** | tutti i parametri (anche il discriminatore), lr 1e-4 | solo **backbone ViT + MANO head** (`prepare_for_finetuning`), **lr 1e-5**, weight decay 1e-4 | `HAMER.get_parameters()` e config ufficiali |
| **Scheduler** | warmup (5 epoche) e coseno aggiornati per epoca: con 2–3 epoche il warmup non finiva | warmup di **500 passi**, poi coseno fino a 0, aggiornati **a ogni passo** dell'ottimizzatore; stato salvato e ripreso | — |
| **Fattibilità su T4** | 50 epoche, batch 32, checkpoint completi da ~8 GB | **2 epoche**, **batch 8** (come HaMeR), **gradient checkpointing** del ViT; checkpoint con **solo i pesi allenati** (`best.pth`, `last.pth` per riprendere dopo una disconnessione); opzioni `freeze_backbone_blocks` e `train_frame_stride` se servono | — |

Altri dettagli: con gradient accumulation la loss è divisa per il numero di passi accumulati; il miglior valore di validazione è salvato nel checkpoint; le AUC sono stampate con 3 decimali; le celle 4.1–4.2 sono riscritte nel formato del resto del notebook.

### Perché L1 sui giunti e MSE sui parametri
È esattamente la formulazione del paper di HaMeR (Eq. 1: `||θ − θ*||² + ||β − β*||² + ||X − X*||₁`; Eq. 2: `||x − x*||₁`). L'L1 sui giunti è meno sensibile ai pochi frame con errori molto grandi (mani al bordo o molto occluse), che con l'MSE dominerebbero l'allenamento. Ogni termine è sommato sulle coordinate e mediato sui campioni visibili; il codice ufficiale somma anche sul batch, il che cambia solo la scala complessiva della loss e non le proporzioni tra i termini.

### File
`src/models/losses.py` (`HaMeRLoss`), `src/training/trainer.py`, `src/models/hamer/official.py` (`prepare_for_finetuning`), `configs/config.yaml` (`train.hamer`), `main.ipynb` (sezione 4), `tests/test_losses.py`, `tests/test_trainer.py` (54 test passati in totale).

### Prova breve su Colab (13/12/2026) e correzione trovata
Prima prova (40 batch per epoca, 2 epoche, T4): la loss 2D risultava `inf` e il modello non cambiava (val MPJPE identico prima e dopo). Causa: con la mixed precision la proiezione `K @ X` (millimetri × focale, circa 600.000) veniva calcolata in float16, il cui massimo è 65.504, quindi `joints_2d` diventava `inf` e il GradScaler saltava ogni passo. Correzione in `official.py`: la conversione dall'output di HaMeR alla camera DexYCB (`_to_dexycb`) gira sempre in float32, anche dentro autocast. La valutazione della Tabella 1 (senza autocast) non era toccata.
Altre due correzioni: con `freeze_backbone_blocks > 0` e gradient checkpointing i blocchi allenati non ricevevano gradiente (checkpoint "reentrant" del ViT ufficiale), sistemato con un hook su `patch_embed`; nuova opzione `log_every` per stampare loss, lr e secondi per batch ogni N batch.
Seconda prova: training funzionante (loss da 0,031 a 0,025 in 80 passi), picco memoria GPU 12,9 GB su 15, circa 1,3 s per batch (un'epoca completa circa 2-2,5 ore), `best.pth` 2,7 GB e `last.pth` 8 GB. La cella 4.1 ora libera dalla GPU il modello della cella 3.1 prima di crearne uno nuovo: due ViT-H insieme non ci starebbero.
Terza prova (800 batch in 4 mini-epoche, warmup vero di 500 passi, validazione su 800 frame casuali di val): MPJPE di validazione 42,4 (pre-addestrato) → 59,4 → 113,1 → 59,6 → **41,3** (AUCJ 0,360 → 0,390). Con lr vicino al massimo (1e-5) la posizione assoluta della mano oscilla molto (RRJ e PAJ cambiano poco), quando lr scende verso 0 il modello si assesta e supera il pre-addestrato. Quindi l'allenamento funziona e lo schedule con discesa a coseno fino a 0 è necessario; il checkpoint da usare è quello di fine allenamento/validazione migliore.
**Validazione più frequente, ripresa a metà epoca, curve su W&B (13/12/2026).** Con sole 2 validazioni (a fine epoca) la scelta del modello era fragile, visto quanto oscilla l'errore, e una disconnessione a metà epoca faceva perdere fino a 2,5 ore. Ora:
- `val_every_steps: 2000`: validazione ogni 2000 passi (circa 45 minuti) e a fine epoca; `best.pth` è il modello con MPJPE di validazione più basso fra tutti i controlli (stessa idea dell'early stopping: si tiene il migliore sulla validazione, non l'ultimo); il test resta usato una volta sola alla fine;
- `last.pth` è salvato a ogni validazione con epoca, batch fatti e passo: dopo una disconnessione si riprende da lì anche a metà epoca; l'ordine dei batch di ogni epoca dipende solo da `seed + epoca`, quindi i batch già fatti vengono saltati e non ripetuti;
- curve su Weights & Biases (come nei Lab 3 e 5): termini della loss di training, learning rate e metriche di validazione rispetto al passo; il run W&B riprende lo stesso id dopo una disconnessione (`wandb_run_id.txt` accanto ai checkpoint). Le curve train/val servono nel report anche per mostrare che non c'è overfitting.
- W&B del gruppo: team `gaffo-politecnico-di-torino` (`wandb.entity` nel config), progetto `hoi-dexycb`. Ognuno usa la propria chiave API (Secrets di Colab, `WANDB_API_KEY`), mai quella di un altro; i run di tutti finiscono nello stesso progetto del team.

Nota per il report: lo split s0 ufficiale di DexYCB mette nel training le sequenze con indice i % 5 != 4, per tutti i soggetti; HaMeR è allenato anche su DexYCB, quindi gran parte delle nostre sequenze di subject-01 (anche di val/test) è già stata vista dal modello pre-addestrato.

### Da fare
Una **prova breve su Colab** (pochi batch con `max_train_batches`) per misurare memoria GPU, tempo per batch e dimensione dei checkpoint; in base ai numeri si fissano `epochs`, `train_frame_stride` ed eventualmente `freeze_backbone_blocks`, poi l'allenamento vero e la seconda riga della Tabella 1.

## 11. Split con test mai visto da HaMeR e crop jitter (indicazioni della TA)

**Riferimento:** traccia, "Dataset Splitting 80/10/10" e "Data Augmentation"; risposte della TA (Stephany Ortuño) sul canale Discord `1_hand_object_interaction` del 9/12 e 10/12/2026.

### Split: val e test solo con video mai visti da HaMeR
**Problema.** HaMeR pre-addestrato è allenato sullo split ufficiale *s0* di DexYCB, che per ogni soggetto usa i video con indice `i % 5 != 4` (nomi ordinati): le prime 4 delle 5 prove di ciascuno dei 20 oggetti. Il nostro split casuale metteva in test anche video già visti da HaMeR, quindi la riga "HaMeR-pretrained" era ottimistica (errore relativo al polso di circa 5 mm, troppo basso per DexYCB).
**Cosa ha detto la TA.** Split per video (ok); va bene se alcuni oggetti non sono nel test; "it would be better if you can find a way to select the test set taking into account that" (che HaMeR ha visto le prime 4 prove).
**Cosa abbiamo fatto** (`src/data/splits.py`, `config.data.split_strategy: hamer_unseen`): i 20 video "quinta prova" (mai visti) vanno 10 in test e 10 in validazione (scelti a caso con `seed` 42); gli 80 visti vanno in training. Resta 80/10/10 per video. Lo split salvato in `dataset/splits/` ha accanto `strategy.txt`: uno split fatto con l'altra strategia non viene riusato. La cella 2.5 controlla sui dati veri che ogni 5 video consecutivi siano lo stesso oggetto (condizione della regola) e stampa gli oggetti di val e test. `split_strategy: random` ridà il vecchio split.
**Conseguenza.** La prima riga della Tabella 1 (HaMeR-pretrained) va ricalcolata sul nuovo test (celle 3.1-3.3), e anche la validazione del fine-tuning è ora su video mai visti: la scelta del modello non è più falsata dal fatto che HaMeR li conosceva.

### Verifica su Colab e nuova prima riga della Tabella 1 (16/12/2026, `main` = `fee8e31`)
Cella 2.5: ogni 5 video consecutivi sono lo stesso oggetto (regola corretta); train 80 / val 10 / test 10 video, val e test tutti mai visti da HaMeR. Oggetti del test: banana, bowl, foam_brick, gelatin_box, master_chef_can, pitcher_base, power_drill, pudding_box, tomato_soup_can, wood_block (gli altri 10 in validazione).
HaMeR pre-addestrato sul nuovo test (5792 frame, 5274 valutati, 518 esclusi perché la mano non è visibile), AUC dopo Procrustes:

| Modello | MPVPE | RRV | PAV | AUCV | MPJPE | RRJ | PAJ | AUCJ |
|---|---|---|---|---|---|---|---|---|
| HaMeR-pretrained | 45.58 | 5.61 | 3.29 | 0.934 | 45.70 | 5.83 | 3.38 | 0.932 |

(Extra, AUC senza allineamento: AUCJ_CAM 0.329, AUCV_CAM 0.330.) Rispetto allo split vecchio (MPJPE 38.49) l'errore assoluto è più alto; la forma (RRJ, PAJ) resta simile.

### Data augmentation: crop jitter
La TA (10/12) consiglia, visto che escludiamo i frame con la mano fuori immagine, "extra data augmentation methods (more than GaussianBlur and ColorJitter)". Aggiunto `crop_jitter` (solo training, `src/data/crop.py` `jitter_crop_box`): il ritaglio della mano viene ingrandito/rimpicciolito fino a ±30% e spostato fino a ±2% del lato, gli stessi valori dell'allenamento ufficiale di HaMeR (SCALE_FACTOR 0.3, TRANS_FACTOR 0.02). Le etichette non vanno modificate: giunti, vertici e camera restano in coordinate dell'immagine intera/camera e `crop_box` contiene il ritaglio effettivo, quindi loss e conversione alla camera restano coerenti. Niente rotazione (HaMeR la usa, ma la nostra conversione crop → camera assume un ritaglio non ruotato).

### AUC dopo l'allineamento di Procrustes (ricevimento della TA, 16/12/2026)
Note della TA dopo il ricevimento: *"The AUCJ and the AUCV should be calculated after the Procrustes alignment."* Quindi le colonne **AUCJ** e **AUCV** delle Tabelle 1 e 2 sono ora calcolate sugli errori di ogni giunto/vertice **dopo** l'allineamento di Procrustes (gli stessi errori di PAJ/PAV), come nel paper di HaMeR. Questo **sostituisce** la scelta delle sezioni 8-9 (AUC sugli errori senza allineamento). Gli AUC senza allineamento restano solo come informazione extra con i nomi `AUCJ_CAM` / `AUCV_CAM` (non sono colonne della tabella). Modificati `src/utils/metrics.py`, i test e le stampe delle celle 3.3 e 4.2.
Seconda nota della TA, per la **Parte 3**: *"About the penetration depth, it should be calculated using the maximum depth"* (la metrica PD della Tabella 2 = profondità massima di compenetrazione mano-oggetto). Da usare quando implementeremo le metriche dell'oggetto.

### Altre risposte della TA già rispettate
Active object con distanza 3D tra mesh e soglia di qualche mm (2-5 mm): usiamo 5 mm. Niente cluster PoliTo: Colab.

### File
`src/data/splits.py`, `src/data/crop.py`, `src/data/dataset.py`, `configs/config.yaml`, `main.ipynb` (cella 2.5, nota della sezione 3), `tests/test_splits.py` (nuovo), `tests/test_dataset.py`.

## 12. Due versioni di "HaMeR" allenato: fine-tuning e da zero

**Riferimento alla traccia:** *"A second round of experiments consist of training HaMeR architecture using DexYCB dataset"* e *"discuss what could be the main advantages of the pretrained or the full-trained version of the model"*.

**Perché due versioni.** La traccia non dice se la riga "HaMeR" va ottenuta partendo dai pesi pre-addestrati (fine-tuning) o allenando l'architettura solo su DexYCB ("full-trained"). Per coprire entrambe le letture, e per rispondere meglio alla domanda della discussione, il notebook permette tutti e due gli esperimenti con lo stesso codice (stessa loss, stessi dati, stesso split, stessa validazione); si sceglie con `EXPERIMENT` nella cella 4.1. Domanda inviata anche alla TA.
- `"finetune"` (`train.hamer`, `init: pretrained`): parte dai pesi ufficiali di HaMeR, lr 1e-5 come nel codice ufficiale.
- `"scratch"` (`train.hamer_scratch`, unito sopra `train.hamer`): stessa architettura (ViT-H + testa MANO) con pesi casuali (inizializzazione standard del ViT, normale troncata std 0.02); lr 1e-4 con warmup 1000 passi, **scelta nostra** (l'lr 1e-5 ufficiale è pensato partendo da un backbone ViTPose pre-addestrato e per circa un milione di passi: da pesi casuali in poche migliaia di passi non imparerebbe quasi nulla).
Cartelle di checkpoint e run W&B separati (`hamer_finetuned`, `hamer_scratch`), quindi i due allenamenti possono girare insieme su due account Colab diversi. Il risultato sul test viene salvato in `outputs/table1_<checkpoint_subdir>.json`.

**Cosa ci aspettiamo (da verificare).** Da zero, con 80 video di una sola persona e poche ore di GPU, il modello sarà molto peggiore del pre-addestrato: è proprio il "vantaggio del pre-addestrato" che la traccia chiede di discutere (dati di pre-allenamento enormi e vari contro 80 video).

**File:** `src/models/hamer/official.py` (`PretrainedHaMeR(config, pretrained=...)`), `configs/config.yaml`, `main.ipynb` (sezione 4).

### Risultato del fine-tuning (17/12/2026, run W&B `hamer_finetuned`)
2 epoche (11.636 passi, circa 4,4 ore su T4), lr 1e-5 con warmup + coseno, validazione ogni 2000 passi. Modello scelto sulla validazione: l'ultimo (passo 11.636, val MPJPE 24,63 mm). Test usato una sola volta, stessi 5274 frame della prima riga.

| Modello | MPVPE | RRV | PAV | AUCV | MPJPE | RRJ | PAJ | AUCJ |
|---|---|---|---|---|---|---|---|---|
| HaMeR-pretrained | 45.58 | 5.61 | 3.29 | 0.934 | 45.70 | 5.83 | 3.38 | 0.932 |
| HaMeR (fine-tuned) | 19.14 | 6.63 | 3.41 | 0.932 | 19.25 | 6.85 | 3.50 | 0.930 |

(Extra, AUC senza allineamento: 0,329 → 0,631.)

**Lettura.** Il fine-tuning più che dimezza l'errore assoluto (MPJPE da 45,7 a 19,3 mm): il modello impara la posizione e la profondità della mano nelle camere di DexYCB e con il nostro ritaglio. La forma della mano invece peggiora un poco (RRJ +1,0 mm, PAJ +0,1 mm, AUC dopo Procrustes da 0,932 a 0,930): HaMeR pre-addestrato ha imparato la forma da moltissimi dataset diversi, mentre 80 video di una sola persona la spostano leggermente verso quei dati.
**Overfitting.** Non visibile: la loss di training scende (0,024 → 0,0135) e anche la validazione migliora fino alla fine (val MPJPE 133 → 64 → 54 → 50 → 26 → 27 → 25; val RRJ 9,8 → 8,4); il modello migliore è l'ultimo. Le prime validazioni sono alte perché, con lr al massimo, la posizione assoluta oscilla (come nelle prove del 13/12), poi si stabilizza quando lr scende.

---

## Glossario (per il report in inglese)
| Italiano | English |
|---|---|
| giunti della mano | hand joints / keypoints |
| mesh della mano | hand mesh |
| modello parametrico | parametric model |
| posa 6D | 6D pose (rotation + translation) |
| oggetto attivo | active object |
| distanza punto-superficie | point-to-surface distance |
| proiezione con la camera | projection with camera intrinsics |
| sistema di riferimento della camera | camera frame / camera coordinates |
| soglia | threshold |
