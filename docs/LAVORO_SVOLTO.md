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
| `depth` | (480, 640) | profondità (in mm, da confermare sui dati veri) |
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

**Verifica:** su un frame reale i 21 giunti ricostruiti coincidono con `joints_3d` con un errore medio di **0,7 mm**, dovuto solo all'arrotondamento. Nel notebook (2B.2) lo stesso controllo si fa su 300 immagini a caso.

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
- Da confermare sui dati veri: l'unità della profondità, come DexYCB segna una mano non annotata (penso con `-1`), i nomi dei file delle mesh in `models/`, e se ci sono sequenze con la mano sinistra (2B.2 lo stampa).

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
Quanti frame hanno almeno un oggetto senza posa, e che li gestiamo escludendo quell'oggetto dalla ricerca dell'active object. `frames_measured` e `frames_with_hand` della cella 2B.6 danno i numeri.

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
