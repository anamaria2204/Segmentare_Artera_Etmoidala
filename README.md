# Segmentare_Artera_Etmoidala
# Segmentarea imagistica medicala cu DynUnet - MONAI

## 1. Setul de Date

### 1.1 Descrierea Setului de Date
**Sursa datelor:**  
Datele provin de la medicii cu care colaborăm.

**Modul de colectare:**  
Imagini CT de la pacienți, colectate în scopuri educaționale și de cercetare.

---

## 2. Algoritmul AI Ales

### 2.1 Descrierea Algoritmului

Deși inițial s-a testat **SegResNet**, pentru ultimele experimente s-a trecut la **DynUNet** (Dynamic U-Net).
Aceasta este o arhitectură inspirată direct din nnU-Net, adaptată pentru segmentarea medicală volumetrică

**Motivul alegerii:**
 - **Deep Supervision:** Permite calcularea pierderii (loss) la multiple niveluri de rezoluție ale rețelei, forțând modelul să învețe trăsături relevante atât locale (detalii fine ale arterei), cât și globale (contextul sinusurilor).
 - **Adaptabilitate:** Este superioară SegResNet pentru structuri de finețe sub-milimetrică cum este artera etmoidală.
  
**Librării folosite:**
 - `MONAI` – framework specializat pentru imagistica medicală
 - `PyTorch` – pentru implementarea rețelei neuronale
 - `SimpleITK` – pentru citirea și procesarea imaginilor în formate `.nii` și `.dcm`

---

## 3. Explorarea și Analiza Datelor (EDA)
### 3.1 Provocări Identificate

**Dezechilibru Extrem:** Artera etmoidală ocupă o porțiune volumetrică extrem de redusă (<0.1% din voxeli), restul fiind fundal.
**Inconsistență:** Imaginile provin de la aparate diferite, necesitând re-eșantionare la o rezoluție izotropică (ex: 0.7mm sau 1.5mm).

### 3.2 Pre-procesare (Evoluție)
**Windowing (Normalizare Intensitate):**
 - **Inițial:** [-150, 600] HU. S-a observat că tăia informația osoasă densă.
 - **Final:** [-100, 1000] HU. Această extindere permite modelului să distingă textura osului adiacent arterei, 
oferind un context anatomic superior.
 - **Crop:** S-a utilizat CropForegroundd pentru a elimina voxelii de aer inutili din jurul capulu

## 4. Metodologia Experimentală și Rezultate

### 🧪 Experiment 1 – Transfer Learning cu SegResNet (Pre-antrenat pe Spleen CT) 
Corespunde notebook-ului (Segmentarea_arterei_etomidale(2) )
#### 1.1. Context și Strategie
Acest experiment abordează problema segmentării pe un set de date redus (20 de pacienți) utilizând **Transfer Learning**.
S-a folosit modelul **SegResNet**, pre-antrenat pe setul de date *Spleen CT Segmentation* (MONAI Bundle), pentru a beneficia de trăsăturile spațiale 3D învățate anterior pe imagini CT, adaptând stratul final de clasificare pentru artera etmoidală.

#### 1.2. Procesarea Datelor și Pipeline

**A. Pipeline de Conversie Automatizat (DICOM la NIfTI)**
Deoarece datele brute erau în format DICOM, s-a implementat un script de pre-procesare:
- **Conversie:** Utilizare `dcm2niix` pentru generarea volumelor `.nii.gz`.
- **Selecție:** Algoritmul selectează automat seria cu cel mai mare număr de felii pe axa Z pentru a asigura integritatea volumului.
- **Aliniere Măști:** Măștile originale (`.nrrd`) au fost aliniate spațial cu noile volume NIfTI folosind `SimpleITK` și interpolare *Nearest Neighbor*.

**B. Pre-procesare MONAI**
- **Resampling:** Datele au fost re-eșantionate la o rezoluție de `(1.5, 1.5, 2.0)` mm.
- **Intensitate:** Scalare (`ScaleIntensityRanged`) între -200 și 400 HU (fereastră osoasă/vasculară).
- **Crop:** S-a utilizat `CropForegroundd` pentru eliminarea aerului, urmat de `RandCropByPosNegLabeld` pentru extragerea patch-urilor de antrenament.

#### 1.3. Împărțirea Setului de Date (20 date)
- **Train set:** 80% (16 pacienți)
- **Validation set:** 20% (4 pacienți)

#### 1.4. Metrici Folosite
- **Dice Coefficient**
- **Loss Function:** `DiceCELoss` (Combinație între Dice Loss și Cross Entropy, cu activare Softmax).

#### 1.5. Hiperparametri Utilizați

| Parametru | Valoare | Observații |
|:---|:---|:---|
| **Model** | SegResNet | Pre-trained (MONAI Spleen Bundle v0.4.6) |
| **Transfer Learning** | Strat Final | Înlocuire `Conv3d` final pentru 2 clase |
| **Batch size** | 1 | Patch-based training |
| **Patch Size** | `[96, 96, 96]` | Dimensiune volumetrică mare |
| **Learning rate** | `1e-4` | Rată mică pentru fine-tuning |
| **Epochs** | 100 | Validare la fiecare 5 epoci |
| **Optimizer** | Adam | |
| **Sampling** | 12 patch-uri/volum | Raport Pos:Neg = 2:1 |

#### 1.6. Rezultate

| Metrică | Valoare | Epoca | Interpretare |
|:---|:---|:---|:---|
| **Best Dice Score** | **0.0217** | 90 | Performanță foarte slabă. |
| **Train Loss** | 0.5000 | 100 | Loss-ul a scăzut lent, dar modelul nu a generalizat. |

#### 1.7. Observații și Concluzii
- **Rezoluția Spațială:** Re-eșantionarea la `1.5mm` pe axele X/Y este probabil prea grosieră pentru artera etmoidală (care este o structură foarte fină), ducând la pierderea informației în timpul procesului de *resampling*.
- **Transfer Learning:** Deși loss-ul de antrenare a scăzut, modelul pre-antrenat pe splină (organ mare) are dificultăți în a se adapta la o structură vasculară subțire fără un set de date mai mare sau o rezoluție mai bună.
- **Limitare Date:** Setul de 20 de pacienți este insuficient pentru această arhitectură complexă.

### 🧪 Experiment 2 – SegResNet cu Rezoluție Fină și Generalized Dice Loss

#### 2.1. Context și Strategie
În acest experiment, s-a extins setul de date la **45 de pacienți** și s-a rafinat strategia de pre-procesare.
S-a păstrat arhitectura **SegResNet**, dar s-a pus accent pe o rezoluție spațială mai fină (`0.7mm` izotropic) pentru a capta detaliile arterei etmoidale, și s-a schimbat funcția de pierdere (Loss) pentru a gestiona mai bine dezechilibrul dintre fundal și arteră.

#### 2.2. Procesarea Datelor și Pipeline

**A. Organizarea Datelor (45 Pacienți)**
- **Set de Testare (Hold-out):** Primii 10 pacienți au fost izolați complet de procesul de antrenare înainte de orice procesare, fiind folosiți doar pentru evaluarea finală (`imagesTs`).
- **Set de Antrenare:** Restul de 35 de pacienți au fost utilizați pentru antrenarea efectivă.

**B. Pre-procesare MONAI**
- **Resampling:** S-a crescut rezoluția la `(0.7, 0.7, 0.7)` mm (față de 1.5mm în exp. anterior) pentru a păstra detaliile fine ale structurilor osoase și vasculare.
- **Intensitate:** `ScaleIntensityRanged` în intervalul `[-150, 600]` HU, specific pentru evidențierea contrastului osos și vascular.
- **Crop & Augmentare:** S-au extras patch-uri de `(96, 96, 96)` voxeli. S-a folosit o strategie de eșantionare concentrată exclusiv pe zonele pozitive: `num_samples=4` cu `pos=4, neg=0` (se antrenează doar pe zonele care conțin artera). S-a adăugat zgomot Gaussian și rotații random pentru robustețe.

#### 2.3. Împărțirea Setului de Date (45 date)
- **Train + Validation:** 35 pacienți (din care 80% antrenare, 20% validare internă).
- **Test Set:** 10 pacienți (date nevăzute de model).

#### 2.4. Metrici și Configurare
- **Loss Function:** `GeneralizedDiceLoss` (cu `include_background=False`). Această funcție penalizează erorile mai puțin sever pe clasele majoritare (fundal), ajutând modelul să se concentreze pe arteră.
- **Optimizer:** `AdamW` cu Weight Decay (`1e-5`) pentru regularizare.
- **Scheduler:** `CosineAnnealingLR` (scade rata de învățare progresiv de la 2e-4 la 0).

#### 2.5. Hiperparametri Utilizați

| Parametru | Valoare | Observații |
|:---|:---|:---|
| **Model** | SegResNet | Dropout 0.2, Init Filters 16 |
| **Batch size** | 2 | Permis de dimensiunea patch-ului (96³) |
| **Rezoluție (Spacing)** | `0.7, 0.7, 0.7` | Rezoluție fină pentru detalii mici |
| **Learning rate** | `2e-4` | Scheduler activat |
| **Epochs** | 100 | Validare la fiecare 5 epoci |
| **Sampling** | 4 patch-uri/volum | Doar patch-uri pozitive (cu arteră) |

#### 2.6. Rezultate Experimentale

Antrenamentul a arătat o îmbunătățire semnificativă și rapidă față de experimentele anterioare.

| Metrică | Valoare | Epoca | Interpretare |
|:---|:---|:---|:---|
| **Best Dice Score** | **0.1411** | 85 | O creștere majoră față de 0.02. Modelul localizează zona arterei. |
| **Train Loss** | 0.8539 | 100 | Convergență stabilă. |

#### 2.7. Validare Vizuală (Set de Test)
S-a rulat inferența pe cei 10 pacienți de test.
Vizualizarea rezultatelor (vezi imaginea de mai jos) arată că modelul a învățat să identifice regiunea anatomică corectă (Heatmap-ul roșu se suprapune cu zona arterei), deși segmentarea este încă difuză ("probabilistică") și nu un contur perfect definit.

![](Experiment2_MONAI.png)

### 🧪 Experiment 3 – Arhitectură Dinamică (DynUnet) și DiceCELoss

#### 3.1. Context și Strategie
Pentru a treia iterație, s-a schimbat arhitectura rețelei la **DynUnet** (Dynamic U-Net), o adaptare a U-Net-ului clasic utilizată frecvent în framework-ul nnU-Net pentru adaptabilitatea sa la diferite scări și rezoluții.
Obiectivul a fost captarea mai bună a contextului spațial prin kernel-uri și stride-uri personalizate, menținând în același timp o funcție de pierdere hibridă pentru precizie.

#### 3.2. Procesarea Datelor și Pipeline

**A. Organizarea Datelor (45 Pacienți)**
- **Set de Testare (Hold-out):** 10 pacienți păstrați separat pentru evaluare finală.
- **Set de Antrenare/Validare:** 35 de pacienți.

**B. Pre-procesare MONAI**
- **Intensitate:** `ScaleIntensityRanged` în intervalul `[-100, 400]` HU 
- **Crop & Augmentare:**
  - Patch size: `(96, 96, 96)` voxeli.
  - Sampling: `RandCropByPosNegLabeld` cu `num_samples=2` și un raport `pos=4, neg=1` (prioritizare puternică a zonelor cu arteră, dar păstrând și context negativ).
  - **Augmentare:** 
    - Rotații random (`RandRotate90d`).
    - Zoom aleatoriu (`RandZoomd`): factor de mărire între **0.9x și 1.3x**, cu o probabilitate de 50%.
    - Shiftări de intensitate (`RandShiftIntensityd`).

#### 3.3. Configurare Model (DynUnet)
S-a configurat o rețea **DynUnet** adâncă, cu 4 niveluri de profunzime, specifică pentru volume 3D:
- **Spatial Dims:** 3
- **Structură Kernel:** `[[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]` (kernel-uri cubice standard).
- **Strides (Downsampling):** `[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]` (primul strat păstrează rezoluția, următoarele fac downsampling).
- **Upsample Kernels:** `[[2, 2, 2], [2, 2, 2], [2, 2, 2]]` (pentru reconstrucție în decoder).
- **Filtre (Capacity):** `[32, 64, 128, 256]` – capacitate progresivă.

#### 3.4. Metrici și Configurare Antrenament
- **Loss Function:** `GeneralizedDiceLoss`.
  - Parametri: `to_onehot_y=True`, `softmax=True`, `include_background=False`.
  - *Motivație:* Această funcție este superioară Dice-ului standard în cazul segmentării unor obiecte foarte mici (cum este artera etmoidală), deoarece introduce o ponderare automată care compensează dezechilibrul masiv dintre fundal și țintă.
- **Optimizer:** `AdamW` cu rată de învățare `1e-3` și weight decay `1e-5`.

#### 3.5. Hiperparametri Utilizați

| Parametru | Valoare               | Observații |
|:---|:----------------------|:---|
| **Model** | DynUnet               | Arhitectură dinamică U-Net 3D |
| **Batch size** | 2                     | Patch-uri de 96³ |
| **Input Channels** | 1                     | Imagine CT monocromă |
| **Output Channels** | 2                     | Fundal vs. Arteră |
| **Loss** | `GeneralizedDiceLoss` | Optimizată pentru clase mici/dezechilibrate |
| **Augmentare** | Zoom, Rotate, Shift   | Robustezza la variații geometrice |
| **Learning rate** | `1e-3`                | Scheduler Cosine Annealing |
| **Epochs** | 100                   | Validare la fiecare 5 epoci |

#### 3.6. Rezultate Experimentale

Combinația dintre arhitectura DynUnet și GeneralizedDiceLoss a dus la cele mai bune rezultate de până acum.

| Metrică | Valoare           | Epoca | Interpretare |
|:---|:------------------|:------|:---|
| **Best Dice Score** | **0.6098**        | 90    | Cel mai bun scor de validare obținut în serie. |
| **Train Loss** | Scădere constantă | 100   | Antrenament stabil. |

#### 3.7. Concluzii Parțiale și Validare Vizuală
Trecerea la **DynUnet** a adus un câștig de performanță (Dice 0.1650 vs 0.1411 în Exp. 2). Arhitectura U-Net cu conexiuni "skip" și downsampling controlat pare să fie mai potrivită pentru structura fină și alungită a arterei etmoidale decât SegResNet-ul standard.
Heatmap-ul de predicție (din setul de testare) indică o localizare corectă, dar volumul prezis este încă fragmentat.

![](Experiment3_MONAI.png)


### 🧪 Experiment 4 – Fine-Tuning cu DynUnet pe Rezoluție Nativă

#### 4.1. Context și Strategie
Acest experiment construiește pe baza rezultatelor din Experimentul 3. Strategia a fost de a lua modelul **DynUnet** deja antrenat (care a învățat trăsăturile generale ale arterei) și de a-l rafina (**Fine-Tuning**) pe un set de date suplimentar, nevăzut anterior de rețea.
O modificare majoră este eliminarea re-eșantionării (Resampling) din pipeline-ul de antrenare, forțând modelul să lucreze la **rezoluția nativă** a scanărilor CT pre-decupate (ROI Crops), pentru a nu pierde niciun detaliu spațial prin interpolare.

#### 4.2. Procesarea Datelor și Pipeline

**A. Sursa Datelor **
Datele de intrare au fost pre-procesate offline și încărcate sub forma unor volume decupate (ROI - Region of Interest), centrate aproximativ pe zona de interes. Aceasta elimină necesitatea unui crop global imprecis și oferă rețelei o zonă de căutare mai restrânsă.

**B. Organizarea Datelor pentru Fine-Tuning**
- **Model Pre-antrenat:** S-au încărcat greutățile (`best_metric_model.pth`) obținute pe pacienții 11-45.
- **Set Fine-Tuning:** 12 pacienți noi (46-57) folosiți exclusiv pentru această etapă.
- **Set Testare:** Aceiași 10 pacienți (1-10) folosiți constant pentru validare comparativă.

**C. Transformări MONAI (Actualizate)**
- **Spacing:** **Eliminat.** Se lucrează pe rezoluția fizică originală a pacientului.
- **Intensitate:** `ScaleIntensityRanged` extins la intervalul `[-100, 1000]` HU (fereastră osoasă largă), mapat la `[0, 1]`.
- **Crop & Pad:** `SpatialPadd` la `(96, 96, 96)` pentru a acomoda volumele mici, urmat de `RandCropByPosNegLabeld` (raport 1:1) pentru a extrage patch-uri de antrenament.
- **Augmentare:** `RandZoomd` (0.9 - 1.3), `RandRotate90d`, `RandShiftIntensityd`.

#### 4.3. Configurare Model și Antrenament
- **Model:** **DynUnet** (aceeași arhitectură ca în Exp 3).
- **Inițializare:** Greutăți încărcate din Experimentul 3.
- **Loss Function:** `DiceCELoss` (Dice + CrossEntropy).
- **Optimizer:** `AdamW` cu Learning Rate redus (`1e-4`) pentru a nu distruge trăsăturile deja învățate.
- **Scheduler:** `ReduceLROnPlateau` (scade LR dacă performanța stagnează timp de 5 epoci).
- **Epoci:** 150.

#### 4.4. Rezultate Experimentale

Procesul de Fine-Tuning a arătat o adaptare la noile date, cu o creștere a performanței medii pe setul de testare.

| Metrică | Valoare | Detalii |
|:---|:---|:---|
| **Mean Dice (Test)** | **0.1756** | O creștere față de 0.1650 (Exp 3). |
| **Max Dice** | **0.6724** | Pacientul 009 a fost segmentat cu o precizie remarcabilă. |
| **Variabilitate** | ± 0.2141 | Modelul este încă instabil: performează excelent pe unii pacienți (0.39, 0.67) și eșuează pe alții (0.00). |

#### 4.5. Analiză Vizuală și Concluzii
Evaluarea detaliată ("Diagnostic Predicție") arată că modelul este capabil de o încredere foarte mare (**probabilitate > 99%**) atunci când detectează artera.
- **Punct forte:** Pe cazurile reușite (ex. Pacient 009), segmentarea este foarte precisă, suprapunându-se bine cu structura anatomică.
- **Provocare:** Există încă cazuri de "Dice 0.00", sugerând că modelul uneori ratează complet ROI-ul pe scanările dificile sau atipice. Eliminarea resampling-ului a ajutat precizia locală, dar poate a redus capacitatea de generalizare pe scări anatomice diferite.

**Rezultat Vizual (Pacient Test):**

![](Experiment4_MONAI.png)

### 🧪 Experiment 5 – Implementarea Pipeline-ului Hibrid "Coarse-to-Fine" folosind MONAI DynUnet

---

#### 1. Introducere și Motivație Clinică

**Context Anatomic:**
Artera etmoidală (anterioară și posterioară) reprezintă un reper chirurgical critic în chirurgia endoscopică a sinusurilor (FESS). Lezarea accidentală a acesteia poate duce la retracția vasului în orbită, cauzând hematom retrobulbar și, în cazuri grave, orbire. Identificarea preoperatorie pe CT este dificilă din cauza diametrului redus ($0.5 - 1.5$ mm) și a traiectului intraosos parțial.

**Problema Machine Learning:**
Din perspectivă computațională, segmentarea arterei etmoidale este o problemă de **"Small Object Segmentation"** extremă. Într-un volum CT cranian standard ($512^3$ voxeli), artera ocupă o fracțiune neglijabilă ($<0.01\%$).
* **Consecință:** Funcțiile de pierdere standard (ex. Binary Cross Entropy) converg către un minim local trivial: prezicerea întregului volum ca "Fundal" (Background), obținând o acuratețe de 99.99%, dar un scor Dice de 0.00 pentru arteră.

**Soluția Propusă:**
S-a implementat o arhitectură în cascadă (**Coarse-to-Fine**) care reduce progresiv spațiul de căutare, permițând modelelor să se specializeze pe rezoluții diferite.

---

#### 2. Metodologia I: Etapa "Coarse" (Localizare Globală)

Scopul acestei etape nu este precizia milimetrică, ci **robustețea**. Modelul trebuie să identifice regiunea sinusurilor etmoidale indiferent de variabilitatea anatomică a pacientului.

##### 2.1. Pre-procesarea Datelor (Global Level)
Pentru a antrena un model pe volume integrale, uniformizarea datelor este critică.
* **Re-eșantionare Izotropică (Resampling):**
    * Volumele CT au rezoluții native variate (ex. $0.4 \times 0.4 \times 1.2$ mm).
    * S-a aplicat transformarea `Spacingd` pentru a aduce toți pacienții la **$0.7 \times 0.7 \times 0.7$ mm**. Aceasta asigură că filtrele convoluționale 3D învață trăsături spațiale consistente.
* **Normalizarea Intensității (Windowing):**
    * S-a utilizat `ScaleIntensityRanged` în intervalul **[-150, 600] HU**.
    * *Justificare:* Acest interval elimină aerul din sinusuri și osul cortical extrem de dens, păstrând detaliile mucoasei și ale osului subțire (lamina papyracea), care sunt esențiale pentru context.

##### 2.2. Arhitectura Rețelei: DynUnet
S-a ales **DynUnet** (Dynamic U-Net), o implementare MONAI a arhitecturii nnU-Net.
* **Deep Supervision:** Rețeaua calculează loss-ul nu doar la ieșirea finală, ci și la fiecare nivel al decodorului. Acest lucru forțează straturile adânci (bottleneck) să învețe reprezentări semantice puternice, vitale pentru localizarea globală.
* **Configurație Kernel/Stride:**
    * Kernel size: $[3, 3, 3]$ pe toate nivelurile.
    * Strides (Downsampling): `[[1,1,1], [2,2,2], [2,2,2], [2,2,2]]`. Primul nivel păstrează rezoluția pentru detalii, următoarele 3 reduc dimensiunea spațială de $8\times$ pentru a capta contextul global.
    * Filtre: `[16, 32, 64, 128]` - o capacitate redusă, suficientă pentru localizare ("Blob detection").

#### 2.3. Strategia de Antrenament Coarse
* **Generalized Dice Loss:**
    * Formulă: $L_{GDL} = 1 - \frac{2 \sum_c w_c \sum_i p_{ci} g_{ci}}{\sum_c w_c \sum_i (p_{ci} + g_{ci})}$, unde $w_c = 1 / (\sum_i g_{ci})^2$.
    * *Mecanism:* Ponderea $w_c$ penalizează masiv erorile pe clasa mică (artera), prevenind dominarea fundalului.
* **Augmentare:** `RandZoomd` (0.9-1.3x) a fost crucial pentru a simula dimensiuni diferite ale capului.

![](Coarse_Model.png)
![](Coarse_Model2.png)
---

### 3. Metodologia II: Etapa "Fine" (Segmentare de Precizie)

Această etapă primește ca input volume decupate (ROI - Region of Interest) de dimensiuni $96^3$ voxeli, centrate pe predicția etapei Coarse.

#### 3.1. Paradigma "Native Resolution"
O inovație majoră în Experimentul 4 și 5 a fost eliminarea completă a re-eșantionării.
* **Problema Interpolării:** La o rezoluție de 0.7mm, o arteră cu diametrul de 0.5mm este reprezentată prin "Partial Volume Effect" (un voxel gri). Orice interpolare suplimentară o șterge.
* **Soluția:** Antrenarea direct pe voxelii **nativi** ai scanerului (fără `Spacingd`). Aceasta păstrează frecvențele spațiale înalte (marginile ascuțite ale calciului).
* **Windowing Extins:** Intervalul a fost lărgit la **[-100, 1000] HU**. Limita superioară de 1000 HU permite rețelei să distingă densitatea calciului arterial de osul compact.

#### 3.2. Arhitectura "Heavy" DynUnet
Pentru etapa Fine, capacitatea rețelei a fost dublată:
* **Filtre:** `[32, 64, 128, 256]`.
* *Justificare:* Deși volumul de intrare este mic ($96^3$), complexitatea texturală (distincția arteră vs. os) necesită mai multe hărți de trăsături (feature maps).

#### 3.3. Optimizarea Convergenței (Fine-Tuning)
* **Loss Hibrid (Dice + CrossEntropy):**
    * `DiceCELoss` combină stabilitatea globală a Dice cu precizia locală a Cross Entropy. Componenta CE penalizează pixel-cu-pixel, forțând rețeaua să rafineze marginile arterei, nu doar să nimerească "zona".
* **Scheduler Cosine Annealing:**
    * S-a utilizat un scheduler care scade rata de învățare după o curbă cosinusoidală (de la $1e^{-4}$ la 0).
    * *Efect:* Evită oscilațiile în jurul minimului global în ultimele epoci, permițând o segmentare mai fină.

---

![](Fine1.png)
![](fine2.png)

## 4. Rezultate Experimentale și Analiză

### 4.1. Tabel Centralizator al Experimentelor

| Exp | Arhitectură | Strategie Date | Loss Function | Dice (Best)      | Observații Cheie |
| :--- | :--- | :--- | :--- |:-----------------| :--- |
| **1** | SegResNet (Transfer) | Resampled (1.5mm) | DiceCELoss | 0.02             | Eșec. Rezoluție prea mică, transfer learning ineficient pe structuri osoase. |
| **2** | SegResNet | Resampled (0.7mm) | GenDiceLoss | 0.14             | Localizare difuză. GenDice a permis prima convergență non-zero. |
| **3** | **DynUnet (Coarse)** | **Resampled (0.7mm)** | **GenDiceLoss** | **0.165**        | **Model Stabil.** Deep Supervision a stabilizat antrenamentul. Folosit pentru generarea ROI. |
| **4** | DynUnet (Fine) | Native (Crops) | DiceCELoss | 0.17 (avg)       | Rezoluția nativă a îmbunătățit detaliile, dar LR constant a limitat precizia finală. |
| **5** | **DynUnet (Fine v4)** | **Native (Crops)** | **DiceCELoss + Cosine** | **0.2442 (avg)** | **Validat.** Combinația de capacitate dublă + scheduler a produs rezultate clinice utilizabile. |


---
