# Plan: Steam Game Owner Prediction – ML Opdracht

## Context
Opdracht: voorspel hoeveel owners een nieuw Steam-spel zal krijgen op basis van spelkenmerken.
De `owners`-kolom in `steam.csv` bevat ranges (bijv. `"5000000-10000000"`), wat dit tot een **classificatieprobleem** maakt (ranges = klassen). Data is al aanwezig in `data/`.

---

## Projectstructuur (te maken)

```
Opdracht/
├── data/                       # bestaand
├── steam_ml.ipynb              # één notebook: EDA t/m vergelijking
├── app/
│   └── app.py                  # Streamlit applicatie
└── Documentatie ML.docx        # bestaand
```

---

---

## `steam_ml.ipynb` — één notebook, secties via Markdown headers

---

### Sectie 1 — Data Exploratie

**Doel:** begrijp de data, maak visualisaties voor het rapport.

### Stappen
1. Laad `steam.csv`, `steamspy_tag_data.csv`, `steam_requirements_data.csv`
2. Toon `.info()`, `.describe()`, dtypes, missing values per kolom
3. Analyseer de **target variabele** `owners`:
   - Frequentie per range → staafdiagram (verwacht: sterk scheef, veel kleine games)
   - Conclusie: klasse-onbalans aantonen
4. Correlatiematrix van numerieke features:
   - `price`, `positive_ratings`, `negative_ratings`, `achievements`, `average_playtime`, `required_age`
5. Visualiseer distributies: histogrammen, boxplots per owners-klasse
6. Analyseer categorische features: top genres, top tags, platforms
7. **Cruciale observatie documenteren:** `positive_ratings`, `negative_ratings`, `average_playtime`, `median_playtime` zijn **post-release data** — niet bruikbaar om een *nieuw* spel te voorspellen. Bespreek twee scenario's:
   - Scenario A: alleen pre-release features (realistisch voor nieuwe games)
   - Scenario B: alle features (hogere accuracy, maar vereist al uitgebracht spel)
   → Kies Scenario A voor de eindapplicatie, gebruik Scenario B ter vergelijking

---

---

### Sectie 2 — Preprocessing

**Doel:** maak de data ML-ready, genereer synthetische data voor balancering.

### Stappen
1. **Target encoding:** converteer owners-range naar een ordinale label
   - Groepeer kleine klassen samen als ze te weinig samples hebben (bijv. < 50)
   - Eindresultaat: ~6–8 betekenisvolle klassen (bijv. <50k, 50k–200k, 200k–1M, 1M–5M, 5M+)
2. **Feature selectie (pre-release):**
   - `price`, `achievements`, `required_age`, `english`
   - `platforms` → one-hot: `is_windows`, `is_mac`, `is_linux`
   - `release_year`, `release_month` → uit `release_date`
   - `genres` → one-hot top-N genres (bijv. top 15)
   - `categories` → one-hot top-N categorieën (bijv. top 10)
   - Tags uit `steamspy_tag_data.csv` → merge op `appid`, selecteer top-30 meest voorkomende tags als features
3. **Opschoning:**
   - Verwijder rijen met missende waarden in kritieke kolommen
   - Clip extreme outliers in `price` (games > €200)
4. **Normalisatie:** `StandardScaler` op numerieke kolommen
5. **Synthetische data met SMOTE** (`imblearn`):
   - Toon class-distributie vóór SMOTE
   - Pas SMOTE toe op trainingsset om ondervertegenwoordigde klassen op te vullen
   - Toon class-distributie ná SMOTE
6. **Train/test split:** 80/20, stratified op klasse
7. Sla preprocessed data op als pickle of CSV voor gebruik in modelnotebooks

---

---

### Sectie 3 — Model: Decision Tree

**Doel:** train en optimaliseer een Decision Tree, laat iteraties zien.

### Iteraties (toon elke iteratie met metrics)

**Iteratie 1 — Baseline**
- `DecisionTreeClassifier(random_state=42)`, geen tuning
- Metrics: accuracy, classification report, confusion matrix heatmap

**Iteratie 2 — Max depth beperken**
- Probeer `max_depth` ∈ {3, 5, 10, 15, None}
- Plot accuracy vs. max_depth (overfitting zichtbaar maken)
- Kies beste max_depth

**Iteratie 3 — Minimum samples leaf**
- Combineer beste max_depth met `min_samples_leaf` ∈ {1, 5, 10, 20}
- Cross-validation (5-fold) om generalisatie te meten

**Iteratie 4 — Feature importance**
- Visualiseer top-20 meest belangrijke features (barplot)
- Verwijder features met importance < drempelwaarde, hertrainen

**Eindresultaat**
- Confusion matrix, accuracy, precision, recall, specificity, F1 per klasse
- Sla model op met `joblib`

---

---

### Sectie 4 — Model: Random Forest

**Doel:** train en optimaliseer een Random Forest, laat iteraties zien.

### Iteraties

**Iteratie 1 — Baseline**
- `RandomForestClassifier(random_state=42)`, standaard parameters
- Vergelijk direct met Decision Tree baseline

**Iteratie 2 — n_estimators**
- Probeer `n_estimators` ∈ {10, 50, 100, 200, 500}
- Plot OOB-error of CV-score vs. n_estimators
- Selecteer optimaal aantal bomen (balans snelheid/accuracy)

**Iteratie 3 — max_features & max_depth**
- `GridSearchCV` over `max_features` ∈ {'sqrt', 'log2'} en `max_depth` ∈ {10, 20, None}
- Rapporteer beste parameters en bijbehorende CV-score

**Iteratie 4 — Class weight**
- Test `class_weight='balanced'` vs. geen weging
- Vergelijk recall voor kleine klassen → relevant voor ongebalanceerde data

**Eindresultaat**
- Confusion matrix, alle metrics
- Feature importance visualisatie (vergelijk met Decision Tree)
- Sla model op met `joblib`

---

---

### Sectie 5 — Modelvergelijking

**Doel:** eindvergelijking, kies best model, rapport-ready visualisaties.

### Stappen
1. Laad beide opgeslagen modellen
2. Overzichtstabel: accuracy, weighted precision, recall, F1 voor beide modellen
3. Confusion matrices naast elkaar (subplot)
4. Per-klasse vergelijking: recall per owners-range (welk model is beter voor kleine klassen?)
5. Bereken **specificiteit** per klasse (TN / (TN + FP))
6. Leerlingcurves (`learning_curve`) voor beide modellen
7. **Conclusie:** onderbouw welk model beter is en waarom (Random Forest verwacht beter vanwege lagere variance en ensemble-effect)

---

## Applicatie — `app/app.py` (Streamlit)

**Doel:** gebruiker voert kenmerken van een nieuw spel in, app toont voorspelling.

### Interface-elementen
- `price` (slider €0–60)
- `platforms` (checkboxes: Windows, Mac, Linux)
- `genres` (multiselect, top-15 genres uit training data)
- `achievements` (number input)
- `required_age` (dropdown: 0, 7, 12, 16, 18)
- `english` (checkbox)
- `release_month` (dropdown)
- Top-10 meest impactvolle tags (checkboxes, gebaseerd op feature importance)
- Knop "Voorspel"

### Output
- Voorspelde owners-range (bijv. "200.000 – 1.000.000")
- Confidence (klasse-probabiliteit als balk per klasse)
- Korte toelichting: "Dit spel valt in de top X% van Steam-games op aantal owners"

### Starten
```bash
streamlit run app/app.py
```

---

## Synthetische data (vereiste opdracht)

Twee benaderingen, beide documenteren:
1. **SMOTE** in preprocessing notebook — ondervertegenwoordigde klassen aanvullen in feature space
2. **Handmatig gegenereerde games** — maak ~50 fictieve spelrijen met realistische waarden voor zeldzame klassen (bijv. mega-hits >20M owners), zodat ook dit deel van de dataset gevuld is

---

## Gebruikte libraries

| Library | Doel |
|---------|------|
| `pandas`, `numpy` | Data manipulatie |
| `matplotlib`, `seaborn` | Visualisaties |
| `scikit-learn` | ML modellen, metrics, preprocessing |
| `imbalanced-learn` | SMOTE |
| `joblib` | Model opslaan |
| `streamlit` | Applicatie |

---

## Volgorde van uitvoering

1. `steam_ml.ipynb` van boven naar beneden uitvoeren (Restart & Run All)
   - Sectie 1: EDA
   - Sectie 2: Preprocessing + SMOTE
   - Sectie 3: Decision Tree iteraties
   - Sectie 4: Random Forest iteraties
   - Sectie 5: Vergelijking, beste model opslaan
2. `app/app.py` → bouw Streamlit-app op beste model

---

## Verificatie

- Elke notebook draait van boven naar beneden zonder errors (`Restart & Run All`)
- Streamlit-app start via `streamlit run app/app.py` en geeft voorspelling bij invoer
- Alle vereiste metrics zijn aanwezig: accuracy, precision, recall, specificiteit, F1, confusion matrix
- Beide modellen zijn opgeslagen als `.joblib` en inlaadbaar in comparison-notebook en app
