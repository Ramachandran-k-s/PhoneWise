# PhoneWise

**A budget-constrained smartphone recommendation system built with Python, scikit-learn and Flask.**

PhoneWise helps users explore smartphone specifications and find the closest matches to their requirements. It combines a weighted nearest-neighbour ranking with strict price, operating-system and 5G filters, rather than recommending an unsuitable phone simply to fill a list.

> Academic team project • 980 catalog entries • 12 model features • Up to 5 recommendations • 19 automated regression tests

## What it does

- Accepts a maximum budget, operating system and 5G choice as **hard requirements**.
- Ranks eligible phones by similarity to user preferences for RAM, storage, battery, charging, cameras, screen size, refresh rate and processor family.
- Returns fewer than five results when fewer phones qualify, or explains why there are no matches.
- Shows model, dataset price, rating, key specifications, OS and 5G support in a Flask web interface.
- Validates the budget, OS and 5G form inputs.

## Demo: a ₹10,000 budget

For Android and 5G required, with the form's default specifications, the bundled dataset contains three qualifying phones. The application returns exactly these three:

| Model | Dataset price | RAM | Storage |
|---|---:|---:|---:|
| Vivo iQOO U3x | ₹8,990 | 6 GB | 64 GB |
| Honor Play 30 | ₹9,999 | 4 GB | 128 GB |
| Realme Q2i | ₹9,999 | 4 GB | 128 GB |

These are results from the **bundled historical dataset**, not verified current retail recommendations. The 5G support of the three listed models was checked against [Vivo iQOO U3x](https://www.vivo.com.cn/vivo/param/iqoou3x), [Honor Play 30](https://www.honor.com/cn/phones/honor-changwan-30/spec/) and [Realme Q2i 5G](https://www.realme.com/support/software-update) manufacturer material; prices and other fields remain historical. In contrast, selecting iOS and 5G with a ₹20,000 maximum correctly returns no matches instead of silently substituting Android.

## How it works

```mermaid
flowchart LR
    A["Raw smartphone CSV"] --> B["Cleaning and imputation"]
    B --> C["12 features"]
    C --> D["Encode and standardize"]
    D --> E["Apply feature weights"]
    E --> F["Fit nearest-neighbour model"]
    G["Flask form"] --> H["Encode, scale and weight user input"]
    F --> I["Rank catalog by Euclidean distance"]
    H --> I
    I --> J["Filter budget, OS and 5G"]
    J --> K["Return up to 5 matches"]
```

The model uses scikit-learn's `NearestNeighbors` with Euclidean distance. Numeric features are standardized; the OS and processor are label-encoded. A feature-weight vector adjusts the relative importance of each dimension. The recommender ranks the catalog and then applies the hard filters, preserving the similarity order among eligible devices.

| Hard requirements | Ranking preferences |
|---|---|
| Maximum price, OS, 5G (Yes = 5G only; No = non-5G only) | Battery, charging, RAM, storage, refresh rate, rear/front camera, screen size, processor |

### Dataset and exploratory analysis

The repository contains the source and cleaned smartphone specifications and prices CSVs, described in the project as sourced from Kaggle. The cleaned data has **980 rows, 22 columns and 46 brands**, with prices recorded in INR. Missing numeric values are filled with medians; selected categorical values use the mode. Missing fast-charging values are set to zero.

**Catalog corrections (2027-01-01):** The source CSV retains its original rows and prices but includes two documented corrections, so the cleaning and training scripts reproduce them:

- Blackview BV5200 Pro: changed `5G_or_not` from 1 to 0; [manufacturer specifications](https://store.blackview.hk/products/bv5200pro-price) list 4G LTE and no 5G bands.
- Vivo U3x: corrected the name to Vivo iQOO U3x (the 5G version). The row’s 6 GB/64 GB configuration, 6.58-inch 90 Hz display and 2408×1080 resolution correspond to the [iQOO U3x](https://www.vivo.com.cn/vivo/param/iqoou3x), not the [2019 Vivo U3x](https://www.vivo.com.cn/vivo/param/u3x). The 5G flag is unchanged.

The cleaned CSV and trained artifacts were regenerated. This is a targeted correction, not a full audit of every catalog specification.

Existing exploratory charts: [price distribution](price_distribution.png) · [RAM vs price](ram_vs_price.png) · [battery capacity](battery_distribution.png) · [top brands](top_brands.png).

## Run locally

Prerequisites: Git and Python. The application and tests were verified with **Python 3.12**, Flask 3.1.3, pandas 3.0.3 and scikit-learn 1.9.0.

```bash
git clone https://github.com/Ramachandran-k-s/PhoneWise.git
cd PhoneWise
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Then install the requirements and start Flask from the repository root:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

The repository includes the trained model, encoders, scaler and weights. To regenerate them from the bundled dataset:

```bash
python clean_data.py
python train_model.py
```

The model artifacts and cleaned CSV should be regenerated together so model indices stay aligned with dataset rows. Use only trusted model artifacts. The development Flask server is for local use, not production hosting.

## Automated verification

```bash
python -m unittest discover -s tests -v
```

All 19 tests passed on the tested commit. Tests exercise the recommendation function and the Flask request/response and rendered HTML.

| Regression scenario | Expected behavior |
|---|---|
| Several budgets, including ₹10,000 | Every returned price is at or below the limit |
| ₹10,000 + Android + 5G | Three eligible results; no out-of-budget or non-5G result |
| ₹20,000 + iOS + 5G | Clear no-match state |
| OS and 5G combinations across three budgets | Exact OS and 5G match |
| Invalid budget, OS or 5G input | Readable validation error |
| Corrected 5G data and model training matrix | Blackview excluded from 5G results; model rows align with catalog |

The separate `accuracy_compare.py` script compares supervised classifiers on a high-rating/not-high-rating target. Its classification accuracy is **not** a measurement of recommendation relevance or ranking accuracy.

## Repository guide

| Path | Purpose |
|---|---|
| [app.py](app.py) | Flask routes and form handling |
| [recommender.py](recommender.py) | Weighted ranking and strict preference filtering |
| [train_model.py](train_model.py) | Feature encoding, scaling and nearest-neighbour fitting |
| [clean_data.py](clean_data.py), [preprocessing.py](preprocessing.py) | Data cleaning and initial inspection |
| [eda.py](eda.py) | Exploratory data analysis |
| [accuracy_compare.py](accuracy_compare.py) | Separate classification experiment |
| [templates/index.html](templates/index.html), [static/style.css](static/style.css) | Web interface |
| [cleaned_smartphones.csv](cleaned_smartphones.csv) | Cleaned catalog |
| [tests/](tests/) | Budget and strict-filter regression tests |

## Limitations and next improvements

- Prices, ratings and specifications are historical dataset values; no live retail or stock data is available.
- Label-encoding a nominal category such as processor family creates artificial numeric distances. A mixed-type distance or one-hot encoding would be a useful experiment.
- The regression suite verifies constraint compliance and response behavior, not subjective ranking quality. A labelled relevance set and Precision@K evaluation would help establish recommendation quality.
- Production hosting, broader input validation, and a maintained data refresh pipeline are future work.

## Team

- Ramachandran K S
- T J Karthik
- Puneet Rajesh
- Soorya Narayan M

Developed as an educational and academic team project.
