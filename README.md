# Istanbul Rent Prediction — Web Scraping, Machine Learning & Deep Learning

Predicting monthly flat rents in Istanbul from listing data collected by web scraping, comparing nine classical regression models with a Keras neural network.

Kaggle notebook: (link will be added)  
Best model: XGBoost — R² 0.727, MAE ≈ 10,800 TL

---

## Business Problem

Rents in Istanbul have risen sharply and vary a lot between districts. Tenants, landlords and real-estate agents need a quick, data-based estimate of a fair rent. The goal is to predict the monthly rent of a flat from its size, number of rooms, floor, district and listing type — a regression problem.

## Data Collection

The data was scraped from the first 50 result pages of emlakjet.com Istanbul rental listings (December 2026) with `requests`. Each result page contains its listings as structured JSON-LD data, which was parsed into a table. The scraping pages are allowed by the site's `robots.txt`, and a 2-second pause was added between requests.

| Column | Description |
|---|---|
| `fiyat` | Monthly rent (TL) — target |
| `Konum` | Neighbourhood, district |
| `Oda Sayısı` | Rooms + living rooms (e.g. 2+1) |
| `Metrekare` | Size in m² |
| `Kat` | Floor |
| `İlan Tipi` | Flat, residence, villa… |
| `İlan Etiketi` | Tag: new, furnished, sea view, in a complex… |

1,336 listings were collected; 1,295 remained after removing outliers.

## Approach

1. Web scraping: 50 pages × 30 listings, saved as `istanbul_kira.csv`.
2. Feature engineering: size from text, rooms and living rooms from `2+1`, district from location, floor mapped to numbers, listing type and tag grouped.
3. Outlier removal: values above the 98th percentile of rent and size.
4. Exploratory Data Analysis: rent distribution, size vs. rent, rent per m² by district, correlations.
5. Classical ML: nine regression models (Linear, Ridge, Lasso, ElasticNet, Extra Tree, Gradient Boosting, KNN, Decision Tree, XGBoost) compared in one step with an `algo_test` function.
6. Deep learning: a Keras `Sequential` network (128-64-32-16-1) with standard scaling and early stopping.
7. Prediction for a new flat in two different districts.

## Key Findings

- Location and size drive rents: median rent per m² is 708 TL in Kadıköy and 300 TL in Esenyurt.
- Correlation with rent: size 0.62, number of rooms 0.50.
- The same 90 m², 2+1 flat is predicted at about 74,000 TL in Kadıköy and about 31,000 TL in Esenyurt.

## Results

| Model | R² | MAE (TL) |
|---|---|---|
| XGBoost | 0.727 | 10,800 |
| Keras neural network | 0.701 | 12,200 |
| Gradient Boosting | 0.667 | 12,000 |
| Linear / Ridge / Lasso | 0.654 | ≈ 13,000 |

With about 1,300 rows, the classical boosting model is slightly more accurate and easier to explain than the neural network.

## Repository Structure

```
├── Istanbul_Rent_Scraping.ipynb     # Data collection from emlakjet.com
├── Istanbul_Rent_Prediction.ipynb   # Cleaning, EDA, ML and deep learning
├── istanbul_kira.csv                # Scraped data (1,336 listings)
└── README.md
```

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow requests
jupyter notebook Istanbul_Rent_Prediction.ipynb
```

## Limitations and Improvements

- The site shows only the first 50 result pages, so the sample is not complete.
- Building age, heating, furnishing and distance to transport are not in the listing summary; scraping each listing's detail page would add them.
- Collecting data over several months would show rent trends over time.

## Tools

Python · requests · pandas · NumPy · Matplotlib · seaborn · scikit-learn · XGBoost · TensorFlow/Keras

---

The data was collected for educational purposes only.

Author: Rana Özyurt Kaptanoğlu
