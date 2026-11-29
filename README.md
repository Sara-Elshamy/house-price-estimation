# House Price Estimation

How closely can six property features price a home? A scikit-learn random forest, tuned with cross-validation and compared honestly against a simple baseline.

## Results (292 held-out home sales)
| Model | Mean absolute error |
|---|---|
| Median-price baseline | $59,568 |
| Random forest | **$19,662** (67% lower) |

The median absolute error was $12,452: most homes are priced closely, and a small number of large misses raise the mean.

## Approach
1. **Data:** 1,460 Ames, Iowa home sales (OpenML dataset 42165, the Kaggle House Prices data). Features: living area, year built, overall quality, lot area, neighborhood and house style.
2. **Split:** 20% of homes reserved for one final test; everything else used for training.
3. **Leakage-safe pipeline:** median imputation for numbers, most-frequent imputation and one-hot encoding for categories, all inside the pipeline so each cross-validation fold learns them only from its own training rows.
4. **Tuning:** 5-fold cross-validation compared 100-tree forests with minimum leaf sizes of 1 and 3 (validation MAE $21,225 vs. $21,435).
5. **Evaluation:** both models scored once on the reserved homes.

## What the largest errors show
| Neighborhood | Sold for | Predicted | Error |
|---|---|---|---|
| NridgHt | $611,657 | $435,260 | $176,397 |
| NridgHt | $253,293 | $380,071 | $126,778 |
| NoRidge | $755,000 | $628,450 | $126,550 |
| StoneBr | $556,581 | $463,233 | $93,348 |
| Edwards | $225,000 | $131,691 | $93,309 |

Four of the five largest misses were underpriced high-end homes. A forest averages training prices inside its leaves, which pulls extreme estimates toward common prices, so a single point estimate is not enough for luxury properties. Prediction intervals and a time-based test split would be the next steps.

## Run it
```bash
pip install -r requirements.txt
python house_prices.py
```
The script downloads the dataset from OpenML (or uses a local Kaggle `train.csv` if present) and prints the selected setting, both errors and the five largest misses.

---
Built by **Sara Elshamy** (M.S. Data Science, University of Rochester) while completing Kaggle Learn's Intermediate Machine Learning.
