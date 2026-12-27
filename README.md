## House Price Prediction
## Problem
## Data
## Cleaning
## Method
## Results


A small machine learning project where I predict the median house price of a California neighborhood from census data. I did it to practice the full workflow: exploring the data, building a baseline, comparing models, and checking if the results can be trusted.

## Dataset

I used the California Housing dataset that comes with scikit-learn.

- 20,640 rows, where each row is one neighborhood
- 8 features: median income (`MedInc`), house age, average rooms, average bedrooms, population, average occupancy, latitude and longitude
- Target: `MedHouseVal`, the median house value in units of $100,000
- No missing values

## What I did

1. **Explored the data** with `head()`, `info()` and `describe()`. I noticed some extreme values, for example an average of 1243 people per house in one neighborhood.
2. **Checked the target.** 992 neighborhoods (about 4.8%) have exactly the maximum price of 5.0. It looks like prices above $500,000 were cut off, so for those rows the real price is unknown.
3. **Looked at correlations.** `MedInc` is the strongest feature by far. Latitude looked weak in the correlation (-0.14), but it turned out to matter a lot for the Random Forest.
4. **Split the data** 80% train and 20% test (`random_state=42`).
5. **Trained a baseline** with Linear Regression.
6. **Trained a Random Forest** (100 trees) and compared it with the baseline.
7. **Ran 5-fold cross-validation** to check if the score was reliable.

## Results

| Model | RMSE | R² |
|---|---|---|
| Linear Regression | about 0.74 | |
| Random Forest | 0.506 | 0.804 |
| Random Forest, 5-fold cross-validation (mean) | 0.652 | |

RMSE is in units of $100,000, so the Random Forest is off by about $50,000 on a typical neighborhood on my test split. The Random Forest clearly beat the linear baseline.

The cross-validation score (0.652, std 0.048) is worse than my single split (0.506). I think this is because `cross_val_score(cv=5)` cuts the data in order without shuffling, and the dataset is sorted by area, so some folds are tested on regions the model barely saw. I did not test this, so it is only my explanation. It shows that one train/test split can look better than the real performance.

## What I learned

- A baseline is needed to know if a score is good or not.
- Correlation only measures straight-line relationships. A feature like latitude can look weak there but still be useful for a tree-based model.
- The capped price at 5.0 limits what any model can learn about expensive houses. Removing or handling these rows is something I want to try next.
- Cross-validation can give a very different number than a single split.

## How to run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

I used Python 3.13. The trained model file is about 209 MB, which is too big for GitHub, so it is not included. Running `train.py` creates it again.

## Possible next steps

- Remove the capped rows and see how the score changes
- Handle outliers in `AveRooms`, `AveOccup` and `Population`
- Tune the Random Forest settings
- Try gradient boosting
