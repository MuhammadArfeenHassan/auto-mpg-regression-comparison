# Auto MPG: Comparing Three Regression Methods

Miniproject 2 for CSCI 48900/59000 (Data Science) at Purdue University Indianapolis, March 2026.

I used the UCI Auto MPG dataset (398 cars from 1970 to 1982, 392 after dropping six rows with missing horsepower) to predict fuel efficiency in miles per gallon. I compared linear regression, a decision tree (max depth 5) and a random forest (100 trees, max depth 10) on a random 80/20 train/test split.

## Results

Test set results from `auto_mpg_analysis.py`:

| Method | RMSE | MAE | R² | 5-fold CV RMSE |
|---|---|---|---|---|
| Linear regression | 3.27 | 2.42 | 0.790 | 3.42 |
| Decision tree | 3.31 | 2.30 | 0.786 | 3.51 |
| Random forest | 2.38 | 1.71 | 0.889 | 2.97 |

The random forest was best on every metric. Displacement, horsepower and weight were its most important features. Linear regression and the decision tree ended up about equal.

![Results](auto_mpg_results.png)

**Note:** the results table in my submitted report (`miniproject2_report.docx`) came from a separate run, so its numbers differ slightly from the ones above (for example random forest RMSE 2.78 there versus 2.38 here). The ranking of the three models is the same.

## Run it

```
pip install -r requirements.txt
python auto_mpg_analysis.py
```

The script reads `auto-mpg.data` (included, from the [UCI Auto MPG dataset](https://archive.ics.uci.edu/dataset/9/auto+mpg)), prints the metrics and saves `auto_mpg_results.png`.

## Files

- `auto_mpg_analysis.py`: the three models, evaluation and plots
- `auto-mpg.data`: the dataset
- `auto_mpg_results.png`: actual vs predicted, error metrics, feature importances
- `miniproject2_report.docx`: written report
- `miniproject2_assignment.pdf`: the assignment description
