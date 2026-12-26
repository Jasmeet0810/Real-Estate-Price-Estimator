# Real Estate Price Estimator

Estimates median house prices for 20,640 areas of California, using 1990 census data on income, location, rooms and age.

![Estimated prices against actual prices](docs/estimates.png)

## Results

Tested on 4,128 areas the models had not seen:

| Model | Average error | R² |
|---|---|---|
| **Gradient boosting** | **$29,468** | **0.85** |
| Linear regression | $53,513 | 0.59 |

## Run it

```bash
pip install -r requirements.txt
python estimator.py
```

The dataset downloads by itself. `Main..ipynb` is the first version, a linear regression on a small sample.
