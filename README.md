# Monte Carlo Study of Volatility under GBM

Code for the simulations and historical consistency check.

## Run

    pip install -r requirements.txt
    python monte_carlo_simulation_fixed.py
    python robustness_tests.py
    python historical_check.py

`historical_check.py` downloads data from Yahoo Finance and needs an internet connection.
Adjusted closing prices can be revised, so later runs may differ slightly.
