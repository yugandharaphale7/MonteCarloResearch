import json, urllib.request
from datetime import datetime, timezone
import numpy as np

def ts(d):
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp())

windows = [
    ("S&P 500 2017-18", "%5EGSPC", "2017-01-01", "2019-01-01"),
    ("S&P 500 2008-09", "%5EGSPC", "2008-01-01", "2010-01-01"),
    ("Nifty 50 2019-20", "%5ENSEI", "2019-01-01", "2021-01-01"),
]

for name, sym, start, end in windows:
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
           f"?period1={ts(start)}&period2={ts(end)}&interval=1d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    res = json.load(urllib.request.urlopen(req))["chart"]["result"][0]
    prices = np.array([p for p in res["indicators"]["adjclose"][0]["adjclose"] if p], float)

    stamps = [t for t, p in zip(res["timestamp"], res["indicators"]["adjclose"][0]["adjclose"]) if p]
    fname = name.replace("&", "and").replace(" ", "_") + ".csv"
    with open(fname, "w") as f:
        f.write("date,adjclose\n")
        for t, p in zip(stamps, prices):
            f.write(f"{datetime.fromtimestamp(t, timezone.utc).date()},{p}\n")

    sigma = np.diff(np.log(prices)).std(ddof=1) * np.sqrt(252)
    wealth = prices[252:] / prices[:-252]
    realised = wealth.std(ddof=1) / wealth.mean()
    gbm = np.sqrt(np.expm1(sigma**2))

    print(f"{name}: sigma={sigma:.4f}  realised CV={realised:.4f}  "
          f"GBM CV={gbm:.4f}  error={abs(realised - gbm):.4f}  n={len(wealth)}")