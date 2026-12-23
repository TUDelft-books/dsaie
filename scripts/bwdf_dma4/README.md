# DMA 4: RNN, LSTM and GRU against MLP and linear regression

Status on 2026-12-23. Comparison finished; the notebooks have not been changed.

## Setup

- **Data:** DMA 4 of the Battle of Water Demand Forecasting, hourly, 1 Jan 2021 to 31 Mar 2023. Download [the zip](https://surfdrive.surf.nl/s/F4NfNSadzwDrLwn) and put `InflowData.xlsx` in `data/`. Gaps of up to 6 hours are interpolated; windows that touch a longer gap are dropped.
- **Periods:** training until 28 Jul 2022 (9,390 windows), validation until 28 Nov 2022 (2,761), test until 31 Mar 2023 (2,761).
- **Task:** 168 hours in, next 24 hours out, for forecasts issued at any hour.
- **Input, the same for all models:** demand and day of the week (one-hot), both as sequences of 168 hours. Holidays get no special treatment. One week of day-of-week values already determines the days of the next 24 hours, so the encoder-decoder gets no extra information, only a more convenient form of it.
- **Recursive:** a one-step model with a sliding window. The known day of the week is added with each forecast.
- **Direct:** 24 outputs at once.
- **Encoder-decoder:** the decoder starts from the encoder states and reads the context and the day of the week of each forecast hour.
- **Search:** 400 trials per variant (300 in wide ranges, then 100 around the best setting in ranges that go past the first edges), with Optuna. The 10 + 5 best settings were repeated with 4 new seeds; the lowest mean validation error won. Selection always uses the RMSE of the full 24-hour forecast. The test period was not loaded. Two of the first 3,900 trials (`lstm-recursive`) ran out of GPU memory.
- **Final:** every winner trained again from scratch with 10 new seeds. Search and final use the same standard PyTorch code (`common.py`).

## Results

RMSE in L/s, mean of 10 seeds. "Same hour last week" has 3.29 on validation and 3.40 on test.

| Model | Strategy | Validation | Test | Test, against direct MLP (95% interval) |
|---|---|---|---|---|
| Linear | direct | 2.403 | 2.628 | +3.1% (+2.1 to +4.1) |
| Linear | recursive | 2.406 | 2.654 | +4.1% (+2.7 to +5.4) |
| MLP | direct | 2.337 | 2.549 | – |
| MLP | recursive | 2.337 | 2.544 | -0.2% (-0.8 to +0.4) |
| RNN | direct | 2.378 | 2.565 | +0.6% (-0.7 to +2.0) |
| RNN | recursive | 2.396 | 2.582 | +1.3% (-0.9 to +4.0) |
| RNN | encoder-decoder | 2.364 | 2.484 | -2.5% (-3.6 to -1.5) |
| LSTM | direct | 2.380 | 2.517 | -1.3% (-2.4 to -0.3) |
| LSTM | recursive | 2.407 | 2.548 | 0.0% (-1.7 to +2.0) |
| LSTM | encoder-decoder | 2.377 | 2.540 | -0.3% (-1.8 to +1.0) |
| GRU | direct | 2.391 | 2.517 | -1.3% (-2.2 to -0.3) |
| GRU | recursive | 2.413 | 2.574 | +1.0% (-0.7 to +2.8) |
| GRU | encoder-decoder, 9 seeds | 2.374 | 2.554 | +0.2% (-1.9 to +2.5) |

- One of the 10 GRU encoder-decoder runs failed to train (validation 2.99, test 3.06) and is left out above. With it, the means are 2.435 and 2.605.
- Linear regression solved exactly (`ridge.py`) gives 2.408 / 2.633 (direct) and 2.410 / 2.641 (recursive), so gradient descent does not hold the linear model back.
- The intervals resample the 17 weeks of the test period. They do not cover the choice of settings or the 12 comparisons made at once.
- **Validation and test disagree.** The MLP is best on validation, the RNN encoder-decoder on test. Someone who follows the usual procedure would pick the MLP.
- DMA 4 was picked in the earlier exploration after looking at test results of all ten DMAs, so results on this test period may be flattering for recurrent models.

Settings are in `results/best.json`, all trials in `results/search_trials.csv`, all final runs in `results/final_runs.csv`, the closer look in `results/analysis.txt`.

## Run it again

Used: Python 3.12, PyTorch 2.8, one RTX 6000 Ada. Also needed: `pip install pandas openpyxl optuna`.

```bash
python prep.py && python ridge.py
./search.sh 1 16 300 studies/full && ./search.sh 2 16 300 studies/full     # about 3 hours
./search.sh 3 16 100 studies/full && ./search.sh 4 16 100 studies/full     # about 3 hours
python final.py --select && python final.py && python final.py --report && python analyse.py
```

Stage 3 searches around the winners of stage 2 saved in `results/best_stage2.json`. That file is included and is not rewritten by the commands above.
