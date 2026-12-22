# Where we left: LSTM exercise on the BWDF data

Status on 2026-12-22. Exploration finished, notebook not started. Nothing is committed; everything is in `scripts/bwdf/` on `main`.

## 1. Short version

- **Goal:** find a water demand case where an LSTM beats linear regression and the MLP, with simple processing, 1 week in and 24 hours out, and the original exercise structure (recursive, direct, encoder-decoder). Python scripts first, notebook later.
- **Best case found:** DMA 4, with an encoder-decoder LSTM whose decoder reads the day of the week of each future hour. Test RMSE is 2.51 L/s, against 2.55 for the MLP and 2.66 for the linear regression with the same information.
- **The lead is small and not robust.** It is 1.6% over the MLP, with a 95% interval from 3.3% better to 0.3% worse. It is a tie or a loss in the other periods.
- **The robust finding is a different one:** knowing the day of the week cuts the error of all three LSTM versions by about 10%, against about 4% for the MLP and the direct linear regression.
- **Waiting for a decision:** build the notebook on DMA 4 with the story "a decoder can use what we already know about the future"? See section 9.

### Two corrections to the summary given in the chat

Both weaken the claim that the LSTM is best on DMA 4. They came out when collecting the numbers for this file.

1. **A pooled MLP ties with the encoder-decoder on DMA 4.** One MLP trained on all ten DMAs reaches 2.505 L/s on the DMA 4 test period, the same as the encoder-decoder (2.505). The LSTM is best only among models trained on DMA 4 alone.
2. **Validation does not select the LSTM.** On the validation period of split A, the MLP has 2.356 and the encoder-decoder 2.368 L/s. The recursive linear model with hour-of-week indicators is lower than both (2.344).

Also, the three periods are not independent: the test period of B is the validation period of A, and the test period of C is the validation period of B. The settings were tuned on the validation period of A, so B is not a clean confirmation.

## 2. Background: the existing exercise

- The current solution notebooks (`book/rnn/exercises/waterdemand_rnn_part_1..3.ipynb`) split overlapping windows at random, so nearly identical windows are in training and test. They have no linear baseline. There the one-step LSTM looks slightly better than the MLP (scaled test MSE 0.0144 against 0.0166).
- The `_alt` notebooks split by time and include baselines. There the plain LSTM loses:

| Model (old dataset, test RMSE in L/s) | 1 hour | 24 hours |
|---|---|---|
| Same hour last week | 63.4 | 63.5 |
| Linear regression | 38.0 | 53.7 |
| MLP | 35.4 | 54.1 (direct) |
| LSTM | 44.7 | 62.1 (direct), 65.7 (recursive) |
| LSTM encoder-decoder | – | 66.6 |
| Daily LSTM + linear layer | – | 50.0 |
| MLP + linear layer, weekly mean removed | – | 49.8 |

- The book (`_toc.yml`, `logistics/schedule.md`, `rnn/overview.md`, `probdl/overview.md`) still links to the original notebooks. I offered to switch the links to the `_alt` versions; this is still unanswered and nothing was changed.

## 3. Data

Source: <https://surfdrive.surf.nl/s/F4NfNSadzwDrLwn> (add `/download` for the zip). It is the Battle of Water Demand Forecasting (Alvisi et al., 2025, J. Water Resour. Plann. Manage. 151(10), 04025049, CC BY 4.0). Files are in `data/`, which is git-ignored.

- Hourly net inflow of 10 DMAs in northeast Italy, 1 Jan 2021 to 31 Mar 2023, plus weather. The weather was cleaned but never used in a model.
- `TeamSolutions.xlsx` and the supplement were not used.

| DMA | Type | Mean [L/s] | Remarks |
|---|---|---|---|
| 1 | Hospital | 8.2 | Flushing peaks early on Monday and Tuesday |
| 2, 3 | Residential, countryside | 9.6, 4.2 | Summer irrigation, depends on rain |
| **4** | **Suburban residential/commercial** | **32.9** | **Selected case** |
| 5 | Residential/commercial near the centre | 78.7 | Very regular; level drifts |
| 6 | Suburban, sport facilities and offices | 8.4 | |
| 7 | Residential near the centre | 25.2 | Level drifts; longest gap (626 h) |
| 8 | City centre | 21.2 | Level drifts; lower on weekends |
| 9, 10 | Commercial/industrial, port | 21.1, 26.1 | Clear drop on weekends |

From the paper: a naive forecast based on previous weeks would have ranked 12th in the competition, ahead of about two thirds of the teams. Simple methods are hard to beat on these data.

### Processing (`prep.py`)

1. Hourly index. The double hour in October is averaged; the missing hour in March is interpolated.
2. Gaps of up to 6 hours are filled by linear interpolation. Longer gaps stay missing, and every window that touches one is dropped.
3. Italian national holidays come from the `holidays` package. The local-event days in the supplement are not included.

For DMA 4 this leaves 9390 training, 2761 validation and 2761 test windows in split A.

## 4. Experimental setup

- **Task:** 168 hours in, next 24 hours out. Forecasts start at any hour of the day.
- **Splits by time:**

| Split | Training until | Validation until | Test until |
|---|---|---|---|
| A (70/15/15) | 28 Jul 2022 | 28 Nov 2022 | 31 Mar 2023 |
| B | 27 Mar 2022 | 28 Jul 2022 | 28 Nov 2022 |
| C (11 months of training) | 24 Nov 2021 | 27 Mar 2022 | 28 Jul 2022 |

- **Scaling:** mean and standard deviation of the training period of each DMA and split.
- **Centring:** subtract the mean of the input week, add it back to the forecast. Used for all models from the second round on.
- **Feature sets:** `none`; `dow` (day of the week, one-hot); `dow+hour` (also sine and cosine of the hour). From the third round on, holidays count as Sundays.
- **Metric:** RMSE in L/s over all windows and all 24 hours. Tables over several DMAs use the RMSE as % of "same hour last week".

### Models

| Name | Description |
|---|---|
| `naive24`, `naive168` | Same hour yesterday / last week |
| `linear` | Least squares with a tiny ridge penalty. With `dow+hour` it gets 168 hour-of-week indicators, a deliberately strong baseline |
| `mlp` | 2 hidden layers, tanh; reads the 168 values and the features of all future hours |
| `lstm` | 1 layer, 64 units; last state to 24 outputs. Each input is the demand plus the features of the *next* hour |
| `encdec` | LSTM encoder; the decoder reads the last hidden state and the features of each future hour; shared output layer |
| `encdec` with `lag` | The decoder also reads the demand at the same hour one week earlier |
| `-rec` | One-step model applied recursively 24 times, sliding the window |
| `pooled` | One model trained on the windows of all ten DMAs |

Training: AdamW, warm-up and cosine learning rate, gradient clipping at 1.0, weights with the lowest validation error kept. Final settings are 2000 steps, batch 128, learning rate 0.003 for the LSTMs, 0.001 for the MLP (256 units), no dropout.

**GPU:** one process already saturates the A40 with `nn.LSTM`, so parallel jobs do not help. `bwdf.py` therefore trains many independent models in one batched LSTM. Its output differs from `nn.LSTM` by at most 4e-6, and it is 2 to 3 times faster per model.

## 5. What was tried, in order

Averages over DMAs, validation / test, as % of "same hour last week" (lower is better).

### Round 1. Screening, all DMAs, split A, one seed, no centring

| Model | No feature | Day of week |
|---|---|---|
| Linear, direct | 73 / 85 | 66 / 79 |
| MLP, direct | 74 / 93 | 70 / 93 |
| LSTM, direct | 94 / 126 | 84 / 110 |
| LSTM, recursive | 99 / 132 | 85 / 117 |
| Encoder-decoder | 95 / 128 | 82 / 112 |

LSTMs lose clearly, most of all in DMAs 5, 7 and 8, where the level drifts. Day of the week helps them a lot.

### Round 2. Centring, all DMAs, day of week, one seed

| Model | Validation / test |
|---|---|
| Linear, direct | 66 / 78 |
| MLP, direct | 66 / 77 |
| LSTM, direct | 78 / 89 |
| Encoder-decoder | 75 / 88 |
| Encoder-decoder with `lag` | 71 / 79 |

### Round 3. DMAs 1, 4, 6, 9 and 10, longer training, 2 seeds (MLP 5)

- Counting holidays as Sundays helped almost everywhere, most in DMAs 9 and 10.
- DMA 4 became the best candidate. DMA 1 looked good on test with `lag` (86 against 91 for the MLP), but not on validation (65.8 against 63.6), so it was not chosen.

### Round 4. Tuning on DMA 4, split A

Grid over features, `lag`, learning rate and dropout; the MLP had a comparable grid with 5 seeds. Best by validation, in L/s:

| Model | Setting | Validation | Test |
|---|---|---|---|
| Encoder-decoder | `dow+hour`, lag, lr 0.001, dropout 0.2 | 2.342 | 2.478 |
| Encoder-decoder, simplest | `dow`, no lag, lr 0.003 | 2.353 | 2.473 |
| MLP | `dow+hour`, 256 units, lr 0.001 | 2.353 | 2.542 |
| LSTM, direct | `dow+hour`, lr 0.003 | 2.423 | 2.573 |

The simplest encoder-decoder was kept, because the extra options gave no clear gain.

### Round 5. Three splits, all DMAs

| Model | A | B | C |
|---|---|---|---|
| Linear, recursive, hour of week | 63.5 / 75.6 | 69.9 / 63.8 | 73.4 / 70.9 |
| Linear, direct, day of week | 65.0 / 77.4 | 71.3 / 65.5 | 79.2 / 73.7 |
| MLP, direct | 65.1 / 74.5 | 71.2 / 66.4 | 76.5 / 73.6 |
| MLP, recursive | 69.8 / 79.1 | 73.6 / 71.7 | 81.3 / 76.2 |
| Encoder-decoder | 73.0 / 87.5 | 80.0 / 76.7 | 79.3 / 84.0 |
| LSTM, recursive | 75.8 / 87.2 | 84.3 / 80.7 | 80.1 / 80.2 |

LSTMs have one seed here. The linear model with hour-of-week indicators has the lowest validation error in every split. **DMA 4 does not win in B and C.**

### Round 6. One model for all DMAs (pooled), splits A and B, one seed

| Model | A | B |
|---|---|---|
| MLP, pooled (best by validation) | 65.0 / 72.6 | 73.3 / 65.9 |
| Encoder-decoder, pooled, `lag`, day of week | 67.2 / 71.9 | 77.2 / 68.4 |
| Encoder-decoder, pooled, no `lag`, day of week | 69.5 / 77.1 | 79.5 / 71.8 |

Pooling helps the LSTM most (87.5 to 71.9 on test in A, together with `lag`), but the MLP is about as good in A and better in B.

### Round 7. Encoder-decoder with `lag` on three splits, DMAs 1, 4, 6, 9, 10

Average over the 5 DMAs and 3 splits: encoder-decoder with `lag` 74.0 / 74.3, without `lag` 75.1 / 80.8, MLP 72.0 / 72.7, linear with hour of week (recursive) 70.8 / 74.6. More robust than without `lag`, still behind the MLP.

## 6. Final results on DMA 4

RMSE in L/s. Networks: mean of 3 seeds. All with centring and holidays as Sundays.

| Model | A val, none | A val, dow | A test, none | A test, dow | B test, none | B test, dow |
|---|---|---|---|---|---|---|
| Same hour last week | 3.29 | – | 3.39 | – | 3.29 | – |
| Linear, direct | 2.58 | 2.43 | 2.78 | 2.66 | 2.59 | 2.44 |
| Linear, recursive | 2.59 | 2.58 | 2.80 | 2.78 | 2.59 | 2.58 |
| MLP, direct | 2.46 | 2.36 | 2.65 | 2.55 | 2.47 | 2.40 |
| MLP, recursive | 2.52 | 2.43 | 2.72 | 2.60 | 2.60 | 2.53 |
| LSTM, recursive | 2.68 | 2.42 | 2.87 | 2.58 | 2.76 | 2.59 |
| LSTM, direct | 2.73 | 2.42 | 2.88 | 2.58 | 2.74 | 2.48 |
| **Encoder-decoder** | 2.65 | 2.37 | 2.79 | **2.51** | 2.68 | 2.41 |

Stronger baselines:

| Model | A val | A test | B test | C test |
|---|---|---|---|---|
| Linear, hour of week, direct | 2.36 | 2.57 | 2.37 | 2.65 |
| Linear, hour of week, recursive | 2.34 | 2.54 | 2.36 | 2.63 |
| MLP, pooled (range of 8 settings) | 2.37–2.38 | 2.51–2.52 | 2.37–2.39 | – |

Split C, day of week: encoder-decoder 2.98 (1 seed), with `lag` 2.89 (2 seeds), MLP 2.69, linear 2.70.

**Is the gap to the MLP real?** (`analyse_dma4.py`, day of week)

- A: -1.6%, 95% interval -3.3% to +0.3% (resampling 17 weeks). The encoder-decoder wins 13 of 17 weeks.
- B: +0.4%, interval -2.0% to +2.8%. It wins 9 of 18 weeks.
- The test error of the encoder-decoder in A varies between 2.48 and 2.52 over the 3 seeds. Earlier runs gave 2.465 (1 seed) and 2.473 (2 seeds).

**Where does it win?** RMSE in L/s by type of target hour:

| | A, encoder-decoder | A, MLP | B, encoder-decoder | B, MLP |
|---|---|---|---|---|
| Working day | 2.41 | 2.44 | 2.38 | 2.36 |
| Weekend | 2.67 | 2.68 | 2.48 | 2.47 |
| Holiday | 2.88 | 3.23 | 2.40 | 2.47 |

The largest gain is on holidays, but A has only five (8, 25 and 26 December, 1 and 6 January). By month, it is ahead in December, January and March; in February the MLP is.

## 7. What we can and cannot say

**Supported:**

- Day of the week helps the LSTMs much more than the other models, in A and in B.
- For DMA 4, the encoder-decoder is the best of the three LSTM strategies in A and B.
- Centring matters for the LSTMs when the demand level drifts.
- Without the day of the week, every LSTM version loses to the MLP.

**Not supported:**

- "LSTMs are better for water demand forecasting", for these data or in general.
- That the DMA 4 result holds in other periods. DMA 4 was chosen after seeing test results, so its lead is probably flattering.
- Why the LSTM is worse with less training data. In split C both the amount of data and the period change.

**Not tried:** weather, GRU, more than one LSTM layer, a decoder that reads its own previous forecast, longer input, fine-tuning a pooled model on one DMA.

## 8. Files and how to run them

| File | Content |
|---|---|
| `prep.py` | Spreadsheets to `data/hourly.pkl` |
| `bwdf.py` | Data, windows, models, training, evaluation, baselines |
| `base.py` | Naive and linear baselines, all DMAs and splits, to `results/base.csv` |
| `run.py` | Trains one kind of model for a grid of settings |
| `analyse_dma4.py` | Encoder-decoder against MLP on DMA 4 |
| `results/` | CSV per run; the `.npz` files (error per window) are git-ignored |

The Python environment is in `/tmp/claude-0/s/298995299234/scratchpad/venv` and may disappear. To recreate it (Python 3.12, torch 2.8 with CUDA already installed):

```bash
python3 -m venv --system-site-packages ~/bwdf-venv
~/bwdf-venv/bin/pip install pandas openpyxl scikit-learn matplotlib holidays
```

To reproduce the final table, from `scripts/bwdf/`, with that Python:

```bash
python prep.py && python base.py
C="--dmas D4 --splits AB --feats none,dow --seeds 3 --tag final --save 1"
python run.py --kind encdec $C
python run.py --kind lstm $C
python run.py --kind lstm --out 1 $C                      # recursive
python run.py --kind mlp --h 256 --lr 0.001 $C
python run.py --kind mlp --out 1 --h 256 --lr 0.001 $C    # recursive
python analyse_dma4.py
```

The three LSTM jobs took under 3 minutes when run together; the MLPs take seconds.

Good to know:

- Result files by prefix: `screen_` round 1 (and the centred MLP of round 2), `run_` rounds 2 and 3, `g1_` round 4, `sp_` round 5, `pool_` round 6, `v2` round 7, `final_` final table.
- `screen_` and `run_` files come from earlier versions of the scripts, with PyTorch's own AdamW and scheduler. `screen.py` was removed; `run.py --center 0 --hol 0` does the same job, but will not give identical numbers.
- The output name contains only the tag, model, hidden size and first seed. A second grid with the same tag **overwrites** the first.
- After the clean-up, `prep.py` and `base.py` reproduced the same table and baselines exactly. The LSTM runs were not repeated.

## 9. Next steps

**Decisions needed:**

1. Is DMA 4 with the "known future" story good enough for the exercise, given the small lead and the two corrections in section 1?
2. Should the notebook show only split A, or also a second period, so that students see that the ranking changes?
3. Should the book links switch to the `_alt` notebooks in the meantime?

**My recommendation:** go ahead with DMA 4, and make the effect of the future day of the week the main message, not the ranking against the MLP. Proposed order for the notebook:

1. Look at DMA 4 and at how weekdays, weekends and holidays differ.
2. Baselines: same hour last week and linear regression.
3. MLP and LSTM without features, recursive and direct. The LSTM loses.
4. Add the day of the week to the input. The LSTM catches up.
5. Encoder-decoder: the decoder reads the day of each future hour.
6. Compare with the MLP that has the same information, over several seeds, and discuss how small the difference is.

**Before writing it:**

- Confirm the result with `nn.LSTM` and the simple training loop of the course (fixed learning rate, epochs). So far it only exists with the batched LSTM and the cosine schedule. With a lead this small, it may change.
- Check the running time on the hardware students use.
- Decide where students download the data from; `hourly.pkl` or a small CSV of DMA 4 would be enough.
- Check what a new dataset in Part 3 means for Parts 1, 2 and 4, which use the old data and pass on a shared results table.
- Follow `AGENTS.md` for the student-facing text.
