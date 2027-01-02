# ILI, ARI and COVID forecasts for Europe

Weekly forecasts of influenza-like illness (ILI) and acute respiratory infection (ARI), as doctor visits per 100,000 people, for the
[RespiCast hub](https://github.com/european-modelling-hubs/RespiCast-SyndromicIndicators) of the ECDC: up to 35 European countries and UK nations,
four weeks, as 23 quantiles. Also weekly COVID hospital admissions for the sister hub
[RespiCast-Covid19](https://github.com/european-modelling-hubs/RespiCast-Covid19), for the countries that report them (six in January 2027); see
[below](#covid-hospital-admissions). Model name in both: `kawrydav-blend`. It is a sister of
[flusight-locale-models](https://github.com/kawrydav/flusight-locale-models), [covid-locale-models](https://github.com/kawrydav/covid-locale-models),
[rsv-locale-models](https://github.com/kawrydav/rsv-locale-models) and [canada-locale-models](https://github.com/kawrydav/canada-locale-models).

**Status:** new. First forecast of ILI and ARI: the round of December 30, 2026. COVID admissions: planned from the round of January 6, 2027.

## How the forecast works

1. **Data** (`data.py`). The numbers in the hub's own dated copies, as published before the deadline day, back to 2014. A country is forecast if its
   newest number is at most three weeks older than the first week to forecast. March 2020 to June 2021 is never learned from.
2. **National numbers** (`national.py`). The hub's data ends about ten days before a round closes, but some countries publish the following week, the
   first one to forecast, before the deadline: Bulgaria, Czechia and Slovakia by Tuesday, France usually on Wednesday evening. England's newest weeks
   often reach the hub late. We read these public numbers directly. If the first week is already published, our forecast for it is that number with
   a range for later corrections (France's first numbers fall by about 9%), and the next weeks start from there. A source that cannot be read, or that no
   longer agrees with the hub in the weeks both have, is left out. Any team could do this; the hub could even things out by collecting these numbers itself.
3. **Later changes** (`revisions.py`). Many countries change their newest numbers afterwards, often in the same way each time: Cyprus's first numbers are
   usually raised by about half. Each country's usual change is learned from the hub's dated copies, and the newest numbers are corrected by it. For Cyprus the ECDC's rates by age show which totals are still
   incomplete (visits by children seem to be reported late), and only those are raised.
4. **Holidays** (`holiday.py`). Doctors' offices close around Christmas and New Year, so reported visits fall. Each country's fall per closed weekday
   is learned from its earlier years, taken out before the models see the numbers, and put back into the forecast.
5. **A common scale** (`model.py`). Countries count visits very differently: Malta reports over 10,000 per 100,000 in weeks when England reports 30.
   Each country's numbers are rescaled so that 100 is its own 95th percentile so far.
6. **Three models** predict the growth from the newest number, each learning from all countries' ILI and ARI together:
   - a **ridge regression**, whose weights then move toward a country's own as far as its past supports;
   - **quantile trees** (LightGBM);
   - a small **neural network** (`network.py`, PyTorch), trained on all countries, then a little more on each country alone; the average of 8 random starts.
7. **The average** of the three, quantile by quantile on the log scale, is the forecast. If PyTorch is missing, the other two go on alone and the job reports it.

We also tried lab test results, age groups and US states' numbers. None of them made the forecasts better, so they are not used.

## No ready-made forecasting models

We do not use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they are. These forecasts are meant to
come from our own choice and combination of data, clues, corrections and models, all trained here on data about respiratory viruses.

## How good it is

Backtest with the numbers as published before each deadline. Error (weighted interval score) relative to the hub's baseline, lower is better; the hub's
ensemble in brackets:

| | ILI, visits | ILI, log scale | ARI, visits | ARI, log scale |
|---|---|---|---|---|
| past year | **0.73** (0.82) | **0.56** (0.67) | **0.69** (0.97) | **0.55** (0.72) |
| since October 2026 | **0.75** (0.78) | **0.49** (0.49) | **0.71** (0.78) | **0.56** (0.60) |

This table is without the correction for later changes, which cut the ARI error of the past year by a further 13% (mostly in Cyprus; ILI 1%), and without
the national numbers. With those, the error over all four weeks fell by about 30% for England's ILI and 35% for France, in 52 and 58
past rounds. The other countries' numbers could not be tested on past rounds.

Expect live results to be worse: this is a backtest, and this version was chosen by looking at those rounds. The ranges are a little too narrow (the 80%
range held the outcome 77-78% of the time). Known weak spot: ARI forecasts made in the weeks after the holidays got worse with the holiday step.

## COVID hospital admissions

`covid.py` uses the same common scale and the same three models, learned from all countries' admissions together. What is different:

- **Later changes matter more.** Poland's first numbers are often only a third of the final ones. Each country's usual change is learned from the hub's dated copies.
  A number is compared with what it was when its week was nine weeks old, so that a one-time cut of old numbers (Ireland, November 2025) is not taken for a habit.
- **Wider ranges** for countries whose later changes vary a lot.
- **Missing reports:** if a number falls to a quarter or less of the last good one, although the share of positive tests doesn't fall like that, most reports are
  probably still missing. It is then replaced by the number halfway between the last good one and the one the tests suggest, with a much wider range. Poland published 2, 5
  and 7 for December 2026 after 57 in the last week of November. In the past data, the check replaces 50 of 1,113 numbers, 11 of them wrongly (all with 6 admissions or fewer).
- **Lab tests:** the trees and the network also see how the share of positive tests changed over the past seven weeks.
- **No time of year**, as COVID also comes in summer, and no holiday step.

We also tried adding US states' admissions to the training. They made the forecasts of the past year worse, so they are not used.

Error relative to the hub's baseline in the backtest, lower is better; the hub's ensemble in brackets:

| | admissions | log scale |
|---|---|---|
| October 2024 to December 2026 | **0.83** (0.99) | 0.84 (**0.79**) |
| past year | **0.76** (0.89) | **0.69** (0.77) |
| since October 2026 | **0.70** (0.89) | **0.51** (0.74) |

The step for later changes was improved after looking at these rounds once, so live results will probably be worse. The check for missing reports was added later and is not in the table: in 32 past rounds it lowered the error by 1%, and by 13% on the log scale. Weak spot: Lithuania, where the forecasts
were slightly worse than the baseline.

## Use

Needs Python 3.11 or newer.

    pip install -e ".[dev,network]"
    python -m localerespicast forecast     # download the data and write this week's file to forecasts/
    python -m localerespicast.covid forecast   # the same for COVID admissions, to forecasts/covid/
    pytest                                 # run the tests

## Weekly forecasts

The hub's data arrives Friday to Monday, and rounds close on Wednesday at 23:59 Central European time. From Tuesday afternoon, GitHub runs
`python -m localerespicast weekly` every hour (`.github/workflows/weekly.yml`). Once the new data is out it saves a forecast to `forecasts/`
and sends it to the hub as a pull request from the fork named in `settings.toml`. On Wednesday evening it
replaces that forecast if national institutes have published more numbers since. If the hub gets no new data in a week, as around New Year, the
forecast is made on Wednesday evening from older numbers. COVID admissions follow the same plan. This needs a GitHub token with
`public_repo` access, saved as the repository secret `RESPICAST_PR_TOKEN`.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`record.py`): the version of the code, all settings, the software
versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed. The inputs themselves are not copied there.

## Data and license

- **Data:** the RespiCast hub's target data, from the ECDC's [ERVISS](https://erviss.org/) and the WHO's
  [FluID](https://www.who.int/teams/global-influenza-programme/surveillance-and-monitoring/fluid). Downloaded at each run and not stored here, except
  `localerespicast/cyprus_completeness.csv`: Cyprus's ARI totals in the ECDC's [dated copies](https://github.com/EU-ECDC/Respiratory_viruses_weekly_data).
  Dataset provided by ECDC based on data provided by public health authorities, scientific institutes or health care providers in the relevant
  reporting countries and/or by WHO ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Changes made: only Cyprus's recent totals are kept,
  multiplied by 1,000 as in the hub, with our own mark of which look incomplete.
- **COVID admissions** from the RespiCast-Covid19 hub's target data and **lab tests** from the ECDC's dated copies, both ERVISS: same credit and license as
  above, only read at each run and not stored here. Changes made: shares of positive tests calculated from the counts.
- **National numbers**, also only read at each run and not stored here: UK Health Security Agency (contains public sector information licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)); réseau Sentinelles, IPLESP (INSERM/Sorbonne
  Université), https://www.sentiweb.fr/; [NCIPD](https://grippe.gateway.bg/) (Bulgaria); [ÚVZ SR](https://www.uvzsr.sk/) (Slovakia);
  [SZÚ](https://szu.gov.cz/) (Czechia); [AGES](https://www.ages.at/) (Austria).
- **Forecasts** in `forecasts/` and those sent to the hub are released under CC-BY-4.0.
- **Code:** Copyright (c) 2026 kawrydav, released under the [MIT License](LICENSE).
