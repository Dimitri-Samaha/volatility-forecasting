# Checks of extreme prices

[Documentation index](README.md) | [Project README](../README.md)

The Parkinson part of the main target squares the range of the day, so **one wrong High or Low would distort the target of every model**. This page explains how extreme prices were detected and checked, and what was decided.

Code: `find_extreme_wicks`, `clip_to_body` and `apply_known_corrections` in [`src/volforecast/data.py`](../src/volforecast/data.py). Notebook: [`03_data_checks.ipynb`](../notebooks/03_data_checks.ipynb). Tests: [`tests/test_data_checks.py`](../tests/test_data_checks.py).

## Detection: the wick

The **body** of a day is the interval between Open and Close. The **wick** is how far High (or Low) goes beyond the body:

- upper wick = $100\,\ln(H / \max(O, C))$, lower wick = $100\,\ln(\min(O, C) / L)$, in percent.

A huge wick with a small close to close move means the price went far and came back. Two explanations: a real but brief event, or a wrong print.

**Rule.** A day is *flagged* when its largest wick is at least **8%**. It is *suspect* when it is flagged and its **volume ratio** (volume over the median volume of the 60 previous days) is below 1.3. The volume is an independent signal: a real event creates volume, a wrong print does not.

The rule flags **24 asset days on 15 dates** out of about 50,000 asset days. The thresholds were chosen from the distribution of wicks, not tuned to obtain a result.

## Verification

Sources confirm that a day was extreme; they cannot confirm the exact High or Low of one stock. The evidence therefore has two parts: the **event** (a source when one was found) and the **volume ratio**.

| Date | Assets | What happened | Verdict |
|---|---|---|---|
| 2008-09-15 | JPM | Lehman Brothers bankruptcy day | Real |
| 2008-09-19 | JPM | Ban on short selling of financial stocks, stocks soar ([NPR](https://www.npr.org/2008/09/19/94796396/sec-temporarily-bans-some-short-selling)) | Real |
| 2008-10-08 | JPM | Volatile session ([Spokesman-Review](https://www.spokesman.com/stories/2008/oct/08/race-for-the-exits/)) | Plausible |
| 2008-10-10 | CAT, NEE, XOM | Record intraday swing of the Dow, about 1,019 points ([Guinness](https://guinnessworldrecords.com/world-records/89927-largest-intra-day-points-swing-on-the-dow-jones-industrial-average)) | Real |
| 2008-10-16 and 17 | AAPL | Market in turmoil, volume 2.1 to 2.4 times normal | Plausible |
| 2008-11-21 | JPM | Violent rebound day after a -19.7% day ([Midgard Finance](https://www.midgardfinance.com/2008/2008-11-21/)) | Plausible |
| **2008-11-25** | **PG** | **No event found. Low 16% below the body, close -2.3%, SPY +0.7%, volume 1.0 times normal** | **Suspect: probably a wrong Low** |
| 2009-01-16 | JPM | Bank stocks fall on Citigroup and Bank of America results ([CNN Money](https://money.cnn.com/2009/01/16/news/banks.swoon.fortune/index.htm)) | Real |
| 2009-03-09 | JPM | Closing low of the S&P 500 ([Benzinga](https://feeds2.benzinga.com/general/education/22/03/20077767/this-day-in-market-history-s-p-500s-lowest-closing-price-of-the-great-recession)) | Plausible |
| 2010-05-06 | AAPL, PG, XOM | Flash crash: PG falls about 37% in minutes ([SEC](https://www.sec.gov/news/testimony/2010/ts052010mls.htm)); the quote may have been a misprint ([CNN](https://money.cnn.com/2010/05/06/markets/procter_and_gamble_stock/index.htm)) | Real event, brief and possibly erroneous extreme print |
| 2015-08-24 | JNJ, JPM | Chaotic open, 1,278 limit up limit down halts ([SEC](https://SEC.gov/marketstructure/research/equity_market_volatility.pdf)) | Real |
| 2020-03-12, 13, 16 | PG, CAT, NEE, XOM | Covid crash days, several assets flagged together | Real |

23 of the 24 flagged asset days fall on a date with a documented or plausible market event and a high volume (1.7 to 4.5 times normal). One does not.

## Decisions

1. **Raw files are never modified.**
2. **Real days are kept**, including the extreme ones (2008, 2010, 2015, 2020). They are what a volatility model has to face; cleaning them would hide the problem.
3. **The one suspect day is corrected**: PG on 2008-11-25 has its High and Low replaced by the top and the bottom of the body (`apply_known_corrections`, list in `KNOWN_BAD_PRINTS`), on a copy of the data. It is a judgement on the balance of the evidence (normal volume, no event, flat market, normal neighbouring days), **not a proof**: there is no second price source. Effect: the daily variance of that day falls from 139 to 4.5 (units of 1e-4), against 5.5 for its squared return, and the mean 22 day target on the 22 dates before it falls by 40%. The correction is undone by deleting one line of `KNOWN_BAD_PRINTS`.
4. **The flash crash of PG (2010-05-06) is kept.** It is a real event, but very brief. It weighs 8.6% of the whole variance of PG in the main target, and it is the reason why the autocorrelation of PG's target is 0.07 against 0.3 to 0.6 for the other assets: it rises to 0.46 once that single day is neutralized. Correcting the suspect day does not change it. PG results are therefore reported with and without that day (see [baselines.md](baselines.md)); there the conclusion for PG flips on that single day.

## Limits

- The check detects large wicks. A wrong price of moderate size, or a wrong Open or Close, would not be flagged.
- Volume is Yahoo's volume; the independent evidence is therefore partial.
