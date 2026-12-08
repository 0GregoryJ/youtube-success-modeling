# YouTube Video Success Model

**Authors:** Neal Sharma and Gregory Joshua

## Description

Using only information known when a video is published, how well can we predict how successful it will be?

- **Data:** the Kaggle `youtube_comments_cleaned` dataset (about 1M video comments with sentiment labels), enriched with views, likes, channel, publish time and duration from the YouTube Data API v3.
- **Comment sentiment (our own NLP model):** we train a GRU text classifier on the Kaggle sentiment labels and use *its* predictions, not the Kaggle labels, as the comment sentiment in this project. It scores every comment as Negative, Neutral or Positive and saves them to `data/youtube_comments_with_nlp.csv` as the `nlp_sentiment` column, which replaces `Sentiment`. Per-video average comment sentiment is computed from these predictions.
- **Title NLP:** an emotion model (`j-hartmann/emotion-english-distilroberta-base`) scores each title for joy, sadness and surprise. Titles are also described by length, capitalization, punctuation, numbers and "how to", then clustered into 6 title styles.
- **Target:** a success score (0–100) = 60% view percentile + 30% like-to-view percentile + 10% average comment sentiment (from our GRU model's predictions).
- **Models:** Ridge, Random Forest and tuned CatBoost, evaluated on a chronological train / validation / test split. `channel_id` is left out of the main model and only checked at the end.

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/0GregoryJ/youtube-success-modeling.git
   cd youtube-success-modeling
   ```
2. Install dependencies (Python 3.14 was used):
   ```bash
   pip install -r requirements.txt
   ```
3. Put the Kaggle file at `data/youtube_comments_cleaned.csv`.
4. Create a `.env` file in the repo root with your YouTube API key:
   ```
   YOUTUBE_API_KEY=your_key_here
   ```
5. Run the full pipeline from the repo root:
   ```bash
   python src/main.py
   ```
   In order, this:
   1. Trains the comment sentiment GRU and writes `data/youtube_comments_with_nlp.csv` (`notebooks/youtube_comments_NLP.ipynb`, about 10–15 minutes on CPU).
   2. Calls the YouTube API and runs the title emotion model, then loads everything into DuckDB (needs the API key; takes a while).
   3. Builds the `video_analytics` table with the SQL transform.
   4. Trains the success models and saves the figures to `outputs/figures/` (`notebooks/video_success_model.ipynb`, under a minute).

   You can also run either notebook on its own. The comment sentiment notebook has to run before the SQL step, because the SQL reads `nlp_sentiment`.

## Outputs

Figures are saved in [`outputs/figures/`](outputs/figures/).

**Comment sentiment model** (GRU, 50,000 held-out comments): 68.3% accuracy, macro F1 0.68, versus about 33% for guessing. Neutral is hardest (F1 0.63); Negative and Positive score 0.69 and 0.73. Predictions across all comments split roughly 37% Negative, 32% Neutral and 31% Positive.

**Success model test results** (newest 15% of videos, 635 videos):

| Model | RMSE | R² |
|-------|------|----|
| Mean baseline | 21.83 | -0.03 |
| Ridge | 18.24 | 0.28 |
| **Random Forest** | **17.25** | **0.36** |
| CatBoost (tuned) | 17.94 | 0.31 |

![Model comparison](outputs/figures/05_model_comparison.png)

- Publish-time information has modest predictive power. All models beat the baseline, and Random Forest is best. Tuned CatBoost did not beat it on about 4,200 videos.

![Permutation importance](outputs/figures/07_permutation_importance.png)

- Category and duration dominate. Title features (length, emotion, capitalization) and publish time add little.

![Partial dependence](outputs/figures/08_partial_dependence.png)

- Videos under about 1 minute are predicted much higher (about 64 vs 45). Title length and joy shift predictions by only about 2 points.

![Channel effect](outputs/figures/09_channel_effect.png)

- Adding `channel_id` cuts RMSE from about 17.9 to 14.3 (R² 0.31 to 0.56), even though only 38% of test videos come from a channel seen in training. Much of the remaining variance is who posted the video.

**Views and dollar value.** A second CatBoost model predicts `log10(views)` (test R² about 0.27, typical error about 5x). We change one decision at a time and convert the change in predicted views to revenue using YouTube RPM: $2.30 per 1,000 long-form views ([AIR Media-Tech, 300 channels](https://air.io/en/air-data-findings/youtube-monetization-statistics-2026)) and about $0.18 per 1,000 Shorts views ([Virev](https://virev.ai/blog/how-much-does-youtube-pay-per-view), [AIR Media-Tech](https://air.io/en/air-data-findings/youtube-shorts-rpm-vs-long-form-how-much-do-shorts-earn-in-2026)).

![Dollar value of decisions](outputs/figures/11_decision_dollar_value.png)

- For a typical video (about 650k views, about $1,500 of long-form revenue): posting on Sunday vs Monday is worth about +$190, "how to" in the title about +$90, a number in the title about +$57, and an exclamation mark about -$44.
- A Short is predicted to get about 3x the views of a 10-minute video, but a Short view pays about 8% as much, so it earns about $1,100 less unless it gets 12.8x the views.
- These are rough, observational estimates; RPM varies a lot by niche and audience.

More figures (target distribution, categories, timing, correlations, predictions, views model) are in the same folder.

## Repo Structure

```
.
├── README.md
├── requirements.txt
├── .env                                   # YouTube API key (not committed)
├── data/
│   ├── youtube_comments_cleaned.csv       # Kaggle input
│   ├── youtube_comments_with_nlp.csv      # generated: same data, Sentiment -> our nlp_sentiment
│   ├── sentiment_gru.keras                # generated: trained comment sentiment model
│   └── analytics.duckdb                   # generated database
├── src/
│   ├── main.py                            # runs the full pipeline
│   ├── get_stats.py                       # YouTube API: views, likes, channel, duration, publish time
│   ├── nlp_model_title_style.py           # title features, emotion scores, style clusters
│   ├── load_tables.py                     # loads tables into DuckDB
│   └── run_sql_transform.py               # runs the SQL below
├── sql/
│   └── create_analytics_table.sql         # builds video_analytics + success score
├── notebooks/
│   ├── youtube_comments_NLP.ipynb         # trains the comment sentiment GRU, writes nlp_sentiment
│   └── video_success_model.ipynb          # EDA, models, importance, figures
└── outputs/
    └── figures/                           # PNGs from the success model notebook
```

## Caveats
- **Observational only.** Feature importance, partial dependence and the dollar estimates describe the model, not cause and effect. RPM figures are third-party averages, not this dataset's actual revenue.
- **Small, biased sample.** About 4,200 videos from about 1,300 channels, all of which have comments in the Kaggle dataset. Education and News make up about 70% of them.
- **Success score depends on video age.** Views and likes are cumulative, and video ages fall into two clusters (likely separate collection periods). Age is approximated from the newest upload, not the real collection date.
- **Hidden or removed data.** Videos with deleted, private or hidden-count stats are dropped or have missing values.
- **Times are UTC**, not each creator's local time.
- **Reproducibility.** Rerunning `main.py` pulls live API counts, which will differ from ours. `.gitignore` excludes `*.csv` and `*.duckdb`, so the input data, generated CSV and database are not committed. Running `main.py` end to end takes a while (model training plus API calls).
