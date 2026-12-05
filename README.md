# YouTube Video Success Model

**Authors:** Neal Sharma and Gregory Joshua

## Description

Using only information known when a video is published, how well can we predict how successful it will be?

- **Data:** the Kaggle `youtube_comments_cleaned` dataset (video comments with sentiment labels), enriched with views, likes, channel, publish time and duration from the YouTube Data API v3.
- **Title NLP:** an emotion model (`j-hartmann/emotion-english-distilroberta-base`) scores each title for joy, sadness and surprise. Titles are also described by length, capitalization, punctuation, numbers and "how to", then clustered into 6 title styles.
- **Target:** a success score (0–100) = 60% view percentile + 30% like-to-view percentile + 10% average comment sentiment.
- **Models:** Ridge, Random Forest and tuned CatBoost, evaluated on a chronological train / validation / test split. `channel_id` is left out of the main model and only checked at the end.

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/0GregoryJ/youtube-sucess-modeling.git
   cd youtube-sucess-modeling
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
5. Run the main Python file to build the DuckDB database and the `video_analytics` table (calls the YouTube API and runs the title NLP model, so it takes a while):
   ```bash
   python src/main.py
   ```
6. Run `notebooks/video_sucess_model.ipynb` top to bottom (about 15 seconds). It saves all figures to `outputs/figures/`.

## Outputs

Figures are saved in [`outputs/figures/`](outputs/figures/).

**Test results** (newest 15% of videos, 635 videos):

| Model | RMSE | R² |
|-------|------|----|
| Mean baseline | 21.84 | -0.03 |
| Ridge | 18.39 | 0.27 |
| **Random Forest** | **17.16** | **0.37** |
| CatBoost (tuned) | 18.24 | 0.28 |

![Model comparison](outputs/figures/05_model_comparison.png)

- Publish-time information has modest predictive power. All models beat the baseline, and Random Forest is best. Tuned CatBoost did not beat it on about 4,200 videos.

![Permutation importance](outputs/figures/07_permutation_importance.png)

- Duration and category dominate. Title features (length, emotion, capitalization) and publish time add little.

![Partial dependence](outputs/figures/08_partial_dependence.png)

- Videos under about 1 minute are predicted much higher (about 64 vs 46). Title length and joy shift predictions by only 1–2 points.

![Channel effect](outputs/figures/09_channel_effect.png)

- Adding `channel_id` cuts RMSE from about 18.2 to 14.1 (R² 0.28 to 0.57), even though only 38% of test videos come from a channel seen in training. Much of the remaining variance is who posted the video.

More figures (target distribution, categories, timing, correlations, predictions) are in the same folder.

## Repo Structure

```
.
├── README.md
├── requirements.txt
├── .env                         # YouTube API key (not committed)
├── data/
│   ├── youtube_comments_cleaned.csv   # Kaggle input
│   └── analytics.duckdb               # generated database
├── src/
│   ├── main.py                  # runs the full data pipeline
│   ├── get_stats.py             # YouTube API: views, likes, channel, duration, publish time
│   ├── nlp_model_title_style.py # title features, emotion scores, style clusters
│   ├── load_tables.py           # loads tables into DuckDB
│   └── run_sql_transform.py     # runs the SQL below
├── sql/
│   └── create_analytics_table.sql     # builds video_analytics + success score
├── notebooks/
│   └── video_sucess_model.ipynb       # EDA, models, importance, figures
└── outputs/
    └── figures/                       # PNGs from the notebook
```

## Caveats

- **Observational only.** Feature importance and partial dependence describe the model, not cause and effect.
- **Small, biased sample.** About 4,200 videos from about 1,300 channels, all of which have comments in the Kaggle dataset. Education and News make up about 70% of them.
- **Success score depends on video age.** Views and likes are cumulative, and video ages fall into two clusters (likely separate collection periods). Age is approximated from the newest upload, not the real collection date.
- **Hidden or removed data.** Videos with deleted, private or hidden-count stats are dropped or have missing values.
- **Times are UTC**, not each creator's local time.
- **Reproducibility.** Rerunning `main.py` pulls live API counts, which will differ from ours. `.gitignore` excludes `*.csv`, so the input data is not committed.
- **Housekeeping.** `src/video_sucess_model.py` is an unused placeholder, and "sucess" is misspelled in both filenames.
