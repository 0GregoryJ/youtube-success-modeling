# YouTube Views Model and the Dollar Value of Publishing Decisions

**Authors:** Neal Sharma and Gregory Joshua

## Description

What drives YouTube views, and what are publishing decisions worth in dollars? We pull a sample of English-leaning videos from the YouTube Data API, engineer features from the title and publish time, model views with machine learning, and convert the model's predicted changes in views into revenue.

- **Data:** about 4,500 video IDs sampled from the [ScrapeExchange YouTube video dataset](https://huggingface.co/datasets/ScrapeExchange/youtube-video-821m-plus) on Hugging Face. The sample is restricted to channels in the US, GB, CA and AU with mostly-ASCII titles, as a rough proxy for English. Views, likes, duration, publish time and up to 100 comments per video come from the YouTube Data API v3.
- **Title NLP:** an emotion model (`j-hartmann/emotion-english-distilroberta-base`) scores each title for joy, sadness and surprise. Titles are also described by length, capitalization, punctuation, numbers and "how to", then clustered into 6 title styles.
- **Views model (`notebooks/video_views_model.ipynb`):** predicts `log10(views)` from information available at publish time only (category, duration, title features, posting weekday and hour, video age). Ridge, Random Forest and CatBoost are compared, then the model is used to estimate what changing one decision at a time is worth. Dollars use published YouTube RPM: $2.30 per 1,000 long-form views ([AIR Media-Tech, 300 channels](https://air.io/en/air-data-findings/youtube-monetization-statistics-2026)) and about $0.18 per 1,000 Shorts views ([Virev](https://virev.ai/blog/how-much-does-youtube-pay-per-view), [AIR Media-Tech](https://air.io/en/air-data-findings/youtube-shorts-rpm-vs-long-form-how-much-do-shorts-earn-in-2026)).
- **Comment sentiment vs views (`notebooks/youtube_comments_NLP.ipynb`):** flattens each video's sampled comments to one row per comment, scores their sentiment with an NLP model, aggregates to the video level, and relates comment sentiment to views (for example, whether high-view videos attract more negative comments).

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
3. Create a `.env` file in the repo root with a [YouTube Data API](https://developers.google.com/youtube/v3/getting-started) key:
   ```
   YOUTUBE_API_KEY=your_key_here
   ```
4. Run the full pipeline from the repo root:
   ```bash
   python src/main.py
   ```
   In order, this:
   1. Samples video IDs and pulls stats and comments from the YouTube API (`src/get_data.py`).
   2. Computes title features and loads everything into DuckDB (`src/nlp_model_title_style.py`, `src/load_tables.py`).
   3. Builds the one-row-per-video `video_analytics` table (`sql/create_analytics_table.sql`).
   4. Runs both notebooks and saves figures to `outputs/figures/`.

   The API step is the slow part: the default 5,000 videos use about 5,100 of the 10,000 free daily quota units (1 unit per video for comments, plus 1 per 50 videos for stats), and takes an hour or more. Change `N_VIDEOS` at the top of the sampling block in `src/get_data.py` to use fewer.

You can also open either notebook on its own once `data/analytics.duckdb` exists.

## Outputs

Figures are saved in [`outputs/figures/`](outputs/figures/). Numbers below are from a sample of about 4,500 videos; a fresh run will differ slightly because the API returns live view counts.

![Model comparison](outputs/figures/03_model_comparison.png)

- Views are only partly predictable from publish-time information. Random Forest is best (R² about 0.41, typical error about 7x in views, versus 13x for guessing the average). CatBoost is close behind (R² about 0.34).
- Adding `channel_id` cuts the typical error to about 5.4x (R² about 0.57), so the channel matters more than any single publishing choice. It is left out of the main model because it can't be chosen for a new video.

![Feature importance](outputs/figures/04_feature_importance.png)

- Category, duration and video age matter most. Title wording (capitalization, length, emotion) adds a little, and posting day and hour add less.

![Dollar value of decisions](outputs/figures/05_dollar_value_of_decisions.png)

- A typical video here has about 1,000 views, worth about $2.30 at long-form RPM, so decisions are small per video but add up. Per 1,000 videos, the model associates a number in the title with about -$590, an exclamation mark with about +$400, and a question mark with about +$190.
- A Short earns only about 8% as much per view as a long-form video, so it would need about 12.8x the views to break even. In this sample the model predicts a 45-second Short gets fewer views than a 10-minute video, which makes it the costliest decision in the chart.

More figures (views distribution, timing and title patterns) are in the same folder.

## Repo Structure

```
.
├── README.md
├── requirements.txt
├── .env                                 # YouTube API key (not committed)
├── data/
│   └── analytics.duckdb                 # generated database
├── src/
│   ├── main.py                          # runs the full pipeline
│   ├── get_data.py                      # samples video IDs; YouTube API: stats, titles, comments
│   ├── nlp_model_title_style.py         # title features, emotion scores, style clusters
│   ├── load_tables.py                   # loads tables into DuckDB
│   └── run_sql_transform.py             # runs the SQL below
├── sql/
│   └── create_analytics_table.sql       # builds video_analytics (one row per video, comments as a list)
├── notebooks/
│   ├── video_views_model.ipynb          # views model + dollar value of decisions
│   └── youtube_comments_NLP.ipynb       # comment sentiment vs views
└── outputs/
    └── figures/                         # PNGs from the notebooks
```

## Caveats

- **Observational only.** Feature importance and the dollar estimates describe the model, not cause and effect. Effects such as posting hour or a number in the title can reflect which kinds of videos use them.
- **Dollars are rough.** RPM figures are third-party averages, not this dataset's revenue, and vary a lot by niche and country. Most sampled videos are small, and channels need 1,000 subscribers and 4,000 watch hours to earn ad revenue, so the dollars are upper bounds for a typical video. Picking the best posting hour from a noisy curve also overstates its gain.
- **"English" is approximate.** Language metadata in the source data is almost empty, so the filter uses channel country and ASCII titles. Some non-English videos get through, and the emotion model is English-only.
- **Comments are a sample.** At most 100 top-level comments per video, taken from the API's first page ranked by relevance, not a random sample. Videos with comments disabled have none.
- **Views depend on age.** Views accumulate over time, so video age is held fixed in every comparison, and it is approximated from the newest upload in the sample, not the true collection date.
- **Times are UTC**, not each creator's local time.
- **Reproducibility.** Rerunning pulls live API counts. `.gitignore` excludes `*.csv`, `*.duckdb` and `*.keras`, so the data and database are rebuilt by running `main.py`.
