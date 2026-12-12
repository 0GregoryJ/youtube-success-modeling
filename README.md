# YouTube Views: Publishing Decisions and Comment Sentiment

**Authors:** Neal Sharma and Gregory Joshua

We sampled about 4,500 English-leaning YouTube videos (43,800 comments) and asked two questions:

1. **Which publishing decisions maximize views and revenue?** A model predicts views from publish-time information only, and the predicted change in views is converted to dollars.
2. **How do comments change as videos get more popular?** A sentiment model scores comments, and the results are compared across view levels.

## Results

Figures are in [`outputs/figures/`](outputs/figures/).

### 1. What decisions maximize revenue? (`notebooks/video_views_model.ipynb`)

The model predicts `log10(views)` from category, duration, title features (length, capitalization, `!`, `?`, numbers, emotion), posting weekday and hour, and video age. Random Forest is best (R² 0.41, typical error 7x in views versus 13x for the average). Adding the channel raises R² to 0.57, so who posts matters more than any single choice.

![Dollar value of decisions](outputs/figures/05_dollar_value_of_decisions.png)

The typical video here has about 1,000 views, worth about $2.30. Estimated value of changing one decision, per 1,000 videos:

| Decision | Views | Value per 1,000 videos |
|---|---|---|
| Post at 18:00 UTC instead of 00:00 UTC | +64% | +$1,482 |
| Post on Wednesday instead of Monday | +22% | +$499 |
| Add an exclamation mark to the title | +17% | +$396 |
| Put a number in the title | -26% | -$594 |
| Make it a 45 s Short instead of a 10-minute video | -34% | -$2,184 |

A Short view pays about 8% of a long-form view, so a Short needs about 12.8x the views to break even.

![Median views and revenue by video length](outputs/figures/10_duration_curve.png)

Using actual views by video length, 10 to 20 minute videos have the highest median views (about 2,300, versus about 460 at 1 to 3 minutes). That is about $5,300 per 1,000 videos, versus about $1,100 at 1 to 3 minutes. This is descriptive and not adjusted for category or age.

### 2. How do comments change with popularity? (`notebooks/youtube_comments_NLP.ipynb`)

A GRU trained on 500,000 labeled comments classifies each comment as Negative, Neutral or Positive (68% accuracy; a TF-IDF + logistic regression baseline scores 69%). It scores each video's sampled comments (up to 100). The results below use the 588 videos with at least 20 sampled comments.

![Sentiment by view tier](outputs/figures/06_sentiment_by_view_tier.png)

- **Bigger videos get more negative, less positive comments.** From the lowest to the highest third of videos by views, negative comments rise from 15% to 20.5% and positive fall from 47% to 35%.
- **Liked videos get kinder comments.** Videos in the top quarter of likes per view have 50% positive comments, against 32% in the bottom quarter. The link holds after controlling for views.
- **Arguments are negative.** Comments with 11 or more replies are 44% negative, against 17% for comments with no replies.

![Sentiment by reply depth](outputs/figures/09_sentiment_by_reply_depth.png)

The comments notebook also saves figures for likes per view and for comment likes (`07`, `08`), and the views notebook saves model and feature-importance figures (`01`-`04`).

## How to Run

```bash
git clone https://github.com/0GregoryJ/youtube-success-modeling.git
cd youtube-success-modeling
pip install -r requirements.txt   # Python 3.14 was used
```

1. Download the [Kaggle sentiment dataset](https://www.kaggle.com/datasets/amaanpoonawala/youtube-comments-sentiment-dataset) and save it as `data/youtube_comments_cleaned.csv` (not in git).
2. Create `.env` in the repo root with `YOUTUBE_API_KEY=your_key` ([get a key](https://developers.google.com/youtube/v3/getting-started)).
3. Run `python src/main.py` from the repo root.

`main.py` samples video IDs, pulls stats and comments from the YouTube Data API, computes title features, builds the one-row-per-video `video_analytics` table in DuckDB, then runs both notebooks and saves figures to `outputs/figures/`. The API step uses about 5,100 of the 10,000 free daily quota units and takes an hour or more (set `N_VIDEOS` in `src/get_data.py` to use fewer). Training the sentiment model adds 10-15 minutes. Keep the computer awake while it runs.

## Data and Methods

**Data**
- **Videos (analysis data):** about 4,500 video IDs sampled evenly across 40 row groups of the [ScrapeExchange YouTube dataset](https://huggingface.co/datasets/ScrapeExchange/youtube-video-821m-plus), keeping only channels in the US, GB, CA and AU with at least 95% ASCII titles (a rough English filter). The YouTube Data API v3 then supplies views, likes, category, duration, publish time and up to 100 top-level comments per video.
- **Labeled comments (training data):** the [YouTube Comments Sentiment Dataset](https://www.kaggle.com/datasets/amaanpoonawala/youtube-comments-sentiment-dataset) on Kaggle, about 1.35 million comments labeled Negative, Neutral or Positive. We train on a random 500,000-comment sample. It is not in git; download it and save it as `data/youtube_comments_cleaned.csv`.
- **Final table:** `video_analytics` in DuckDB has one row per video, with the comments stored as a list.

**Title features**
- `j-hartmann/emotion-english-distilroberta-base` scores each title for joy, sadness and surprise.
- Hand-built features: title length, uppercase share, `!` and `?` counts, contains a number, contains "how to". KMeans groups titles into 6 styles.

**Views model**
- **Target and inputs:** `log10(views)` from publish-time information only: category, duration, title features and style, posting weekday and hour (UTC). Video age is a control only. Comments and likes are excluded, and `channel_id` is used only in a comparison model.
- **Models:** a mean baseline, Ridge, Random Forest (300 trees) and CatBoost (600 iterations, depth 6, early stopping, averaged over 5 seeds). Evaluation is on a random 20% test split.
- **Without video age:** every model is refit without `video_age_days`, since it is not known or chosen at publish time (R² for Random Forest falls from 0.41 to 0.34, but the top features and decision effects hold; `outputs/figures/12_without_video_age.png`).
- **Importance and dollars:** permutation importance on the test set. Each decision is then changed on its own in the CatBoost predictions, and the change in views times the RPM gives the dollar value.

**Comment sentiment model**
- **Model:** a GRU (10,000-word vocabulary, 64-dimension embeddings, 64 units, 3-class softmax) trained on 80% of the sample, with 10% for early stopping and 10% for testing. A TF-IDF (1-2 word) + logistic regression baseline is trained on the same split.
- **Scoring:** the GRU gives each YouTube comment class probabilities, and the score is P(positive) - P(negative).
- **Analysis:** per-video sentiment shares for the 588 videos with at least 20 comments, split into low, mid and high thirds by views. Spearman correlations (also controlling for views) relate sentiment to likes per view, and Kruskal-Wallis tests compare the tiers. Comment likes and replies are compared as within-video percentiles, so popular videos don't dominate.

**Dollars:** $2.30 per 1,000 long-form views ([AIR Media-Tech](https://air.io/en/air-data-findings/youtube-monetization-statistics-2026)) and $0.18 per 1,000 Shorts views ([Virev](https://virev.ai/blog/how-much-does-youtube-pay-per-view)).

## Repo Structure

```
├── src/
│   ├── main.py                    # runs the full pipeline
│   ├── get_data.py                # samples IDs; YouTube API pulls
│   ├── nlp_model_title_style.py   # title features and emotion scores
│   ├── load_tables.py             # loads tables into DuckDB
│   └── run_sql_transform.py       # runs the SQL below
├── sql/create_analytics_table.sql # builds video_analytics (comments as a list per video)
├── notebooks/
│   ├── video_views_model.ipynb    # views model + dollar value of decisions
│   └── youtube_comments_NLP.ipynb # comment sentiment vs views
├── data/                          # generated database and CSVs (not committed)
└── outputs/figures/               # PNGs from the notebooks
```

## Caveats

- **Associations, not causes.** The model describes this sample. Posting hour or a number in the title may just reflect what kind of videos use them. The best-hour gain is probably overstated because it is picked from a noisy curve.
- **Dollars are upper bounds.** RPM figures are third-party averages. Most sampled videos are small, and channels need 1,000 subscribers and 4,000 watch hours to earn ad revenue.
- **Comment labels are predicted.** The model is trained on a different comment source, and it labels only 18% of YouTube comments negative against 34% in its training data. Trust the differences between groups more than the absolute shares.
- **Comments are a sample.** At most 100 per video, in API order, and about half the videos have none. Total comment counts are not stored, so engagement uses likes per view.
- **Language is approximate.** Some non-English videos pass the filter, and the emotion model is English-only.
- **Other.** Hours are UTC, and view counts are live, so a rerun gives slightly different numbers.
