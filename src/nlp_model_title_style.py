"""
Run NLP model to engineer video title features.

Result: a DataFrame variable "video_title_styles" that
has one row per video with video_id and 10 engineered features.
"""

import pandas as pd
from pathlib import Path
from transformers import pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Title clustering config
N_CLUSTERS = 6
RANDOM_STATE = 42
BATCH_SIZE = 32
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# Get base data
ROOT_DIR = Path(__file__).resolve().parent.parent
base_data_file = ROOT_DIR / "data" / "youtube_comments_cleaned.csv"
base_data = pd.read_csv(base_data_file)

# 1. Keep only video_id and video_title, one nonempty title per video
base_data = (
    base_data[['VideoID', 'VideoTitle']]
    .rename(columns={'VideoID': 'video_id'})
    .rename(columns={'VideoTitle': 'video_title'})
)

videos = (
    base_data
    .dropna(subset=["video_id", "video_title"])
    .copy()
)

videos["video_title"] = videos["video_title"].str.strip()

videos = (
    videos[videos["video_title"] != ""]
    .drop_duplicates(subset="video_id")
    .reset_index(drop=True)
)

titles = videos["video_title"]

# 2. Extract structural title features
structural_features = pd.DataFrame({
    "title_length": titles.str.len(),
    "word_count": titles.str.split().str.len(),
    "uppercase_ratio": titles.apply(
        lambda t: sum(c.isupper() for c in t)
        / max(sum(c.isalpha() for c in t), 1)
    ),
    "exclamation_count": titles.str.count("!"),
    "question_count": titles.str.count(r"\?"),
    "contains_number": titles.str.contains(r"\d").astype(int)
})

# 3. Extract linguistic features
linguistic_features = pd.DataFrame({
    "contains_how_to": titles.str.contains(
        r"\bhow to\b",
        case=False
    ).astype(int)
})

# 4. Extract emotional title features using pretrained NLP model
emotion_classifier = pipeline(
    "text-classification",
    model=EMOTION_MODEL,
    top_k=None
)

emotion_results = emotion_classifier(
    titles.tolist(),
    batch_size=BATCH_SIZE,
    truncation=True
)

emotion_features = pd.DataFrame([
    {
        f"{emotion['label']}_score": emotion["score"]
        for emotion in result
    }
    for result in emotion_results
])

# 5. Combine and standardize features for clustering
clustering_features = pd.concat(
    [structural_features, emotion_features],
    axis=1
)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(clustering_features)

# 6. Cluster titles by structural and emotional similarity
cluster_model = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=10
)

videos["video_title_style"] = cluster_model.fit_predict(
    scaled_features
)

# 7. Combine and select final title features
title_features = pd.concat(
    [
        videos[["video_id", "video_title_style"]],
        structural_features,
        linguistic_features,
        emotion_features
    ],
    axis=1
)

title_features = title_features[[
    "video_id",
    "video_title_style",
    "title_length",
    "uppercase_ratio",
    "exclamation_count",
    "question_count",
    "contains_number",
    "contains_how_to",
    "joy_score",
    "sadness_score",
    "surprise_score"
]]

# 8. Produce final DataFrame with one row per video
video_title_styles_df = (
    base_data[["video_id"]]
    .dropna()
    .drop_duplicates()
    .merge(
        title_features,
        on="video_id",
        how="left"
    )
    .reset_index(drop=True)
)

video_title_styles_df["video_title_style"] = (
    video_title_styles_df["video_title_style"].astype("Int64")
)