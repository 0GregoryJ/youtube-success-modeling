"""
Uses the YouTube v3 API to get likes, views, and additional
video metadata for each video in the youtube_comments_cleaned
dataset from Kaggle.

Loops in batches of 50 as per the API guidelines. Uses VideoID.
"""

import os
import pandas as pd
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Config
ROOT_DIR = Path(__file__).resolve().parent.parent

base_data_path = ROOT_DIR / "data" / "youtube_comments_cleaned.csv"
base_data = pd.read_csv(base_data_path)

API_KEY = str(os.environ.get("YOUTUBE_API_KEY"))
API_URL = "https://www.googleapis.com/youtube/v3/videos"

# Extract unique, non-null video IDs to avoid redundant API calls
unique_video_ids = base_data["VideoID"].dropna().unique().tolist()

stats_rows = []
batch_size = 50  # YouTube API allows up to 50 IDs per request

# Fetch statistics and metadata in batches of 50
for i in range(0, len(unique_video_ids), batch_size):
    batch_ids = unique_video_ids[i : i + batch_size]

    params = {
        "part": "statistics,snippet,contentDetails",
        "id": ",".join(batch_ids),
        "key": API_KEY,
    }

    response = requests.get(API_URL, params=params)
    if not response.ok:
        print("Status:", response.status_code)
        print("Response:", response.text)
    response.raise_for_status()
    data = response.json()

    # Missing statistics are left as None rather than 0.
    # Deleted/private videos are not returned at all.
    for item in data.get("items", []):
        stats = item.get("statistics", {})
        snippet = item.get("snippet", {})
        content_details = item.get("contentDetails", {})

        stats_rows.append(
            {
                "VideoID": item["id"],
                "likes": int(stats["likeCount"]) if "likeCount" in stats else None,
                "views": int(stats["viewCount"]) if "viewCount" in stats else None,
                "channel_id": snippet.get("channelId"),
                "category_id": snippet.get("categoryId"),
                "published_at": snippet.get("publishedAt"),
                "duration_seconds": (
                    int(pd.Timedelta(content_details["duration"]).total_seconds())
                    if content_details.get("duration")
                    else None
                ),
            }
        )

# Final DataFrame
video_stats_df = pd.DataFrame(
    stats_rows,
    columns=[
        "VideoID",
        "likes",
        "views",
        "channel_id",
        "category_id",
        "published_at",
        "duration_seconds",
    ]
).astype({
    "likes": "Int64",
    "views": "Int64",
    "channel_id": "string",
    "category_id": "string",
    "duration_seconds": "Int64",
})

video_stats_df["published_at"] = pd.to_datetime(
    video_stats_df["published_at"],
    utc=True
)