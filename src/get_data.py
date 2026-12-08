"""
Uses the YouTube v3 API to get likes, views, and additional
video metadata for a sample of N_VIDEOS videos taken from the
ScrapeExchange YouTube video parquet on Hugging Face.

Loops in batches of 50 as per the API guidelines. Uses VideoID.

Also pulls a sample of up to 100 top-level comments per video
(commentThreads.list), exposed as the comments_df DataFrame.
"""

import os
import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Config
ROOT_DIR = Path(__file__).resolve().parent.parent
API_KEY = str(os.environ.get("YOUTUBE_API_KEY"))
API_URL = "https://www.googleapis.com/youtube/v3/videos"

# Sample video IDs from the (14 GB) ScrapeExchange parquet without downloading it all:
# read a few columns from a few row groups spread evenly through the file.
# (1) the channel is in an English-speaking country and (2) the title is almost all ASCII.
PARQUET_PATH = "hf://datasets/ScrapeExchange/youtube-video-821m-plus/boinko-youtube-video-0.0.2-part-0001.parquet"
N_VIDEOS = 5000        # videos to sample (comments cost 1 API quota unit each)
N_ROW_GROUPS = 40      # spread the sample across the file
ENGLISH_COUNTRIES = ["US", "GB", "CA", "AU"]
MIN_ASCII_SHARE = 0.95

def mostly_ascii(title):
    title = title or ""
    return sum(ord(c) < 128 for c in title) / max(len(title), 1) >= MIN_ASCII_SHARE

parquet_file = pq.ParquetFile(fsspec.open(PARQUET_PATH).open())
group_ids = np.linspace(0, parquet_file.num_row_groups - 1, N_ROW_GROUPS, dtype=int)
unique_video_ids = []
for g in group_ids:
    rows = parquet_file.read_row_group(
        g, columns=["video_id", "title", "channel_country"]
    ).to_pandas().dropna(subset=["video_id"])
    rows = rows[rows["channel_country"].isin(ENGLISH_COUNTRIES) & rows["title"].map(mostly_ascii)]
    n = min(N_VIDEOS // N_ROW_GROUPS, len(rows))
    unique_video_ids += rows["video_id"].sample(n, random_state=42).tolist()
unique_video_ids = list(dict.fromkeys(unique_video_ids))  # drop duplicates, keep order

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
                "title": snippet.get("title"),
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
        "title",
        "channel_id",
        "category_id",
        "published_at",
        "duration_seconds",
    ]
).astype({
    "likes": "Int64",
    "views": "Int64",
    "title": "string",
    "channel_id": "string",
    "category_id": "string",
    "duration_seconds": "Int64",
})

video_stats_df["published_at"] = pd.to_datetime(
    video_stats_df["published_at"],
    utc=True
)

# ---------------------------------------------------------------- comments
# Sample of up to 100 top-level comments per video. The API cannot return a
# random sample, so this takes the first page of results (100 is the maximum
# page size). Costs 1 quota unit per video.
COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
COMMENTS_PER_VIDEO = 100
SKIPPABLE_REASONS = {"commentsDisabled", "videoNotFound", "forbidden"}

comment_rows = []
for video_id in video_stats_df["VideoID"]:
    params = {
        "part": "snippet",
        "videoId": video_id,
        "maxResults": COMMENTS_PER_VIDEO,
        "order": "relevance",
        "textFormat": "plainText",
        "key": API_KEY,
    }
    response = requests.get(COMMENTS_URL, params=params)

    if not response.ok:
        errors = response.json().get("error", {}).get("errors", [{}])
        reason = errors[0].get("reason")
        if reason in SKIPPABLE_REASONS:
            continue  # comments turned off or video unavailable
        print("Status:", response.status_code)
        print("Response:", response.text)
        response.raise_for_status()  # e.g. quotaExceeded: stop instead of silently skipping

    for thread in response.json().get("items", []):
        top = thread["snippet"]["topLevelComment"]
        comment = top["snippet"]
        comment_rows.append(
            {
                "CommentID": top["id"],
                "VideoID": video_id,
                "AuthorName": comment.get("authorDisplayName"),
                "AuthorChannelID": comment.get("authorChannelId", {}).get("value"),
                "CommentText": comment.get("textDisplay"),
                "Likes": comment.get("likeCount"),
                "Replies": thread["snippet"].get("totalReplyCount"),
                "PublishedAt": comment.get("publishedAt"),
            }
        )

comments_df = pd.DataFrame(
    comment_rows,
    columns=[
        "CommentID",
        "VideoID",
        "AuthorName",
        "AuthorChannelID",
        "CommentText",
        "Likes",
        "Replies",
        "PublishedAt",
    ],
).astype({"Likes": "Int64", "Replies": "Int64"})

comments_df["PublishedAt"] = pd.to_datetime(comments_df["PublishedAt"], utc=True)