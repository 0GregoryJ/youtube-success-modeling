"""
Loads the video_likes and youtube_comments_cleaned datasets to the duckdb database.

Runs the YouTube API, comment sentiment NLP model, title style NLP model, and loads tables.
"""

import duckdb
from get_stats import video_stats_df
from nlp_model_title_style import video_title_styles_df
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
youtube_comments_cleaned_path = ROOT_DIR / "data" / "youtube_comments_with_nlp.csv"
duckdb_database_path = ROOT_DIR / "data" / "analytics.duckdb"

def load_all_tables():
    with duckdb.connect(duckdb_database_path) as con:
        # Create video_stats table from dataframe in get_likes.py
        con.sql("CREATE OR REPLACE TABLE video_stats AS SELECT * FROM video_stats_df")

        # Create title_engineered_features table from dataframe in nlp_model_title_style.py
        con.sql("CREATE OR REPLACE TABLE video_title_styles AS SELECT * FROM video_title_styles_df")

        
        # Create youtube_comments_cleaned table
        con.sql(f"CREATE OR REPLACE TABLE video_comments AS SELECT * FROM read_csv_auto('{youtube_comments_cleaned_path}')")

    print("Loaded video_stats, video_title_styles, and video_comments.")