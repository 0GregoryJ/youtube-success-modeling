"""
Runs the YouTube API pulls (get_data.py) and the title style NLP model, then loads
video_stats, video_comments and video_title_styles into the duckdb database.
"""

import duckdb
from get_data import video_stats_df
from get_data import comments_df
from nlp_model_title_style import video_title_styles_df
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
duckdb_database_path = ROOT_DIR / "data" / "analytics.duckdb"

def load_all_tables():
    with duckdb.connect(duckdb_database_path) as con:
        # Create video_stats table from dataframe in get_data.py
        con.sql("CREATE OR REPLACE TABLE video_stats AS SELECT * FROM video_stats_df")

        # Create video_comments table from dataframe in get_data.py
        con.sql("CREATE OR REPLACE TABLE video_comments AS SELECT * FROM comments_df")

        # Create title_engineered_features table from dataframe in nlp_model_title_style.py
        con.sql("CREATE OR REPLACE TABLE video_title_styles AS SELECT * FROM video_title_styles_df")

    print("Loaded video_stats, video_comments, and video_title_styles.")