"""
Runs the full pipeline from the repo root: python src/main.py

1. Loads video stats (YouTube API), title features and comments into duckdb.
2. Builds the final analytical table "video_analytics" (title style, comments, etc.).
3. Runs video_views_model.ipynb (views model + $ value of decisions) and
   youtube_comments_NLP.ipynb (comment sentiment vs views); figures go to outputs/figures/.
"""

import papermill as pm
from load_tables import load_all_tables
from run_sql_transform import run_sql_transform
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
comment_nlp_notebook = ROOT_DIR / "notebooks" / "youtube_comments_NLP.ipynb"
video_views_model = ROOT_DIR / "notebooks" / "video_views_model.ipynb"

def main():

    # Load tables to duckdb database and creates one if it doesn't exist.
    load_all_tables()

    # Executes transformations to create final "video_analytics" table.
    run_sql_transform()

    # Trains the views model, quantifies the $ value of decisions, saves figures.
    pm.execute_notebook(
        input_path=video_views_model,
        output_path=None
    )

    # Loads comments from video_analytics and builds the comment sentiment vs views analysis.
    pm.execute_notebook(
        input_path=comment_nlp_notebook,
        output_path=None
    )

if __name__ == "__main__":
    main()