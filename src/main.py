"""
Runs the full pipeline from the repo root: python src/main.py

1. Trains the comment sentiment GRU (youtube_comments_NLP.ipynb) and writes
   data/youtube_comments_with_nlp.csv with the model's nlp_sentiment.
2. Loads video stats (YouTube API), title features and comments into duckdb.
3. Builds the final analytical table "video_analytics" (title style, comment
   sentiment from our NLP model, and success score).
4. Trains the success models and saves figures (video_success_model.ipynb).
"""

import papermill as pm
from load_tables import load_all_tables
from run_sql_transform import run_sql_transform
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
comment_nlp_notebook = ROOT_DIR / "notebooks" / "youtube_comments_NLP.ipynb"
video_success_model = ROOT_DIR / "notebooks" / "video_success_model.ipynb"

def main():
    # Trains and runs YouTube comment sentiment NLP model in youtube_comments_NLP.ipynb
    pm.execute_notebook(
        input_path=comment_nlp_notebook,
        output_path=None
    )

    # Load tables to duckdb database and creates one if it doesn't exist.
    load_all_tables()

    # Executes transformations to create final "video_analytics" table.
    run_sql_transform()

    # Trains and runs video success modeling and analytics in video_success_model.ipynb
    pm.execute_notebook(
        input_path=video_success_model,
        output_path=None
    )

if __name__ == "__main__":
    main()