"""
Runs pipeline that engineers ML features and loads and transforms data in duckdb. 

Results in a final analytical table "video_analytics" that contains videos by 
title style and sucess score.
"""

from load_tables import load_all_tables
from run_sql_transform import run_sql_transform

def main():
    # Load tables to duckdb database and creates one if it doesn't exist.
    load_all_tables()

    # Executes transformations to create final "video_analytics" table
    run_sql_transform()


if __name__ == "__main__":
    main()