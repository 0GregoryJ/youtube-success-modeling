-- Final analytical table: ONE ROW PER VIDEO.
--
-- Inputs (loaded by load_tables.py):
--   video_stats         one row per video from the YouTube API (views, likes, metadata)
--   video_title_styles  one row per video with title NLP / engineered features
--   video_comments      up to 100 sampled comments per video
--
-- Output columns:
--   video_id, title, views, likes, channel_id, category_id, published_at,
--   duration_seconds, publish-time parts (UTC), likes_per_view,
--   title-engineered features, comment_count, and
--   comments (a LIST of STRUCTs, one per sampled comment, most-liked first).

create or replace table video_analytics as
with video_base as (
    select
        s.VideoID as video_id,
        s.title as title,
        s.views,
        s.likes,
        s.likes * 1.0 / nullif(s.views, 0) as likes_per_view,
        s.channel_id,
        s.category_id,
        s.published_at,
        extract(year    from s.published_at at time zone 'UTC') as published_at_year,
        extract(month   from s.published_at at time zone 'UTC') as published_at_month,
        extract(day     from s.published_at at time zone 'UTC') as published_at_day,
        extract(isodow  from s.published_at at time zone 'UTC') as published_at_weekday,  -- Mon=1 .. Sun=7
        extract(hour    from s.published_at at time zone 'UTC') as published_at_hour,
        s.duration_seconds
    from video_stats s
),

title_features as (
    select
        video_id,
        video_title_style,
        title_length,
        uppercase_ratio,
        exclamation_count,
        question_count,
        contains_number,
        contains_how_to,
        joy_score,
        sadness_score,
        surprise_score
    from video_title_styles
),

comments_by_video as (
    select
        VideoID as video_id,
        count(*) as comment_count,
        list(
            struct_pack(
                comment_id        := CommentID,
                author_name       := AuthorName,
                author_channel_id := AuthorChannelID,
                text              := CommentText,
                likes             := Likes,
                replies           := Replies,
                published_at      := PublishedAt
            )
            order by Likes desc nulls last, CommentID
        ) as comments
    from video_comments
    group by VideoID
),

final as (
    select
        b.*,
        t.* exclude (video_id),
        coalesce(c.comment_count, 0) as comment_count,
        coalesce(c.comments, []) as comments
    from video_base b
    left join title_features t using (video_id)
    left join comments_by_video c using (video_id)
)

select * from final
