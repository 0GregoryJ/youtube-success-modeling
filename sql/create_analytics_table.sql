create or replace table video_analytics as
with comments_by_video as (
    select
        VideoID as video_id,
        VideoTitle as video_title,
        avg(case
            when nlp_sentiment = 'Positive' then 1
            when nlp_sentiment = 'Negative' then -1
            else 0
        end) as avg_comment_sentiment,
        CategoryID as category_id
    from video_comments
    group by VideoID, VideoTitle, CategoryID
),

including_stats as (
    select
        c.*,
        s.likes,
        s.views,
        s.channel_id,
        s.published_at,
        EXTRACT(HOUR FROM s.published_at) AS published_at_hour,
        EXTRACT(DAY FROM s.published_at) AS published_at_day,
        EXTRACT(MONTH FROM s.published_at) AS published_at_month,
        EXTRACT(ISODOW FROM published_at) AS published_at_weekday,
        EXTRACT(YEAR FROM published_at) AS published_at_year,
        s.duration_seconds        
    from comments_by_video c
    join video_stats s on c.video_id = s.VideoID
),

including_success_score as (
    select
        *,
        100 * (
            0.6 * percent_rank() over (
                order by views
            )
            + 0.3 * percent_rank() over (
                order by likes * 1.0 / nullif(views, 0)
            )
            + 0.1 * ((avg_comment_sentiment + 1.0) / 2)
        ) as video_success_score
        from including_stats
        where views > 0
            and avg_comment_sentiment is not null
),

including_title_engineered_features as (
    select
        i.*,
        s.video_title_style,
        s.title_length,
        s.uppercase_ratio,
        s.exclamation_count,
        s.question_count,
        s.contains_number,
        s.contains_how_to,
        s.joy_score,
        s.sadness_score,
        s.surprise_score
    from including_success_score i
    join video_title_styles s USING(video_id)
),

final as (
    select * from including_title_engineered_features
)

select * from final