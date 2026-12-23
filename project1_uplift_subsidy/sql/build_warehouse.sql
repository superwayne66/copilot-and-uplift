-- ============================================================================
-- Project 1: Relational Marketing Experiment Warehouse (DuckDB SQL)
-- Source: Real Kevin Hillstrom MineThatData E-Mail Analytics RCT (N = 64,000)
-- ============================================================================

DROP VIEW IF EXISTS v_user_uplift_features;
DROP TABLE IF EXISTS fact_experiment_outcomes;
DROP TABLE IF EXISTS fact_experiment_assignments;
DROP TABLE IF EXISTS dim_campaigns;
DROP TABLE IF EXISTS dim_users;
DROP TABLE IF EXISTS stg_hillstrom_raw;

-- 1. Staging table from raw CSV
CREATE TABLE stg_hillstrom_raw AS
SELECT
    ROW_NUMBER() OVER () AS user_id,
    CAST(recency AS INTEGER) AS recency_months,
    TRIM(history_segment) AS history_segment,
    CAST(history AS DOUBLE) AS history_spend,
    CAST(mens AS INTEGER) AS bought_mens_hist,
    CAST(womens AS INTEGER) AS bought_womens_hist,
    -- Data cleaning: fix original dataset typo "Surburban" -> "Suburban"
    CASE
        WHEN TRIM(zip_code) = 'Surburban' THEN 'Suburban'
        ELSE TRIM(zip_code)
    END AS zip_code,
    CAST(newbie AS INTEGER) AS newbie,
    TRIM(channel) AS channel,
    TRIM(segment) AS segment_name,
    CAST(visit AS INTEGER) AS visit,
    CAST(conversion AS INTEGER) AS conversion,
    CAST(spend AS DOUBLE) AS spend
FROM read_csv_auto('__RAW_CSV_PATH__', header=true);

-- 2. Dimension table: Users
CREATE TABLE dim_users AS
SELECT
    user_id,
    recency_months,
    history_segment,
    history_spend,
    bought_mens_hist,
    bought_womens_hist,
    zip_code,
    newbie,
    channel,
    CASE
        WHEN bought_mens_hist = 1 AND bought_womens_hist = 1 THEN 'Both_Categories'
        WHEN bought_mens_hist = 1 THEN 'Mens_Only'
        WHEN bought_womens_hist = 1 THEN 'Womens_Only'
        ELSE 'None'
    END AS category_affinity
FROM stg_hillstrom_raw;

-- 3. Dimension table: Campaigns (3-arm RCT)
CREATE TABLE dim_campaigns (
    campaign_id INTEGER PRIMARY KEY,
    segment_name VARCHAR NOT NULL,
    treatment_any INTEGER NOT NULL,
    unit_contact_cost DOUBLE NOT NULL,
    description VARCHAR
);

INSERT INTO dim_campaigns VALUES
    (0, 'No E-Mail',     0, 0.00, 'Control arm: no marketing touchpoint'),
    (1, 'Mens E-Mail',   1, 0.25, 'Treatment arm 1: Mens merchandise campaign'),
    (2, 'Womens E-Mail', 1, 0.25, 'Treatment arm 2: Womens merchandise campaign');

-- 4. Fact table: Experiment Assignments
CREATE TABLE fact_experiment_assignments AS
SELECT
    r.user_id,
    c.campaign_id,
    c.treatment_any,
    r.segment_name,
    DATE '2008-03-01' + CAST((r.user_id % 14) AS INTEGER) AS assigned_date
FROM stg_hillstrom_raw r
INNER JOIN dim_campaigns c
    ON r.segment_name = c.segment_name;

-- 5. Fact table: Experiment Outcomes
CREATE TABLE fact_experiment_outcomes AS
SELECT
    r.user_id,
    c.campaign_id,
    r.visit,
    r.conversion,
    r.spend,
    CASE WHEN r.conversion = 1 THEN r.spend ELSE 0.0 END AS validated_gmv
FROM stg_hillstrom_raw r
INNER JOIN dim_campaigns c
    ON r.segment_name = c.segment_name;

-- 6. Analytical Feature Wide Table (CTEs + Window Functions + Multi-Table Joins)
CREATE VIEW v_user_uplift_features AS
WITH user_quantiles AS (
    SELECT
        u.*,
        NTILE(4) OVER (ORDER BY u.recency_months ASC) AS recency_quartile,   -- 1 = most recent
        NTILE(4) OVER (ORDER BY u.history_spend DESC) AS monetary_quartile,  -- 1 = highest spend
        NTILE(10) OVER (ORDER BY u.history_spend ASC) AS history_decile,
        PERCENT_RANK() OVER (ORDER BY u.history_spend ASC) AS history_pct_rank,
        AVG(u.history_spend) OVER (PARTITION BY u.channel, u.zip_code) AS peer_avg_history_spend
    FROM dim_users u
),
user_rfm AS (
    SELECT
        uq.*,
        LN(1.0 + uq.history_spend) AS log_history_spend,
        uq.history_spend / NULLIF(uq.recency_months, 0) AS spend_velocity,
        uq.history_spend / NULLIF(uq.peer_avg_history_spend, 0) AS relative_spend_vs_peer,
        (uq.bought_mens_hist + uq.bought_womens_hist) AS category_breadth,
        CASE
            WHEN uq.recency_quartile = 1 AND uq.monetary_quartile = 1 THEN 'Champions'
            WHEN uq.recency_quartile <= 2 AND uq.monetary_quartile <= 2 THEN 'Loyal_High_Value'
            WHEN uq.newbie = 1 AND uq.recency_quartile <= 2 THEN 'Recent_Newbies'
            WHEN uq.recency_quartile >= 3 AND uq.monetary_quartile <= 2 THEN 'At_Risk_High_Value'
            WHEN uq.recency_quartile <= 2 AND uq.monetary_quartile >= 3 THEN 'Active_Low_Spend'
            ELSE 'Hibernating_Low_Value'
        END AS rfm_segment
    FROM user_quantiles uq
)
SELECT
    r.user_id,
    r.recency_months,
    r.history_segment,
    r.history_spend,
    r.log_history_spend,
    r.spend_velocity,
    r.relative_spend_vs_peer,
    r.bought_mens_hist,
    r.bought_womens_hist,
    r.category_breadth,
    r.category_affinity,
    r.zip_code,
    r.newbie,
    r.channel,
    r.recency_quartile,
    r.monetary_quartile,
    r.history_decile,
    r.history_pct_rank,
    r.rfm_segment,
    a.campaign_id AS treatment_arm,
    a.treatment_any,
    a.segment_name,
    a.assigned_date,
    c.unit_contact_cost,
    o.visit,
    o.conversion,
    o.spend,
    o.validated_gmv
FROM user_rfm r
INNER JOIN fact_experiment_assignments a ON r.user_id = a.user_id
INNER JOIN dim_campaigns c ON a.campaign_id = c.campaign_id
INNER JOIN fact_experiment_outcomes o ON r.user_id = o.user_id;
