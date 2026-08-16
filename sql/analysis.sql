-- analysis.sql
-- Business intelligence queries on the fraud dataset
-- Run in SQLite: sqlite3 fraud.db < analysis.sql

-- Q1: Overall fraud rate
SELECT
    COUNT(*) AS total_transactions,
    SUM(Class) AS fraud_count,
    ROUND(AVG(Class) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN Class=1 THEN Amount ELSE 0 END), 2) AS total_fraud_amount
FROM transactions;

-- Q2: Fraud by time of day (Time is seconds from first transaction)
SELECT
    (CAST(Time AS INTEGER) / 3600) % 24 AS hour_of_day,
    COUNT(*) AS total,
    SUM(Class) AS frauds,
    ROUND(AVG(Class)*100, 2) AS fraud_rate
FROM transactions
GROUP BY hour_of_day
ORDER BY fraud_rate DESC
LIMIT 5;

-- Q3: High value fraud transactions (top 10)
SELECT
    ROUND(Amount, 2) AS amount,
    Time,
    V1, V2, V3
FROM transactions
WHERE Class = 1
ORDER BY Amount DESC
LIMIT 10;

-- Q4: Rolling fraud rate (window function)
SELECT
    Time,
    Amount,
    Class,
    AVG(Class) OVER (
        ORDER BY Time
        ROWS BETWEEN 999 PRECEDING AND CURRENT ROW
    ) AS rolling_fraud_rate_1000tx
FROM transactions
ORDER BY Time;

-- Q5: Amount buckets and fraud rate per bucket (CTE)
WITH buckets AS (
    SELECT
        CASE
            WHEN Amount < 10   THEN '< $10'
            WHEN Amount < 100  THEN '$10–100'
            WHEN Amount < 500  THEN '$100–500'
            WHEN Amount < 1000 THEN '$500–1000'
            ELSE '> $1000'
        END AS amount_bucket,
        Class
    FROM transactions
)
SELECT
    amount_bucket,
    COUNT(*) AS total,
    SUM(Class) AS frauds,
    ROUND(AVG(Class)*100, 2) AS fraud_rate_pct
FROM buckets
GROUP BY amount_bucket
ORDER BY fraud_rate_pct DESC;

-- Q6: Detection performance summary
WITH predictions AS (
    SELECT
        Class AS actual,
        predicted_class AS predicted  -- from your model output CSV
    FROM model_results
)
SELECT
    SUM(CASE WHEN actual=1 AND predicted=1 THEN 1 ELSE 0 END) AS true_positives,
    SUM(CASE WHEN actual=0 AND predicted=1 THEN 1 ELSE 0 END) AS false_positives,
    SUM(CASE WHEN actual=1 AND predicted=0 THEN 1 ELSE 0 END) AS false_negatives,
    SUM(CASE WHEN actual=0 AND predicted=0 THEN 1 ELSE 0 END) AS true_negatives
FROM predictions;
