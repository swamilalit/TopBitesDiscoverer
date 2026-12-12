-- Top-rated places with a Bayesian average: each place starts with :prior_weight
-- "virtual" reviews at the city-wide mean, so 5.0 from 3 reviews can't beat 4.7 from 2,000.
-- Runs on SQLite (used by topbites.ranking) and PostgreSQL unchanged.
WITH stats AS (
    SELECT item, COUNT(*) AS n_reviews, AVG(rating) AS mean_rating
    FROM interactions
    GROUP BY item
),
city AS (
    SELECT AVG(rating) AS mu FROM interactions
)
SELECT
    r.item,
    r.name,
    r.cuisine,
    r.price_level,
    s.n_reviews,
    ROUND(s.mean_rating, 2) AS mean_rating,
    ROUND((:prior_weight * city.mu + s.n_reviews * s.mean_rating)
          / (:prior_weight + s.n_reviews), 3) AS bayes_rating
FROM restaurants r
JOIN stats s ON s.item = r.item
CROSS JOIN city
WHERE (:cuisine IS NULL OR r.cuisine = :cuisine)
  AND (:max_price IS NULL OR r.price_level <= :max_price)
  AND s.n_reviews >= :min_reviews
ORDER BY bayes_rating DESC, s.n_reviews DESC
LIMIT :k;
