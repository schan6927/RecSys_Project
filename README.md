# Recommender System Project (Fall 2026)

Kaggle competition: skku-esw-4024-recommender-system (metric: NDCG@20)

## Final result

- Public leaderboard: 0.16195
- Private leaderboard: 0.17934
- Validation NDCG@20 (per-user time split): 0.1919

## Approach

- **Split:** per-user time split on `time_idx`, last 20% of each user = validation. Relevant = rating >= 4.
- **Rating:** implicit feedback with weight (r/5)^2 (compared 6 weightings), EASE (lambda = 100).
- **time_idx:** recency weighting (tau = 5, floor = 0.1), past-to-future transition ridge model, SASRec on ordered sequences.
- **Early stopping:** LightGCN and SASRec evaluated every 5 epochs on validation NDCG@20, best epoch kept, then retrained on full train.csv with the fixed epoch count.
- **Ensemble:** per-user z-score blend, EASE + transition (0.3), LightGCN (0.3), SASRec (0.4).

## What I learned

- Time information gave the largest gains (recency +0.015, transition +0.009); the deep models added +0.008 through the ensemble.
- Deeper or wider LightGCN and SASRec did not beat the closed-form EASE on this sparse data (610 users, 80K interactions).
- I kept improving a single scoring model. A two-stage pipeline (EASE for candidate retrieval, then a re-ranker trained on the rating >= 4 label) would have been the natural next step.
- All choices were tuned on one time split, and seed noise was about 0.007, so small differences may not be reliable.

## Next steps

- Select hyperparameters across multiple time folds.
- Build a retrieval + re-ranking pipeline (e.g., LightGBM LambdaRank on EASE candidates).

## Files

- `final-notebook.ipynb`: final notebook, cells F0 to F8 (run in order)

## How to run

Run on Kaggle (GPU) with the competition data attached at `/kaggle/input/competitions/skku-esw-4024-recommender-system`. Run cells F0 to F8 in order. F1 and F2 run on CPU, F3 and later use the GPU.
