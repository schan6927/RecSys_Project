# Recommender System Project (Fall 2026)

Kaggle competition: skku-esw-4024-recommender-system (metric: NDCG@20)

## Final result
- Public leaderboard: 0.16195
- Private leaderboard: 0.17934
- Validation NDCG@20 (per-user time split): 0.1919

## Approach
1. Split: per-user time split on time_idx, last 20% of each user = validation. Relevant = rating >= 4.
2. Rating: implicit feedback with weight (r/5)^2 (compared 6 weightings), EASE (lambda = 100).
3. time_idx: recency weighting (tau = 5, floor = 0.1), past-to-future transition ridge model, SASRec on ordered sequences.
4. Early stopping: LightGCN and SASRec evaluated every 5 epochs on validation NDCG@20, best epoch kept, then retrained on full train.csv with the fixed epoch count.
5. Ensemble: per-user z-score blend, EASE + transition (0.3), LightGCN (0.3), SASRec (0.4).

## Files
- `RS_final_experiments.ipynb`: final notebook, cells F0 to F8 (run in order)
- `f1_implicit_feedback.csv/png`: rating weighting comparison
- `f2a_recency.csv`, `f2b_transition_blend.csv/png`: recency and transition experiments
- `f3_lightgcn.csv`, `f3_lightgcn_curve.png`: LightGCN
- `f4_sasrec_experiments.csv`, `f4_sasrec.png`: SASRec
- `f5_ensemble.csv`, `f7_*.csv`: ensemble and depth/width experiments
- `results_summary.csv`: summary of all results
- `submission_final2.csv`: final submission file

## How to run
Run on Kaggle (GPU) with the competition data attached at
`/kaggle/input/competitions/skku-esw-4024-recommender-system`.
Run cells F0 to F8 in order. F1 and F2 run on CPU, F3 and later use the GPU.
