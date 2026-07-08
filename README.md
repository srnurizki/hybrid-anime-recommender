# Hybrid Anime Recommender

**Hybrid recommendation system for anime**, combining content-based filtering and collaborative filtering, built on MyAnimeList data.

## Overview

This project recommends anime titles to users by blending two recommendation strategies:

1. **Content-based filtering** — recommends titles similar in synopsis, genre, studio, type, and rating to what a user already likes, using TF-IDF vectorization and cosine similarity
2. **Item-based collaborative filtering** — recommends titles based on patterns across many users' ratings, using a sparse item-item similarity matrix

The two approaches are combined into a single hybrid recommender with a tunable blending weight (alpha), rather than relying on either method alone.

## Results

| Approach | Precision@10 | RMSE |
|---|---|---|
| Collaborative filtering (standalone) | 0.784 | 1.06 |
| Hybrid (alpha = 0.3) | 0.92 | — |

## Tech Stack

| Layer | Technology |
|---|---|
| Content-based filtering | TF-IDF, cosine similarity |
| Collaborative filtering | Item-based, sparse matrix |
| Core libraries | pandas, scikit-learn, NumPy |

## Engineering Notes

The full ratings dataset contains 57M+ rows, which does not fit comfortably in memory as a dense matrix. This was addressed with dtype optimization and sparse matrix representations for the collaborative filtering component, rather than loading the full dense interaction matrix.

## Project Structure

```
notebooks/    EDA, model development, and evaluation
data/         anime metadata and ratings
```

> Confirm this matches the current repo layout.

## Running Locally

```bash
pip install -r requirements.txt
jupyter notebook
```

## Known Limitations

- Cold-start problem for new users/titles with no rating history is not addressed
- Hybrid weighting (alpha) was tuned for this dataset and may need re-tuning for other domains

## Author

Satryo Akbar Nurizki - [GitHub](https://github.com/srnurizki)
