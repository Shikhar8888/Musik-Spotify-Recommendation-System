# Musik — Spotify Recommendation System

A music discovery application by [Shikhar Singh](https://github.com/Shikhar8888).

Hybrid content-based recommendations using standardized audio features, 90% cosine similarity and 10% Jaccard artist similarity, fuzzy search, and a randomized discovery pool.

Dataset: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset). The build downloads the catalog; release year is unavailable in this dataset, so 12 audio and metadata features are used.

Independent project, not affiliated with Spotify. Spotify API credentials are optional and must be stored in environment variables.
