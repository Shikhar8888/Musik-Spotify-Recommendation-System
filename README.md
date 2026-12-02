# Musik — Spotify Recommendation System

A full-stack music discovery project by [Shikhar Singh](https://github.com/Shikhar8888).

## Recommendation engine
The original hybrid model combines cosine similarity (90%) on standardized numerical features and Jaccard artist similarity (10%), with fuzzy title matching, random noise, artist exclusion and a shuffled top-20 candidate pool. Five recommendations are returned. The catalog contains 114,000 source rows and 89,740 usable unique tracks. Release year is absent, so 12 available features are used.

## Setup
Python 3.11 is recommended.
```bash
pip install -r requirements.txt
python download_data.py
python -m unittest -v
python app.py
```
Open http://localhost:8000.

## Dataset
[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset), credited to its original contributors, is marked BSD on its dataset card. The downloader verifies SHA-256 against the original supplied CSV before installing it. No invented tracks or feature values are used.

## Deployment
Render build: `pip install -r requirements.txt && python download_data.py && python -m unittest -v`.
Start: `gunicorn --workers 1 --threads 2 --timeout 90 --bind 0.0.0.0:$PORT app:app`.
Health: `/health`. Recommendation API: `/api/recommend?q=The%20Weeknd`.
Optional Spotify metadata: set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET securely in the hosting dashboard. Never commit credentials. Without these, core recommendations and outbound Spotify links still work; artwork and previews may be unavailable. Independent project, not affiliated with Spotify.

## Live catalog and playback
Recommendations retain the original ML model. Spotify's public oEmbed endpoint provides artwork where available, and official embedded Spotify players are loaded on demand. The optional Spotify Web API remains available for track metadata. Direct song and artist search uses the public iTunes Search API through `/api/search?q=...` and official Apple Music embedded players. No audio files are downloaded or proxied. Playback depends on provider, track, region and browser support.
