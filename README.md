# Musik — Spotify Recommendation System

A full-stack music discovery project by [Shikhar Singh](https://github.com/Shikhar8888).

## Recommendation engine
The original hybrid model combines cosine similarity (90%) on weighted standardized numerical features and Jaccard artist similarity (10%), with exact title/artist matching before fuzzy search, artist exclusion, and a small randomized tie-break. Danceability, energy, valence and tempo receive higher weights; a raw vibe-distance penalty reranks candidates to prefer similar sound rather than loose genre matches. Five recommendations are returned. The catalog contains 114,000 source rows and 89,740 usable unique tracks. Release year is absent, so 12 available features are used.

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

## Expanded Indian music discovery
During the build, the importer attempts to load the MIT-licensed [Bollywood Songs & Albums Metadata Dataset (1931–2025)](https://github.com/MrAsacker/bollywood-songs-metadata) by Asacker (57,005 source songs). Only title, singer, album, year and composer are used. Source records are cleaned and deduplicated; actual loaded count is shown in /health and the UI. See the upstream LICENSE. Metadata helps identify Indian artists, but Discover ranks only tracks with real audio features. Hindi/Indian mode filters the audio index by Indian genre or matched artist. The 90/10 hybrid formula remains, with vibe-weighted features and distance reranking. Metadata-only songs are never assigned synthetic similarity or energy scores. Add independently licensed complete feature CSVs to extra_data/ (or EXTRA_DATA_DIR) to extend the audio index. Missing columns or values are not fabricated. Spotify API data is not used to train or extend the model.

Direct catalog search uses Spotify Web API when valid credentials are configured, otherwise public iTunes metadata (India and US). Only Spotify is used for playback: official embeds when a verified Spotify track ID is available, otherwise a Spotify search link. Artwork can come from Spotify or matched Apple metadata. Availability is dependent on providers and regions. No audio is downloaded or proxied. Never commit Spotify credentials.

## Precision matching
Use the autocomplete to select a specific recording or artist; `Song — Artist`, `artist:Name` and `track:<id>` are supported. The model compares candidate audio with up to eight representative tracks from an artist instead of averaging unrelated styles. Weighted cosine, raw feature distance, a small genre tie-break, conservative minimum similarity thresholds and duplicate/artist diversity constraints are used. Each recommendation identifies its closest reference track. Similarity is a descriptive score, not measured prediction accuracy; listening validation is still needed. Weak candidates are omitted rather than padded. Spotify playback is unchanged.

## Independent audio archive (new)
Choose **Open audio archive** to resolve a recording through MusicBrainz and look up its measured features and nearest-neighbour candidates in AcousticBrainz (CC0). The model reranks independently using BPM, dance classifier probabilities, four mood classifier probabilities and onset rate. These are not the same scales as the original CSV: the two scores are never merged or fabricated. Artist/title matching is conservative. An unavailable archive or missing features yields no matches, not invented results. The archive stopped collecting in 2022 and its remote similarity endpoints may be offline. Search by song — artist for unambiguous resolution. Spotify is used only after ranking, for verified recording links and playback. 

Optional offline corpus: run `python import_open_audio.py manifest.jsonl open_audio.jsonl`. Each manifest line contains `mbid`, `low`, `high` paths to compatible AcousticBrainz JSON documents, plus optional `name` and `artists`. Source JSON may be downloaded from the CC0 archive or generated using the compatible Essentia extractor on audio you are authorized to analyze. The importer validates real features and deduplicates recording IDs. The free server caps this optional index at 100,000 rows. Full archive indexing, licensed new-release audio acquisition, embedding extraction and FAISS are future work requiring suitable storage/compute and rights-cleared recordings. No Spotify audio is analyzed. See https://acousticbrainz.org/download and https://musicbrainz.org/doc/MusicBrainz_API.

## Multi-signal discovery
The recommender package adds BallTree retrieval, observed two-hop collaborations, artist median/variance profiles, scene overlap, weighted raw mood penalties, reproducible exploration and diversified rankings. `/api/recommend` accepts `limit`, `offset`, `seed`, and `popular` in addition to query and mode. Up to 100 results, 24 per page. Artwork loads independently after ranking. See EVAL.md for limitations.
