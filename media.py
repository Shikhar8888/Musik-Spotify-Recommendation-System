"""Live catalog metadata and provider-hosted players; independent of ML ranking."""
import re
import logging
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import requests

LOG = logging.getLogger(__name__)
TRACK = re.compile(r"[A-Za-z0-9]{22}")

def spotify_metadata(track_id):
    if not TRACK.fullmatch(track_id):
        return {}
    try:
        r = requests.get("https://open.spotify.com/oembed", params={"url": "https://open.spotify.com/track/" + track_id}, timeout=4)
        r.raise_for_status()
        data = r.json()
        thumbnail = data.get("thumbnail_url")
        if isinstance(thumbnail, str) and urlparse(thumbnail).scheme == "https" and urlparse(thumbnail).hostname == "i.scdn.co":
            return {"album_cover": thumbnail}
    except (requests.RequestException, ValueError, TypeError):
        LOG.info("Spotify artwork unavailable")
    return {}

def enrich_players(songs):
    def one(song):
        track_id = song["id"]
        if TRACK.fullmatch(track_id):
            song["embed_url"] = "https://open.spotify.com/embed/track/" + track_id
            if not song.get("album_cover"):
                song.update(spotify_metadata(track_id))
        return song
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(one, songs))

def live_search(query):
    """Search the public iTunes catalog; use official Apple Music embeds, not raw audio files."""
    r = requests.get("https://itunes.apple.com/search", params={"term":query,"media":"music","entity":"song","country":"US","limit":10}, timeout=7)
    r.raise_for_status()
    out = []
    for item in r.json().get("results", []):
        url = item.get("trackViewUrl", "")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "music.apple.com" or not parsed.path.startswith("/us/album/"):
            continue
        out.append({"name":str(item.get("trackName","Unknown track")), "artist":str(item.get("artistName","Unknown artist")), "album":str(item.get("collectionName","")), "url":url, "embed_url":"https://embed.music.apple.com"+parsed.path+("?"+parsed.query if parsed.query else "")})
    return out
