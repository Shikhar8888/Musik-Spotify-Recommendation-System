"""Live catalog metadata and provider-hosted players; independent of ML ranking."""
import re
import logging
import unicodedata
from rapidfuzz import fuzz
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
        if isinstance(thumbnail, str) and urlparse(thumbnail).scheme == "https" and (urlparse(thumbnail).hostname or "") in {"i.scdn.co", "image-cdn-ak.spotifycdn.com", "image-cdn-fa.spotifycdn.com", "mosaic.scdn.co"}:
            return {"album_cover": thumbnail}
    except (requests.RequestException, ValueError, TypeError):
        LOG.info("Spotify artwork unavailable")
    return {}

def apple_cover(item):
    url = item.get("artworkUrl100", "")
    parsed = urlparse(url)
    if parsed.scheme == "https" and (parsed.hostname or "").endswith(".mzstatic.com"):
        return url
    return None

def norm(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(value)).casefold()))

def alternate_cover(song):
    """Match the song and at least one artist before using alternate artwork."""
    name = song.get("name", "")
    artists = song.get("artists", [])
    if not name or not artists:
        return {}
    try:
        r = requests.get("https://itunes.apple.com/search", params={"term":name+" "+artists[0],"media":"music","entity":"song","country":"IN","limit":12}, timeout=4)
        r.raise_for_status()
        best = None
        for item in r.json().get("results", []):
            title = fuzz.ratio(norm(name), norm(item.get("trackName","")))
            artist = max(fuzz.token_set_ratio(norm(a), norm(item.get("artistName",""))) for a in artists)
            cover = apple_cover(item)
            if cover and title >= 90 and artist >= 85:
                score = title + artist
                if best is None or score > best[0]:
                    best = (score, cover, item.get("trackViewUrl",""))
        if best:
            return {"album_cover":best[1], "artwork_source":"Apple Music", "artwork_link":best[2]}
    except (requests.RequestException, ValueError, TypeError):
        LOG.info("Alternate artwork lookup unavailable")
    return {}

def enrich_players(songs):
    def one(song):
        track_id = song["id"]
        if TRACK.fullmatch(track_id):
            song["embed_url"] = "https://open.spotify.com/embed/track/" + track_id
            if not song.get("album_cover"):
                song.update(spotify_metadata(track_id))
        if not song.get("album_cover"):
            song.update(alternate_cover(song))
        return song
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(one, songs))

def live_search(query):
    """Independent live metadata lookup; all playback links target Spotify."""
    from urllib.parse import quote
    out=[]
    seen=set()
    for market in ("IN","US"):
        r=requests.get("https://itunes.apple.com/search",params={"term":query,"media":"music","entity":"song","country":market,"limit":12},timeout=5)
        r.raise_for_status()
        for item in r.json().get("results",[]):
            name=str(item.get("trackName","")).strip(); artist=str(item.get("artistName","")).strip()
            if not name or not artist:continue
            key=(norm(name),norm(artist))
            if key in seen:continue
            seen.add(key)
            out.append(dict(name=name,artists=[artist],album=str(item.get("collectionName","")),album_cover=apple_cover(item),artwork_source="Apple Music" if apple_cover(item) else None,artwork_link=item.get("trackViewUrl",""),track_url="https://open.spotify.com/search/"+quote(name+" "+artist,safe=""),embed_url=None,source="Live catalog"))
        if len(out)>=8:break
    return out[:12]
