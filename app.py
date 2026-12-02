import os, re, time, logging
from pathlib import Path
from threading import Lock
from urllib.parse import quote
import requests
from flask import Flask, render_template, request, jsonify
from engine import Engine
from media import enrich_players, live_search

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
logging.basicConfig(level=logging.INFO)
engine = None
error = None
try:
    engine = Engine(os.getenv('DATASET_PATH', str(ROOT/'data.csv')))
except (OSError, ValueError) as exc:
    error = 'Music catalog is unavailable. Add data.csv and restart the service.'
    app.logger.warning('Catalog initialization failed: %s', exc)

class Spotify:
    def __init__(self):
        self.token = None; self.expires = 0; self.lock = Lock(); self.cache = {}
    def access(self):
        cid, secret = os.getenv('SPOTIFY_CLIENT_ID'), os.getenv('SPOTIFY_CLIENT_SECRET')
        if not cid or not secret: return None
        with self.lock:
            if self.token and time.monotonic()<self.expires: return self.token
            r = requests.post('https://accounts.spotify.com/api/token', auth=(cid,secret), data={'grant_type':'client_credentials'}, timeout=4)
            r.raise_for_status(); data=r.json(); self.token=data['access_token']; self.expires=time.monotonic()+max(0,data['expires_in']-60)
            return self.token
    def enrich(self, songs):
        for s in songs:
            valid = re.fullmatch(r'[A-Za-z0-9]{22}',s['id'])
            s.update(album_cover=None, preview_url=None, track_url='https://open.spotify.com/track/'+s['id'] if valid else 'https://open.spotify.com/search/'+quote(s['name']+' '+' '.join(s['artists']),safe=''))
        try:
            token=self.access()
            if not token: return songs
            for s in songs:
                if not re.fullmatch(r'[A-Za-z0-9]{22}',s['id']): continue
                cached=self.cache.get(s['id'])
                if cached and cached[0]>time.monotonic(): s.update(cached[1]); continue
                r=requests.get('https://api.spotify.com/v1/tracks/'+s['id'],headers={'Authorization':'Bearer '+token},timeout=3)
                if r.status_code in (401,403,429):
                    if r.status_code==401: self.token=None
                    break
                if not r.ok: continue
                d=r.json(); images=(d.get('album') or {}).get('images') or []
                meta={'album_cover':images[0].get('url') if images else None,'preview_url':d.get('preview_url')}
                if len(self.cache)>=1024: self.cache.clear()
                self.cache[s['id']]=(time.monotonic()+1800,meta); s.update(meta)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            app.logger.warning('Spotify metadata temporarily unavailable')
        return songs
spotify=Spotify()

def search(q):
    return enrich_players(spotify.enrich(engine.recommend(q))) if engine and q else []

@app.get('/')
@app.post('/')
def home():
    q=(request.values.get('search_query') or '').strip()[:160]
    return render_template('index.html',query=q,songs=search(q),error=error,count=len(engine.df) if engine else 0,feature_count=len(engine.features) if engine else 0)

@app.get('/api/recommend')
def recommend():
    q=request.args.get('q','').strip()
    if not q or len(q)>160: return jsonify(error='Enter a song or artist (1–160 characters).'),400
    if not engine: return jsonify(error=error),503
    return jsonify(query=q,songs=search(q))

@app.get('/api/search')
def direct_search():
    q=request.args.get('q','').strip()
    if not q or len(q)>160:
        return jsonify(error='Enter a song or artist (1–160 characters).'),400
    try:
        return jsonify(query=q, songs=live_search(q), provider='iTunes / Apple Music')
    except (requests.RequestException, ValueError, TypeError):
        return jsonify(error='Live music search is temporarily unavailable. Try again or use Discover.'),502

@app.get('/health')
def health():
    return jsonify(status='ready' if engine else 'catalog_missing',tracks=len(engine.df) if engine else 0),200 if engine else 503

if __name__=='__main__':
    app.run(host='0.0.0.0',port=int(os.getenv('PORT','8000')))
