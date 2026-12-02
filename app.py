import os, re, time, logging
from pathlib import Path
from threading import Lock
from urllib.parse import quote
import requests
from flask import Flask, render_template, request, jsonify
from engine import Engine
from media import enrich_players, live_search, norm
from indian import IndianCatalog
from open_audio import recommend_open
from rapidfuzz import fuzz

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

indian = IndianCatalog()
if engine:
    engine.mark_indian_artists(indian.artist_index.keys())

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
    def resolve(self, name, artists, token):
        if not token or not artists: return None
        r=requests.get("https://api.spotify.com/v1/search",headers={"Authorization":"Bearer "+token},params={"q":name+" "+artists[0],"type":"track","market":"IN","limit":5},timeout=4)
        if not r.ok:return None
        for t in r.json().get("tracks",{}).get("items",[]):
            if fuzz.ratio(norm(name),norm(t.get("name","")))>=90 and any(fuzz.ratio(norm(a),norm(b.get("name","")))>=85 for a in artists for b in t.get("artists",[])):
                if re.fullmatch(r"[A-Za-z0-9]{22}",t.get("id","")):return t
        return None
    def enrich(self, songs):
        for s in songs:
            valid = re.fullmatch(r'[A-Za-z0-9]{22}',s['id'])
            s.update(album_cover=None, preview_url=None, track_url='https://open.spotify.com/track/'+s['id'] if valid else 'https://open.spotify.com/search/'+quote(s['name']+' '+' '.join(s['artists']),safe=''))
        try:
            token=self.access()
            if not token: return songs
            for s in songs:
                if not re.fullmatch(r'[A-Za-z0-9]{22}',s['id']):
                    found=self.resolve(s['name'],s['artists'],token)
                    if not found:continue
                    s['id']=found['id'];s['track_url']='https://open.spotify.com/track/'+s['id']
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

def search(q, mode="auto"):
    if not q:return []
    songs = engine.recommend(q,indian_only=(mode=="indian")) if engine and mode!="open" else []
    if not songs and mode=="open":
        songs=recommend_open(q)
        # Reuse a known Spotify recording only when title and credited artist match.
        if engine:
            from engine import key
            for s in songs:
                ids=engine.title_index.get(key(s["name"]),[])
                matched=[i for i in ids if engine.artist_sets[i] & {key(a) for a in s["artists"]}]
                if len(matched)==1:
                    s["id"]=str(engine.df.iloc[matched[0]].id)
    for song in songs:song.setdefault("source","Audio similarity")
    return enrich_players(spotify.enrich(songs)) if songs else []

def direct(q):
    try:
        token=spotify.access()
        if token:
            r=requests.get("https://api.spotify.com/v1/search",headers={"Authorization":"Bearer "+token},params={"q":q,"type":"track","market":"IN","limit":10},timeout=5)
            if r.ok:
                out=[]
                for t in r.json().get("tracks",{}).get("items",[]):
                    tid=t.get("id","")
                    if not re.fullmatch(r"[A-Za-z0-9]{22}",tid):continue
                    images=t.get("album",{}).get("images",[])
                    out.append(dict(name=t["name"],artists=[a["name"] for a in t["artists"]],album=t.get("album",{}).get("name",""),album_cover=images[0]["url"] if images else None,track_url="https://open.spotify.com/track/"+tid,embed_url="https://open.spotify.com/embed/track/"+tid,source="Spotify catalog"))
                if out:return out
    except (requests.RequestException,ValueError,KeyError,TypeError):pass
    return live_search(q)

@app.get('/')
@app.post('/')
def home():
    q=(request.values.get('search_query') or '').strip()[:160]
    mode=request.values.get('mode','auto')
    match=engine.match_info(q,mode=="indian") if engine and q and mode!="open" else None
    return render_template('index.html',query=q,mode=mode,songs=search(q,mode),match=match,error=error,count=len(engine.df) if engine else 0,indian_count=len(indian.rows),feature_count=len(engine.features) if engine else 0)

@app.get('/api/recommend')
def recommend():
    q=request.args.get('q','').strip()
    if not q or len(q)>160: return jsonify(error='Enter a song or artist (1–160 characters).'),400
    if not engine: return jsonify(error=error),503
    mode=request.args.get('mode','auto')
    return jsonify(query=q,match=engine.match_info(q,mode=='indian') if mode!='open' else None,songs=search(q,mode))

@app.get('/api/suggest')
def suggest():
    q=request.args.get('q','').strip()[:160]
    return jsonify(items=engine.suggestions(q,request.args.get('mode')=='indian') if engine and request.args.get('mode')!='open' else [])

@app.get('/api/search')
def direct_search():
    q=request.args.get('q','').strip()
    if not q or len(q)>160:
        return jsonify(error='Enter a song or artist (1–160 characters).'),400
    try:
        return jsonify(query=q, songs=direct(q), provider='Spotify playback')
    except (requests.RequestException, ValueError, TypeError):
        return jsonify(error='Live music search is temporarily unavailable. Try again or use Discover.'),502

@app.get('/health')
def health():
    return jsonify(status='ready' if engine else 'catalog_missing',tracks=len(engine.df) if engine else 0,indian_records=len(indian.rows),indian_audio_tracks=int(engine.indian_mask.sum()) if engine else 0),200 if engine else 503

if __name__=='__main__':
    app.run(host='0.0.0.0',port=int(os.getenv('PORT','8000')))
