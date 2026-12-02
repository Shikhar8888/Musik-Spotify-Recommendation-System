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
from recommender import Recommender
from functools import lru_cache
from media import spotify_metadata, alternate_cover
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
recommender=Recommender(engine) if engine else None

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

def decorate(s):
    s=dict(s);tid=s["id"]
    valid=bool(re.fullmatch(r"[A-Za-z0-9]{22}",tid))
    s.update(track_url="https://open.spotify.com/track/"+tid if valid else "https://open.spotify.com/search/"+quote(s["name"]+" "+" ".join(s["artists"]),safe=""),embed_url="https://open.spotify.com/embed/track/"+tid if valid else None,album_cover=None,artwork_endpoint="/api/artwork/"+tid if valid else None)
    return s

def page(q,mode="auto",limit=24,offset=0,seed=0,popular=.5):
    if mode=="archive":mode="open"
    if not q:return dict(songs=[],artists=[],more_from=[],choices=[],candidate_count=0,match=None,total=0,offset=0,next_offset=None)
    if mode=="open":
        all_songs=recommend_open(q)
        songs=enrich_players(spotify.enrich(all_songs)) if all_songs else []
        return dict(songs=songs,artists=[],more_from=[],choices=[],candidate_count=len(songs),match=None,total=len(songs),offset=0,next_offset=None)
    if not recommender:return dict(songs=[],artists=[],more_from=[],choices=[],candidate_count=0,match=None,total=0,offset=0,next_offset=None)
    data=recommender.recommend(q,mode,seed,popular)
    total=len(data["songs"]);end=min(offset+limit,total)
    return dict(data,songs=[decorate(s) for s in data["songs"][offset:end]],more_from=[decorate(s) for s in data["more_from"]],total=total,offset=offset,next_offset=end if end<total else None,seed=seed)

@lru_cache(maxsize=512)
def artwork(tid):
    i=engine.track_index.get(tid) if engine else None
    if i is None:return {}
    row=engine.df.iloc[i]
    return spotify_metadata(tid) or alternate_cover(dict(name=str(row["name"]),artists=row.artists))

@app.get("/api/artwork/<tid>")
def artwork_api(tid):
    if not re.fullmatch(r"[A-Za-z0-9]{22}",tid):return jsonify({}),404
    return jsonify(artwork(tid))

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
    if mode=="archive":mode="open"
    seed=request.args.get("seed",0,type=int)
    popular=max(0,min(1,request.args.get("popular",.5,type=float)))
    data=page(q,mode,seed=seed,popular=popular)
    return render_template('index.html',query=q,mode=mode,songs=data["songs"],match=data["match"],initial=data,error=error,count=len(engine.df) if engine else 0,indian_count=len(indian.rows),feature_count=len(engine.features) if engine else 0)

@app.get('/api/recommend')
def recommend():
    q=request.args.get('q','').strip()
    if not q or len(q)>160: return jsonify(error='Enter a song or artist (1–160 characters).'),400
    if not engine: return jsonify(error=error),503
    mode=request.args.get('mode','auto')
    limit=max(1,min(100,request.args.get("limit",24,type=int)))
    offset=max(0,min(100,request.args.get("offset",0,type=int)))
    seed=request.args.get("seed",0,type=int)
    popular=max(0,min(1,request.args.get("popular",.5,type=float)))
    return jsonify(query=q,**page(q,mode,limit,offset,seed,popular))

@app.get('/api/suggest')
def suggest():
    q=request.args.get('q','').strip()[:160]
    items=engine.suggestions(q,request.args.get('mode')=='indian') if engine and request.args.get('mode') not in ('open','archive') else []
    for item in items:
        ids=engine.artist_index.get(item["query"][7:].casefold(),[]) if item["kind"]=="artist" else [engine.track_index.get(item["query"][6:])]
        ids=[i for i in ids if i is not None]
        if ids:
            i=max(ids,key=lambda i:engine.popularity[i]);r=engine.df.iloc[i]
            item.update(energy=float(r.energy),genre=next(iter(sorted(engine.genre_sets[i])),""),artwork_endpoint="/api/artwork/"+str(r.id))
    return jsonify(items=items)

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
