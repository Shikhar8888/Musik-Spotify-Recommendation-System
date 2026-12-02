"""Independent audio discovery using MusicBrainz and AcousticBrainz (CC0).

Never uses Spotify metadata or previews as model inputs. Scores from different
extractors are not treated as interchangeable.
"""
import json, logging, math, os, re, time, uuid
from collections import OrderedDict
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, Semaphore
import numpy as np
import requests
from rapidfuzz import fuzz
from engine import key

LOG=logging.getLogger(__name__)
MB="https://musicbrainz.org/ws/2/recording"
AB="https://acousticbrainz.org/api/v1"
UA="Musik/2.0 (https://github.com/Shikhar8888/Musik-Spotify-Recommendation-System)"
WEIGHTS=np.array([2.5,3,2,1.5,1.5,1,1],dtype=np.float32)
FEATURE_NAMES=("bpm","danceable","happy","sad","aggressive","relaxed","onset")
FEATURES="rhythm.bpm;rhythm.onset_rate;metadata.tags"
LOCK=Lock()
GATE=Semaphore(1)
LAST_MB=0.0
CACHE=OrderedDict()
MAX_LOCAL=100000
LOCAL=Path(os.getenv("OPEN_AUDIO_INDEX",str(Path(__file__).with_name("open_audio.jsonl"))))

def valid_id(value):
    try:return str(uuid.UUID(str(value)))
    except (ValueError,TypeError,AttributeError):return None

def get_json(url,params=None,mb=False):
    global LAST_MB
    if mb:
        with LOCK:
            delay=1.1-(time.monotonic()-LAST_MB)
            if delay>0:time.sleep(delay)
            LAST_MB=time.monotonic()
    response=requests.get(url,params=params,headers={"User-Agent":UA,"Accept":"application/json"},timeout=(3,5))
    response.raise_for_status()
    return response.json()

def mb_search(q,limit=20):
    # Escape Lucene syntax rather than allowing arbitrary user queries.
    def quoted(value):return '"'+value.replace("\\","\\\\").replace('"','\\"')+'"'
    text=q.strip()
    if text.startswith("artist:"):query="artist:"+quoted(text[7:].strip())
    elif text.startswith("song:"):query="recording:"+quoted(text[5:].strip())
    else:
        parts=re.split(r"\s+(?:—|–|-|by)\s+",text,maxsplit=1)
        if len(parts)==2:query="recording:"+quoted(parts[0])+" AND artist:"+quoted(parts[1])
        else:query="recording:"+quoted(text)+" OR artist:"+quoted(text)
    return get_json(MB,{"query":query,"fmt":"json","limit":limit},mb=True).get("recordings",[])

def mb_identity(r):
    people=[a.get("name") or a.get("artist",{}).get("name","") for a in r.get("artist-credit",[]) if isinstance(a,dict)]
    return dict(mbid=valid_id(r.get("id")),name=str(r.get("title","")),artists=[a for a in people if a])

def choose_seeds(q,records):
    text=q.strip(); forced_artist=text.startswith("artist:");forced_song=text.startswith("song:")
    if forced_artist or forced_song:text=text.split(":",1)[1].strip()
    target=key(text)
    split=re.split(r"\s+(?:—|–|-|by)\s+",text,maxsplit=1)
    matches=[]
    for r in records:
        ident=mb_identity(r)
        if not ident["mbid"] or not ident["name"] or not ident["artists"]:continue
        title=key(ident["name"]);people={key(a) for a in ident["artists"]}
        if len(split)==2:
            if key(split[0])==title and key(split[1]) in people:matches.append((ident,"song"))
        elif not forced_song and target in people:matches.append((ident,"artist"))
        elif not forced_artist and target==title:matches.append((ident,"song"))
    if not matches:return []
    if matches[0][1]=="song":
        # Avoid selecting an unrelated cover when an exact title has multiple artists.
        identities={tuple(sorted(key(a) for a in x["artists"])) for x,k in matches if k=="song"}
        if len(identities)>1:return []
        return [x for x,k in matches if k=="song"][:3]
    return [x for x,k in matches if k=="artist"][:4]

def doc(data,mid):
    x=data.get(mid,{})
    return x.get("0",{}) if isinstance(x,dict) else {}

def extract(low,high,identity=None):
    try:
        rhythm=low["rhythm"];h=high["highlevel"]
        vals=[float(rhythm["bpm"]),float(h["danceability"]["all"]["danceable"]),
              float(h["mood_happy"]["all"]["happy"]),float(h["mood_sad"]["all"]["sad"]),
              float(h["mood_aggressive"]["all"]["aggressive"]),float(h["mood_relaxed"]["all"]["relaxed"]),
              float(rhythm["onset_rate"])]
        if not all(math.isfinite(x) for x in vals) or not 20<=vals[0]<=350 or not all(0<=x<=1 for x in vals[1:6]) or not 0<=vals[6]<=30:return None
        tags=low.get("metadata",{}).get("tags",{})
        if identity is None:
            titles=tags.get("title",[]);people=tags.get("artist",[])
            if not isinstance(titles,list) or not isinstance(people,list) or not titles or not people:return None
            identity=dict(name=str(titles[0]),artists=[str(a) for a in people if a])
        if not identity.get("name") or not identity.get("artists"):return None
        return dict(identity,features=vals)
    except (KeyError,ValueError,TypeError,OverflowError,AttributeError):return None

def fetch_features(ids,identities=None):
    ids=list(dict.fromkeys(i for i in ids if valid_id(i)))[:25]
    if not ids:return {}
    params={"recording_ids":";".join(ids)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        low=pool.submit(get_json,AB+"/low-level",dict(params,features=FEATURES))
        high=pool.submit(get_json,AB+"/high-level",params)
        l,h=low.result(),high.result()
    result={}
    for mid in ids:
        row=extract(doc(l,mid),doc(h,mid),(identities or {}).get(mid))
        if row:result[mid]=dict(row,mbid=mid)
    return result

def neighbours(ids,metric):
    data=get_json(AB+"/similarity/"+metric+"/",{"recording_ids":";".join(ids),"n_neighbours":16})
    out=[]
    for mid in ids:
        for pair in doc(data,mid) or []:
            if isinstance(pair,(list,tuple)) and pair and valid_id(pair[0]):out.append(str(pair[0]))
    return out

def vector(row):
    v=np.array(row["features"],dtype=np.float32)
    v[0]/=200;v[6]/=10
    return v

def rank(seeds,candidates,n=5,allowed_artists=None):
    if not seeds:return []
    refs=np.stack([vector(r) for r in seeds])
    seedids={r["mbid"] for r in seeds}
    seednames={key(r["name"]) for r in seeds}
    seedpeople={key(a) for r in seeds for a in r["artists"]}
    scored=[]
    for c in candidates:
        people={key(a) for a in c["artists"]}
        if c["mbid"] in seedids or key(c["name"]) in seednames or people&seedpeople:continue
        if allowed_artists is not None and not people&allowed_artists:continue
        delta=np.abs(refs-vector(c))
        bpm=vector(c)[0]
        delta[:,0]=np.minimum(delta[:,0],np.minimum(np.abs(refs[:,0]*2-bpm),np.abs(refs[:,0]-bpm*2))+.07)
        distance=np.average(delta,axis=1,weights=WEIGHTS)
        j=int(np.argmin(distance));gap=float(distance[j])
        if gap>.24:continue
        scored.append((gap,c,seeds[j]))
    scored.sort(key=lambda x:x[0]);result=[];seen=set()
    for gap,c,ref in scored:
        k=(key(c["name"]),tuple(sorted(key(a) for a in c["artists"])))
        if k in seen:continue
        seen.add(k)
        result.append(dict(id="mb:"+c["mbid"],recording_id=c["mbid"],name=c["name"],artists=c["artists"],year=None,energy=None,danceability=None,valence=None,tempo=round(c["features"][0],1),dance_probability=round(c["features"][1],3),open_distance=round(gap,3),similarity=None,source="AcousticBrainz audio",matched_track=ref["name"],reason="Compared rhythm, dance classification and mood with "+ref["name"]))
        if len(result)>=n:break
    return result

@lru_cache(maxsize=1)
def load_local():
    rows=[]
    if not LOCAL.is_file():return rows
    with LOCAL.open(encoding="utf-8") as f:
        for line in f:
            if len(rows)>=MAX_LOCAL:break
            try:
                r=json.loads(line);v=r["features"]
                if not valid_id(r["mbid"]) or not isinstance(r["name"],str) or not r["name"] or not isinstance(r["artists"],list) or not r["artists"] or not all(isinstance(a,str) and a for a in r["artists"]) or len(v)!=7:continue
                if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in v):continue
                if not 20<=v[0]<=350 or not all(0<=x<=1 for x in v[1:6]) or not 0<=v[6]<=30:continue
                rows.append(r)
            except (ValueError,KeyError,TypeError):continue
    return rows

def local_seeds(query,rows):
    q=query.strip();force_artist=q.startswith("artist:");force_song=q.startswith("song:")
    if force_artist or force_song:q=q.split(":",1)[1].strip()
    parts=re.split(r"\s+(?:—|–|-|by)\s+",q,maxsplit=1)
    target=key(q);songs=[];artists=[]
    for row in rows:
        name=key(row["name"]);people={key(a) for a in row["artists"]}
        if len(parts)==2:
            if key(parts[0])==name and key(parts[1]) in people:songs.append(row)
        elif not force_song and target in people:artists.append(row)
        elif not force_artist and target==name:songs.append(row)
    if artists:return artists[:4]
    if len({tuple(sorted(key(a) for a in row["artists"])) for row in songs})>1:return []
    return songs[:3]

def recommend_open(query,allowed_artists=None):
    if not query or query.startswith("track:"):return []
    cachekey=(query.casefold(),allowed_artists is not None)
    with LOCK:
        cached=CACHE.get(cachekey)
        if cached and time.monotonic()-cached[0]<900:return [dict(x) for x in cached[1]]
    if not GATE.acquire(blocking=False):return []
    try:
        local=load_local()
        seeds={r["mbid"]:r for r in local_seeds(query,local)}
        if not seeds:
            identities=choose_seeds(query,mb_search(query))
            if not identities:return []
            ids=[x["mbid"] for x in identities]
            for r in local:
                if r["mbid"] in ids:seeds[r["mbid"]]=r
            try:seeds.update(fetch_features(ids,{x["mbid"]:x for x in identities}))
            except (requests.RequestException,ValueError,TypeError,KeyError):pass
        if not seeds:return []
        ids=list(seeds)
        # Remote nearest-neighbour indices may be offline; local index remains usable.
        candidate_ids=[]
        local_results=rank(list(seeds.values()),local,allowed_artists=allowed_artists)
        if len(local_results)>=5:return local_results
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(neighbours,list(seeds),metric) for metric in ("moods","bpm","mfccs")]
            for future in futures:
                try:candidate_ids.extend(future.result())
                except (requests.RequestException,ValueError,TypeError,KeyError):pass
        candidate_ids=[i for i in dict.fromkeys(candidate_ids) if i not in ids][:25]
        candidates=list(local)
        if candidate_ids:
            try:candidates.extend(fetch_features(candidate_ids).values())
            except (requests.RequestException,ValueError,TypeError,KeyError):pass
        result=rank(list(seeds.values()),candidates,allowed_artists=allowed_artists)
        with LOCK:
            CACHE[cachekey]=(time.monotonic(),result)
            while len(CACHE)>128:CACHE.popitem(last=False)
        return [dict(x) for x in result]
    except (requests.RequestException,ValueError,TypeError,KeyError,OSError,AttributeError):
        LOG.warning("Independent audio lookup unavailable")
        return []
    finally:GATE.release()
