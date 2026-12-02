import ast
import os
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from sklearn.preprocessing import StandardScaler, normalize

FEATURES = ['valence','year','acousticness','danceability','energy','explicit','instrumentalness','liveness','loudness','mode','popularity','speechiness','tempo']

def artists(value):
    try:
        parsed = ast.literal_eval(str(value)) if str(value).startswith(("[", "(")) else None
        if isinstance(parsed, (list,tuple)):
            return [str(x) for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [a.strip() for a in str(value).split(";") if a.strip()] if pd.notna(value) else []

VIBE_WEIGHTS = {"danceability":3.0,"energy":2.8,"valence":2.5,"tempo":2.0,"acousticness":1.5,"instrumentalness":1.25,"loudness":1.3,"speechiness":1.25,"popularity":0.35,"year":0.25,"explicit":0.25,"mode":0.5}
INDIAN_GENRES = re.compile(r"(^|[-_ /])(hindi|indian|bollywood|punjabi|desi|bhangra|tamil|telugu|malayalam|bengali|gujarati|marathi|kannada|haryanvi|bhojpuri)([-_ /]|$)",re.I)
def key(value):
    return " ".join(unicodedata.normalize("NFKC",str(value)).casefold().split())

class Engine:
    def __init__(self, path):
        df = pd.read_csv(path, low_memory=False).rename(columns={"track_id":"id", "track_name":"name"})
        self.features = [f for f in FEATURES if f != "year" or "year" in df.columns]
        # Optional rights-cleared feature CSVs; reject incomplete rows rather than invent features.
        extras = []
        folder = Path(os.getenv("EXTRA_DATA_DIR", str(Path(path).parent / "extra_data")))
        for file in sorted(folder.glob("*.csv")):
            candidate = pd.read_csv(file, low_memory=False).rename(columns={"track_id":"id","track_name":"name"})
            if set(self.features + ["name","artists","id"]).issubset(candidate.columns):
                extras.append(candidate)
        if extras:
            df = pd.concat([df, *extras], ignore_index=True)
        missing = set(self.features + ['name','artists','id']) - set(df.columns)
        if missing: raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
        df["explicit"] = df["explicit"].map(lambda x: {"true":1,"false":0}.get(str(x).lower(), x))
        # Preserve Indian tags even if a track appears under multiple genres.
        genre = df.get("track_genre",pd.Series("",index=df.index)).fillna("").astype(str)
        indian_ids = set(df.loc[genre.map(lambda s:bool(INDIAN_GENRES.search(s))),"id"].astype(str))
        genres_by_id={}
        for tid,g in zip(df.id.astype(str),genre):
            if g:genres_by_id.setdefault(tid,set()).add(key(g))
        df = df.dropna(subset=['name','id','artists']).copy()
        df['artists'] = df['artists'].map(artists)
        df[self.features] = df[self.features].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)
        df = df.dropna(subset=self.features).drop_duplicates("id").reset_index(drop=True)
        if df.empty: raise ValueError('No usable tracks')
        self.df = df
        self.names = [key(s) for s in df.name]
        self.artist_sets = [set(key(a) for a in aa) for aa in df.artists]
        self.artist_index = {}
        self.title_index = {}
        for i,(name,people) in enumerate(zip(self.names,self.artist_sets)):
            self.title_index.setdefault(name,[]).append(i)
            for person in people:self.artist_index.setdefault(person,[]).append(i)
        self.indian_mask = df.id.astype(str).isin(indian_ids).to_numpy()
        self.genre_sets=[genres_by_id.get(str(tid),set()) for tid in df.id]
        self.popularity=df.popularity.to_numpy(dtype=np.float32)
        self.track_index={str(tid):i for i,tid in enumerate(df.id)}
        self.raw = df[["danceability","energy","valence","tempo","acousticness","speechiness","instrumentalness","loudness"]].to_numpy(dtype=np.float32)
        self.raw[:,3]/=200
        self.raw[:,7]/=35
        self.raw_weights=np.array([3,3,2.5,2,1.5,1,1,1],dtype=np.float32)
        weights = np.sqrt([VIBE_WEIGHTS.get(f,1.0) for f in self.features])
        self.matrix = normalize(StandardScaler().fit_transform(df[self.features])*weights).astype(np.float32)
        self.vibe = df[["danceability","energy","valence","tempo"]].to_numpy(dtype=np.float32)
        self.vibe[:,3] /= 200.0

    def mark_indian_artists(self, artists):
        # Metadata identifies Indian artists only; it is never used as audio evidence.
        for name in artists:
            for i in self.artist_index.get(key(name),[]):
                self.indian_mask[i]=True

    def resolve(self, query, indian_only=False):
        q=key(query)
        if not q:return [],set(),"none"
        def allowed(ii):
            return [i for i in ii if not indian_only or self.indian_mask[i]]
        def artist_match(name):
            return allowed(self.artist_index.get(name,[]))
        def song_match(ii):
            if not ii:return [],set(),"none"
            first=max(ii,key=lambda i:self.popularity[i])
            # A song search represents one recording rather than an average of different versions.
            return [first],self.artist_sets[first],"song"
        if q.startswith("track:"):
            i=self.track_index.get(query.strip()[6:])
            return song_match(allowed([i])) if i is not None else ([],set(),"none")
        force_artist=q.startswith("artist:")
        force_song=q.startswith("song:")
        if force_artist or force_song:q=q.split(":",1)[1].strip()
        if not force_artist:
            # Explicit title / artist queries are never resolved by title alone.
            pieces=re.split(r"\s+(?:—|–|-|by)\s+",q,maxsplit=1)
            if len(pieces)==2:
                title,person=pieces
                matched=[i for i in allowed(self.title_index.get(title,[])) if person in self.artist_sets[i]]
                if matched:return song_match(matched)
                # A hyphen may be part of a legitimate song title; exact title still takes precedence.
                if q not in self.title_index:return [],set(),"none"
        if not force_song:
            ii=artist_match(q)
            if ii:return ii,{q},"artist"
        if not force_artist:
            ii=allowed(self.title_index.get(q,[]))
            if ii:return song_match(ii)
        # Support title + artist and artist + title without a delimiter.
        if not force_artist and not force_song:
            words=q.split()
            joined=[]
            for cut in range(1,len(words)):
                left,right=" ".join(words[:cut])," ".join(words[cut:])
                for title,person in ((left,right),(right,left)):
                    if person in self.artist_index and title in self.title_index:
                        joined.extend(i for i in allowed(self.title_index[title]) if person in self.artist_sets[i])
            if joined:return song_match(joined)
        # Unique prefix or a high-confidence typo. Ambiguous guesses return choices instead.
        options=[]
        if not force_song:
            options.extend((name,"artist") for name in self.artist_index if name.startswith(q) and len(q)>=3)
        if not force_artist:
            options.extend((name,"song") for name in self.title_index if name.startswith(q) and len(q)>=3)
        options=[(name,kind) for name,kind in options if allowed((self.artist_index if kind=="artist" else self.title_index)[name])]
        if len(options)==1:
            name,kind=options[0]
            if kind=="artist":return artist_match(name),{name},kind
            return song_match(allowed(self.title_index[name]))
        if len(options)>1:return [],set(),"none"
        guesses=[]
        if not force_song:
            guesses.extend((name,score,"artist") for name,score,_ in process.extract(q,self.artist_index.keys(),scorer=fuzz.ratio,score_cutoff=86,limit=3))
        if not force_artist:
            guesses.extend((name,score,"song") for name,score,_ in process.extract(q,self.title_index.keys(),scorer=fuzz.ratio,score_cutoff=86,limit=3))
        guesses=[(name,score,kind) for name,score,kind in guesses if allowed((self.artist_index if kind=="artist" else self.title_index)[name])]
        guesses.sort(key=lambda x:x[1],reverse=True)
        if not guesses or (len(guesses)>1 and guesses[0][1]-guesses[1][1]<4):return [],set(),"none"
        name,_,kind=guesses[0]
        if kind=="artist":return artist_match(name),{name},kind
        return song_match(allowed(self.title_index[name]))

    def seed_indices(self,query,indian_only=False):
        ii,people,_=self.resolve(query,indian_only)
        return ii,people

    def suggestions(self, query, indian_only=False, limit=8):
        q=key(query)
        if len(q)<2:return []
        found=[]
        for kind,index in (("artist",self.artist_index),("song",self.title_index)):
            candidates=process.extract(q,index.keys(),scorer=fuzz.WRatio,score_cutoff=65,limit=limit*2)
            for name,score,_ in candidates:
                ids=[i for i in index[name] if not indian_only or self.indian_mask[i]]
                if not ids:continue
                if kind=="artist":
                    i=max(ids,key=lambda i:self.popularity[i])
                    label=next((a for a in self.df.iloc[i].artists if key(a)==name),name)
                    found.append((score,dict(label=label,subtitle="Artist",query="artist:"+label,kind=kind)))
                else:
                    seen=set()
                    for i in sorted(ids,key=lambda i:self.popularity[i],reverse=True)[:12]:
                        people=tuple(sorted(self.artist_sets[i]))
                        if people in seen:continue
                        seen.add(people);row=self.df.iloc[i]
                        found.append((score,dict(label=str(row["name"]),subtitle=", ".join(row.artists),query="track:"+str(row.id),kind=kind)))
                        if len(seen)>=3:break
        found.sort(key=lambda x:x[0],reverse=True)
        return [r for _,r in found[:limit]]

    def match_info(self,query,indian_only=False):
        ids,people,kind=self.resolve(query,indian_only)
        if not ids:return None
        i=max(ids,key=lambda i:self.popularity[i]);row=self.df.iloc[i]
        label=str(row["name"]) if kind=="song" else next((a for a in row.artists if key(a) in people),query)
        return dict(label=label,kind=kind,artists=row.artists,track_count=len(ids),representative=str(row["name"]),id=str(row.id),energy=round(float(row.energy),3),danceability=round(float(row.danceability),3),valence=round(float(row.valence),3),tempo=round(float(row.tempo),1))

    def prototypes(self,ids):
        if len(ids)<=1:return ids
        # Representative actual recordings, popular first, then diverse among the strongest catalog tracks.
        pool=sorted(ids,key=lambda i:self.popularity[i],reverse=True)[:60]
        chosen=[];titles=set()
        while pool and len(chosen)<8:
            if not chosen:i=pool[0]
            else:
                distances=1-np.max(self.matrix[pool] @ self.matrix[chosen].T,axis=1)
                quality=self.popularity[pool]/100
                i=pool[int(np.argmax(.75*distances+.25*quality))]
            chosen.append(i);titles.add(self.names[i])
            pool=[j for j in pool if self.names[j] not in titles]
        return chosen

    def recommend(self, query, n=5, seed=None, indian_only=False):
        ids,comparison,kind=self.resolve(query,indian_only)
        if not ids:return []
        anchors=self.prototypes(ids)
        # A candidate should match a real song from the artist, not a synthetic average.
        cos=np.clip(self.matrix @ self.matrix[anchors].T,-1,1)
        gaps=np.empty_like(cos)
        for j,i in enumerate(anchors):
            delta=np.abs(self.raw-self.raw[i])
            # Half/double tempo may describe the same perceived beat.
            bpm=self.vibe[:,3];ref=self.vibe[i,3]
            delta[:,3]=np.minimum(delta[:,3],np.minimum(np.abs(bpm-2*ref),np.abs(2*bpm-ref))+.07)
            gaps[:,j]=np.average(delta,axis=1,weights=self.raw_weights)
        combined=.9*cos-.65*gaps
        best=np.argmax(combined,axis=1)
        all_i=np.arange(len(self.df))
        audio=cos[all_i,best];gap=gaps[all_i,best]
        jaccard=np.array([len(comparison&a)/len(comparison|a) if comparison|a else 0 for a in self.artist_sets])
        score=.9*audio+.1*jaccard
        # Genre is a modest tie-break, never a substitute for sonic similarity.
        genre=np.array([len(g & self.genre_sets[anchors[b]])/len(g | self.genre_sets[anchors[b]]) if g | self.genre_sets[anchors[b]] else 0 for g,b in zip(self.genre_sets,best)],dtype=np.float32)
        rank=score-.65*gap+.07*genre
        if seed is not None:rank+=np.random.default_rng(seed).uniform(-.001,.001,len(rank))
        excluded=set(ids);seed_titles={self.names[i] for i in ids}
        # Automatically favor Indian tracks for an Indian seed; explicit mode is a strict filter.
        indian_seed=np.mean(self.indian_mask[ids])>=.75
        if indian_seed and not indian_only:rank+=.06*self.indian_mask
        eligible=[i for i in np.argsort(-rank,kind="stable") if i not in excluded and self.names[i] not in seed_titles and not (comparison & self.artist_sets[i]) and (not indian_only or self.indian_mask[i]) and audio[i]>=.20 and gap[i]<=.28]
        results=[];seen=set();artist_counts={}
        # At most two tracks per artist unless needed to fill a genuinely similar list.
        deferred=[]
        for i in eligible:
            primary=key(self.df.iloc[i].artists[0]) if self.df.iloc[i].artists else ""
            if artist_counts.get(primary,0)>=2:deferred.append(i);continue
            unique=(self.names[i],tuple(sorted(self.artist_sets[i])))
            if unique in seen:continue
            seen.add(unique);artist_counts[primary]=artist_counts.get(primary,0)+1
            results.append(self.result(i,anchors[best[i]],audio[i],gap[i],score[i]))
            if len(results)>=n:return results
        for i in deferred:
            unique=(self.names[i],tuple(sorted(self.artist_sets[i])))
            if unique in seen:continue
            seen.add(unique);results.append(self.result(i,anchors[best[i]],audio[i],gap[i],score[i]))
            if len(results)>=n:break
        return results

    def result(self,i,anchor,audio,gap,score):
        row=self.df.iloc[i];reference=self.df.iloc[anchor]
        return dict(id=str(row.id),name=str(row["name"]),artists=row.artists,year=int(row.year) if "year" in self.features else None,energy=float(row.energy),danceability=float(row.danceability),valence=float(row.valence),tempo=round(float(row.tempo),1),similarity=round(float(score),3),audio_similarity=round(float(audio),3),vibe_gap=round(float(gap),3),matched_track=str(reference["name"]),source="Audio similarity")
