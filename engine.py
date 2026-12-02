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
        weights = np.sqrt([VIBE_WEIGHTS.get(f,1.0) for f in self.features])
        self.matrix = normalize(StandardScaler().fit_transform(df[self.features])*weights).astype(np.float32)
        self.vibe = df[["danceability","energy","valence","tempo"]].to_numpy(dtype=np.float32)
        self.vibe[:,3] /= 200.0

    def mark_indian_artists(self, artists):
        # Metadata identifies Indian artists only; it is never used as audio evidence.
        for name in artists:
            for i in self.artist_index.get(key(name),[]):
                self.indian_mask[i]=True

    def seed_indices(self, query, indian_only=False):
        q=key(query)
        if not q:return [],set()
        if q in self.artist_index:
            ids=list(self.artist_index[q])
            if indian_only:ids=[i for i in ids if self.indian_mask[i]]
            return ids,{q}
        ids=list(self.title_index.get(q,[]))
        if indian_only:ids=[i for i in ids if self.indian_mask[i]]
        if not ids:
            partial=[i for i,name in enumerate(self.names) if q in name and (not indian_only or self.indian_mask[i])]
            if partial:
                # Prefer shorter title matches rather than average unrelated recordings.
                shortest=min(partial,key=lambda i:len(self.names[i]))
                ids=[i for i in partial if self.names[i]==self.names[shortest]]
        if not ids:
            choices=self.title_index.keys() if not indian_only else [t for t,ii in self.title_index.items() if any(self.indian_mask[i] for i in ii)]
            match=process.extractOne(q,choices,scorer=fuzz.ratio,score_cutoff=85)
            if not match:return [],set()
            ids=[i for i in self.title_index[match[0]] if not indian_only or self.indian_mask[i]]
        if not ids:return [],set()
        # Select a representative recording, then retain versions by that artist only.
        first=max(ids,key=lambda i:self.df.iloc[i].popularity)
        comparison=self.artist_sets[first]
        ids=[i for i in ids if self.artist_sets[i]&comparison] or [first]
        return ids,comparison

    def recommend(self, query, n=5, seed=None, indian_only=False):
        ids,comparison=self.seed_indices(query,indian_only)
        if not ids:return []
        # Maintain 90/10 hybrid similarity, with stronger audio-vibe dimensions.
        centroid=self.matrix[ids].mean(axis=0)
        length=np.linalg.norm(centroid)
        if length>0:centroid=centroid/length
        cosine=np.clip(self.matrix @ centroid,-1,1)
        jaccard=np.array([len(comparison&a)/len(comparison|a) if comparison|a else 0 for a in self.artist_sets])
        score=.9*cosine+.1*jaccard
        profile=np.median(self.vibe[ids],axis=0)
        gap=np.average(np.abs(self.vibe-profile),axis=1,weights=[3,3,2.5,2])
        # Penalize raw vibe differences so similar standardized vectors cannot hide a different energy/tempo.
        rank=score-.30*gap
        rng=np.random.default_rng(seed)
        rank=rank+rng.uniform(-.002,.002,len(rank))
        excluded=set(ids);seed_titles={self.names[i] for i in ids}
        eligible=[i for i in np.argsort(-rank) if i not in excluded and self.names[i] not in seed_titles and not (comparison & self.artist_sets[i]) and (not indian_only or self.indian_mask[i])]
        results=[];seen=set()
        for i in eligible:
            row=self.df.iloc[i]
            unique=(self.names[i],tuple(sorted(self.artist_sets[i])))
            if unique in seen:continue
            seen.add(unique)
            results.append(dict(id=str(row.id),name=str(row["name"]),artists=row.artists,year=int(row.year) if "year" in self.features else None,energy=float(row.energy),danceability=float(row.danceability),valence=float(row.valence),tempo=round(float(row.tempo),1),similarity=round(float(score[i]),3),audio_similarity=round(float(cosine[i]),3),vibe_gap=round(float(gap[i]),3),source="Audio similarity"))
            if len(results)>=n:break
        return results
