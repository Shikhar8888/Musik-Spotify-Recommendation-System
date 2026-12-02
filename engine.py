import ast
import os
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
        df = df.dropna(subset=['name','id','artists']).drop_duplicates('id').copy()
        df['artists'] = df['artists'].map(artists)
        df[self.features] = df[self.features].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)
        df = df.dropna(subset=self.features).reset_index(drop=True)
        if df.empty: raise ValueError('No usable tracks')
        self.df = df
        self.names = df.name.astype(str).str.casefold().tolist()
        self.artist_sets = [set(a.casefold() for a in aa) for aa in df.artists]
        self.matrix = normalize(StandardScaler().fit_transform(df[self.features])).astype(np.float32)

    def recommend(self, query, n=5, seed=None):
        q = query.strip().casefold()
        if not q: return []
        artist_ids = [i for i,a in enumerate(self.artist_sets) if q in a]
        song_ids = [i for i,name in enumerate(self.names) if q in name]
        if not artist_ids and not song_ids:
            match = process.extractOne(q, self.names, scorer=fuzz.ratio, score_cutoff=80)
            if not match or match[1] <= 80: return []
            song_ids = [i for i,name in enumerate(self.names) if name == match[0]]
        if artist_ids:
            ids, comparison = artist_ids, {q}
        else:
            ids = song_ids
            first = self.df.iloc[ids[0]].artists
            comparison = {first[0].casefold()} if first else set()
        cosine = self.matrix @ self.matrix[ids].mean(axis=0)
        jaccard = np.array([len(comparison & a)/len(comparison | a) if comparison | a else 0 for a in self.artist_sets])
        score = .9*cosine + .1*jaccard
        rng = np.random.default_rng(seed)
        noisy = score + rng.uniform(-.01,.01,len(score))
        excluded = set(ids)
        eligible = [i for i in np.argsort(-noisy) if i not in excluded and not (comparison & self.artist_sets[i])]
        pool = eligible[:20]; rng.shuffle(pool)
        results = []
        for i in pool:
            row = self.df.iloc[i]
            if any(x['id']==str(row.id) for x in results): continue
            results.append(dict(id=str(row.id), name=str(row['name']), artists=row.artists, year=int(row.year) if "year" in self.features else None, energy=float(row.energy), danceability=float(row.danceability), valence=float(row.valence), similarity=round(float(score[i]),3)))
            if len(results)>=n: break
        return results
