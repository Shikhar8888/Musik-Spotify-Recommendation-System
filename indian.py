"""Independent Bollywood metadata discovery; no invented audio features."""
import csv, io, logging, os, re, zipfile
from pathlib import Path
from urllib.parse import quote
from collections import Counter
import random
import requests
from rapidfuzz import process, fuzz

ROOT=Path(__file__).resolve().parent
DEST=ROOT/"indian_catalog.csv"
SOURCE="https://codeload.github.com/MrAsacker/bollywood-songs-metadata/zip/refs/heads/main"

def download_catalog():
    if DEST.exists(): return
    try:
        data=bytearray()
        with requests.get(SOURCE,stream=True,timeout=(8,60)) as r:
            r.raise_for_status()
            for chunk in r.iter_content(65536):
                data.extend(chunk)
                if len(data)>50*1024*1024: raise ValueError("Catalog archive too large")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            def rows(folder):
                for info in z.infolist():
                    if not any("/data/raw/"+name+"/" in info.filename for name in (folder,folder+" data")) or not info.filename.lower().endswith(".csv"): continue
                    if info.file_size>40*1024*1024: continue
                    with z.open(info) as raw:
                        yield from csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig",errors="replace"))
            albums={r.get("album_uuid"):r for r in rows("albums")}
            seen=set(); records=[]
            for r in rows("songs"):
                title=(r.get("song_title") or "").strip()
                singers=(r.get("song_singers") or r.get("singers") or "").strip()
                if not title or not singers: continue
                a=albums.get(r.get("album_uuid"),{})
                album=(a.get("album_title") or "").strip()
                key=(title.casefold(),singers.casefold(),album.casefold())
                if key in seen: continue
                seen.add(key)
                records.append(dict(name=title,artists=singers,album=album,year=a.get("album_year") or "",composer=a.get("album_music_director") or a.get("music_director") or ""))
            if len(records)<1000: raise ValueError("Unexpected metadata schema or incomplete catalog")
            tmp=DEST.with_suffix(".tmp")
            with tmp.open("w",encoding="utf-8",newline="") as out:
                w=csv.DictWriter(out,fieldnames=["name","artists","album","year","composer"]);w.writeheader();w.writerows(records)
            for info in z.infolist():
                if info.filename.count("/")==1 and info.filename.endswith("/LICENSE"):
                    (ROOT/"indian_catalog.LICENSE").write_bytes(z.read(info));break
            tmp.replace(DEST)
            print("Indian metadata records:",len(records))
    except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
        logging.warning("Indian catalog optional download failed: %s",exc)

def norm(s): return " ".join(re.findall(r"\w+",str(s).casefold()))

class IndianCatalog:
    def __init__(self,path=DEST):
        self.rows=[];self.artist_index={};self.title_index={}
        if not Path(path).exists(): return
        with open(path,encoding="utf-8-sig",newline="") as file:
            for row in csv.DictReader(file):
                people=[a.strip() for a in re.split(r"[,;]",row["artists"]) if a.strip()]
                if not people or not row["name"]: continue
                try: year=int(float(row["year"]))
                except (ValueError,TypeError): year=None
                row.update(artists=people,year=year)
                i=len(self.rows);self.rows.append(row)
                self.title_index.setdefault(norm(row["name"]),[]).append(i)
                for a in people:self.artist_index.setdefault(norm(a),[]).append(i)
    def recommend(self,q,n=5):
        key=norm(q)
        if not key:return []
        seeds=self.artist_index.get(key) or self.title_index.get(key)
        if not seeds and self.title_index:
            match=process.extractOne(key,self.title_index.keys(),scorer=fuzz.ratio,score_cutoff=92)
            if match:seeds=self.title_index[match[0]]
        if not seeds:return []
        seeds=sorted(seeds,key=lambda i:self.rows[i]["year"] or 0,reverse=True)[:30]
        selected=[self.rows[i] for i in seeds]
        people=set(norm(a) for r in selected for a in r["artists"])
        comps=set(norm(r["composer"]) for r in selected if r["composer"])
        albums=set(norm(r["album"]) for r in selected if r["album"])
        years=[r["year"] for r in selected if r["year"]]
        center=sorted(years)[len(years)//2] if years else None
        scored=[]
        for i,r in enumerate(self.rows):
            if i in seeds or norm(r["name"])==key or key in {norm(a) for a in r["artists"]}:continue
            overlap=len(people & {norm(a) for a in r["artists"]})
            score=3*bool(overlap)+4*(norm(r["composer"]) in comps)+5*(norm(r["album"]) in albums)
            if center and r["year"]:score+=max(0,1-abs(center-r["year"])/12)
            if score>1: scored.append((score,i))
        scored.sort(reverse=True)
        pool=scored[:25];random.shuffle(pool)
        result=[];seen=set()
        for score,i in pool:
            r=self.rows[i];k=(norm(r["name"]),norm(r["artists"][0]))
            if k in seen:continue
            seen.add(k)
            result.append(dict(id="indian-"+str(i),name=r["name"],artists=r["artists"],year=r["year"],album=r["album"],energy=None,danceability=None,similarity=None,source="Indian metadata",reason="Related soundtrack, composer or collaborators"))
            if len(result)>=n:break
        return result

if __name__=="__main__":download_catalog()
