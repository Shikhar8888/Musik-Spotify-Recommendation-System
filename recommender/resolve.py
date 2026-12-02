"""Conservative recording/artist resolution and a small explicit transliteration alias table."""
import re,unicodedata
from rapidfuzz import process,fuzz
ALIASES={"अरिजीत":"arijit","अरिजीत सिंह":"arijit singh","arijit":"arijit singh","श्रेया घोषाल":"shreya ghoshal","दिलजीत दोसांझ":"diljit dosanjh"}
def normalized(value):
    s=unicodedata.normalize("NFKD",str(value).casefold())
    # Strip Latin accent marks only; retain meaningful Indic marks.
    out=[];latin=False
    for c in s:
        if not unicodedata.combining(c):latin="LATIN" in unicodedata.name(c,"");out.append(c)
        elif not latin:out.append(c)
    return " ".join("".join(out).split())
def resolve(engine,q,indian=False):
    raw=q.strip();text=ALIASES.get(normalized(raw),raw)
    if raw.startswith("artist:"):
        name=raw[7:].strip();text="artist:"+ALIASES.get(normalized(name),name)
    if not raw:return [],set(),"none",[]
    # Distinguish recordings sharing a title unless an artist was selected.
    k=normalized(text)
    if k in engine.title_index and k not in engine.artist_index:
        ids=[i for i in engine.title_index[k] if not indian or engine.indian_mask[i]]
        groups={tuple(sorted(engine.artist_sets[i])) for i in ids}
        if len(groups)>1:
            opts=engine.suggestions(k,indian,limit=12)
            matches=[x for x in opts if x["kind"]=="song" and normalized(x["label"])==k]
            if len(matches)>1:return [],set(),"ambiguous",matches[:3]
    ids,people,kind=engine.resolve(text,indian)
    if ids:return ids,people,kind,[]
    # Diacritics, reordered tokens and transliteration fallback with an ambiguity margin.
    choices=[]
    for typ,index in (("artist",engine.artist_index),("song",engine.title_index)):
        if raw.startswith("artist:") and typ!="artist":continue
        target=normalized(text.split(":",1)[1] if text.startswith(("artist:","song:")) else text)
        if len(target)<3:continue
        for label,score,_ in process.extract(target,index.keys(),processor=normalized,scorer=fuzz.token_set_ratio,score_cutoff=85,limit=3):
            if indian and not any(engine.indian_mask[i] for i in index[label]):continue
            choices.append((score,typ,label))
    choices.sort(reverse=True)
    if raw.startswith("artist:") and not choices:return [],set(),"none",[]
    if choices and (len(choices)==1 or choices[0][0]-choices[1][0]>=5):
        _,typ,label=choices[0]
        ids,people,kind=engine.resolve(("artist:" if typ=="artist" else "song:")+label,indian)
        if ids:return ids,people,kind,[]
    return [],set(),"ambiguous" if choices else "none",engine.suggestions(raw,indian,limit=3)
