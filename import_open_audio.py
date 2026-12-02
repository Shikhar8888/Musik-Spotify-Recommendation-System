"""Import compatible feature JSON; run offline, not on the web server."""
import argparse,json
from pathlib import Path
from open_audio import extract,valid_id

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();seen=set();count=0
    tmp=args.output.with_suffix(".tmp")
    with args.manifest.open(encoding="utf-8") as source,tmp.open("w",encoding="utf-8") as out:
        for line in source:
            try:
                r=json.loads(line);mid=valid_id(r["mbid"])
                if not mid or mid in seen:continue
                low=json.loads((args.manifest.parent/r["low"]).read_text(encoding="utf-8"))
                high=json.loads((args.manifest.parent/r["high"]).read_text(encoding="utf-8"))
                identity={"name":r["name"],"artists":r["artists"]} if r.get("name") and r.get("artists") else None
                row=extract(low,high,identity)
                if not row:continue
                out.write(json.dumps(dict(row,mbid=mid),ensure_ascii=False)+"\n")
                seen.add(mid);count+=1
            except (ValueError,TypeError,KeyError,OSError):continue
    tmp.replace(args.output);print("Imported",count,"valid independent recordings")
if __name__=="__main__":main()
