import json, sys, numpy as np
def decisions(path):
    ev=[json.loads(l) for l in open(path,encoding="utf-8")]
    out=[]
    for i,e in enumerate(ev):
        if e["type"] not in ("hold","end_of_turn") or e.get("p") is None or e.get("bot_speaking"): continue
        rest=ev[i+1:]
        if e["type"]=="hold":
            nxt=next((r for r in rest if r["type"] in ("resume","end_of_turn","speech_start")),None)
            if nxt is None: continue
            truth = "pause" if nxt["type"] in ("resume","speech_start") else "end"
            out.append(dict(t=e["t"],p=e["p"],dec="hold",truth=truth,turn_speech=e["speech_s"]))
        else:
            st=next((r for r in rest if r["type"] in ("speech_start","resume")),None)
            gap = st["t"]-e["t"] if st else 99
            truth = "pause" if gap<=0.25 else "end"
            out.append(dict(t=e["t"],p=e["p"],dec="end",truth=truth,gap=gap,turn_speech=e["speech_s"]))
    return ev,out
def auc(y,p):
    y=np.array(y,bool);p=np.array(p);pos,neg=p[y],p[~y]
    if len(pos)==0 or len(neg)==0: return float("nan")
    return float(((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
for d in (sys.argv[1:] if __name__ == "__main__" else []):
    ev,o=decisions(d+"/events.jsonl")
    s=json.load(open(d+"/summary.json"))
    y=[x["truth"]=="end" for x in o]; p=[x["p"] for x in o]
    ends=[x for x in o if x["truth"]=="end"]; pauses=[x for x in o if x["truth"]=="pause"]
    cut=[x for x in o if x["dec"]=="end" and x["truth"]=="pause"]
    late=[x for x in o if x["dec"]=="hold" and x["truth"]=="end"]
    eot=[x for x in o if x["dec"]=="end"]
    print(f"\n== {d.split('/')[-1]}  {s['model'].split(chr(92))[1]}  {s['seconds']:.0f}s  model checks {len(o)}")
    print(f"  real ends {len(ends)}  pauses {len(pauses)}   AUC on her voice {auc(y,p):.3f}")
    print(f"  P at real ends  median {np.median([x['p'] for x in ends]):.2f}  [{np.percentile([x['p'] for x in ends],25):.2f}-{np.percentile([x['p'] for x in ends],75):.2f}]")
    print(f"  P at pauses     median {np.median([x['p'] for x in pauses]):.2f}  [{np.percentile([x['p'] for x in pauses],25):.2f}-{np.percentile([x['p'] for x in pauses],75):.2f}]   pauses with P>=0.8: {sum(x['p']>=0.8 for x in pauses)}")
    print(f"  ends by model @0.2s {len(eot)}, of them proxy cut-ins (speech within 0.25 s) {len(cut)} ({len(cut)/max(len(eot),1):.0%})")
    print(f"  real ends missed -> fallback 1.0s: {len(late)} of {len(ends)} ({len(late)/max(len(ends),1):.0%})")
    for thr in (0.6,0.7,0.8,0.9):
        c=sum(x['p']>=thr for x in pauses); l=sum(x['p']<thr for x in ends)
        print(f"    thr {thr}: cut-ins {c:>2}/{len(pauses)}  late {l:>2}/{len(ends)}")
