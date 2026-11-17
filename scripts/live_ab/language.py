import json, sys, numpy as np, soundfile as sf, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from decisions import decisions, auc
from transformers import WhisperForConditionalGeneration, WhisperProcessor
M="data/raw/whisper-small"
proc=WhisperProcessor.from_pretrained(M); model=WhisperForConditionalGeneration.from_pretrained(M).eval()
tok=proc.tokenizer
def lang_of(x):
    f=proc(x,sampling_rate=16000,return_tensors="pt").input_features
    with torch.no_grad():
        ids=model.detect_language(f)
    return tok.decode(ids[0]).strip("<|>")
for d in sys.argv[1:]:
    ev,o=decisions(d+"/events.jsonl"); wav,_=sf.read(d+"/session.wav",dtype="float32")
    # each decision: language of the speech in the 6 s before it (her current turn)
    for x in o:
        a=wav[max(0,int((x["t"]-6.2)*16000)):int((x["t"]-0.2)*16000)]
        x["lang"]=lang_of(a)
    print(f"\n== {d.split('/')[-1]}")
    for L in sorted(set(x["lang"] for x in o)):
        s=[x for x in o if x["lang"]==L]; e=[x for x in s if x["truth"]=="end"]; pz=[x for x in s if x["truth"]=="pause"]
        cut=sum(x["dec"]=="end" and x["truth"]=="pause" for x in s); eot=sum(x["dec"]=="end" for x in s)
        print(f"  {L}: checks {len(s):>3}  ends {len(e):>2}  pauses {len(pz):>3}  AUC {auc([x['truth']=='end' for x in s],[x['p'] for x in s]):.3f}  "
              f"P ends med {np.median([x['p'] for x in e]) if e else float('nan'):.2f}  P pauses med {np.median([x['p'] for x in pz]) if pz else float('nan'):.2f}  "
              f"pauses P>=0.8 {sum(x['p']>=0.8 for x in pz)}  model ends {eot} -> proxy cut-ins {cut}")
    json.dump(o,open(d+"/decisions-lang.json","w"),indent=1)
