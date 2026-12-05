import json
from dmodule import audio_io, sound_events
row=[json.loads(l) for l in open("manifests/vocalsound_test.jsonl",encoding="utf-8") if json.loads(l)["source_label"]=="Cough"][0]
x,r=audio_io.load_16k(row["path"])
st=audio_io.voiced_stats(x,r); print("len",len(x)/r,"segments",st["segments"][:3], "voiced_ms", st["voiced_ms"])
seg=st["segments"]
y=x[int(seg[0][0]*r):int(seg[-1][1]*r)] if seg else x
print("trim len",len(y)/r)
det=sound_events.SoundEventDetector().detect(y,r)["events"]
print("events",det)
