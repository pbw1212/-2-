import json, os
from dmodule import audio_io, sound_events
rows=[json.loads(l) for l in open("manifests/events_real_timeline.jsonl",encoding="utf-8")]
row=rows[0]
print("annotations", row["annotations"])
s,r=audio_io.load_16k(os.path.join(".",row["path"]))
det=sound_events.SoundEventDetector().detect(s,r)["events"]
print("n events", len(det))
for e in det[:12]: print(e)
