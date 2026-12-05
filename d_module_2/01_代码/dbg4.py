import json, os
from dmodule import audio_io, sound_events
rows=[json.loads(l) for l in open("manifests/events_real_timeline.jsonl",encoding="utf-8")]
for row in rows[:3]:
    s,r=audio_io.load_16k(os.path.join(".",row["path"]))
    det=sound_events.SoundEventDetector().detect(s,r)["events"]
    print(row["tag"], "ann", [(a["type"],a["start_ms"],a["end_ms"]) for a in row["annotations"]])
    print("   det", [(e["type"],e["start_ms"],e["end_ms"],round(e["score"],2)) for e in det])
