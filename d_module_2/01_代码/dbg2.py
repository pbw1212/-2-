import json, os
from dmodule import audio_io, sound_events
rows=[json.loads(l) for l in open("manifests/events_real_timeline.jsonl",encoding="utf-8")]
for row in rows[:2]:
    print(row["tag"], row["annotations"])
    s,r=audio_io.load_16k(os.path.join(".",row["path"]))
    det=sound_events.SoundEventDetector().detect(s,r)["events"]
    print("  det", [(e["type"],e["start_ms"],e["end_ms"],e["score"]) for e in det][:8])
