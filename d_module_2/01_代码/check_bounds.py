import json, os
from dmodule import audio_io, sound_events as se
det = se.SoundEventDetector(config=json.load(open("config/sound_events.json", encoding="utf-8")))
for line in open("manifests/events_timeline.jsonl", encoding="utf-8"):
    row = json.loads(line)
    s, r = audio_io.read_wav(row["path"]); s, r = audio_io.resample(s, r)
    events = det.detect(s, r)["events"]
    print(row["tag"])
    for ann in row["annotations"]:
        near = [e for e in events if e["type"] == ann["type"] and abs(e["start_ms"]-ann["start_ms"]) < 1000]
        if near:
            e = near[0]
            print("  %-12s truth %d-%d  pred %d-%d  dstart=%+d dend=%+d" % (ann["type"], ann["start_ms"], ann["end_ms"], e["start_ms"], e["end_ms"], e["start_ms"]-ann["start_ms"], e["end_ms"]-ann["end_ms"]))
