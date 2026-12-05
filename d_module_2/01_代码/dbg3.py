import json, inspect
from dmodule import audio_io, sound_events
print(inspect.getsource(audio_io.energy_db))
print(inspect.getsource(audio_io.frame))
rows=[json.loads(l) for l in open("manifests/events_real_timeline.jsonl",encoding="utf-8")]
print(rows[0]["annotations"])
