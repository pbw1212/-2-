"""Offline D -> C wiring check with one synthetic recording, no saved voiceprints."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from b_module.paralinguistic.protocol import AudioReady
from c_module.dialog import DialogService
from c_module.tests.test_services import Chat
from .side_channels import DAnalyser, D_CODE


def check(wav, speaker_config=None):
    audio, rate = sf.read(wav, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("演示音频应为 16 kHz 单声道")
    with tempfile.TemporaryDirectory() as tmp:
        config = D_CODE / "config"
        analyser = DAnalyser(speaker_config or config / "speaker_campp.json", Path(tmp) / "demo.json",
                             config / "sound_events_yamnet.json")
        if analyser.unavailable:
            raise RuntimeError(f"模型加载失败 {analyser.unavailable}")
        # The same synthetic clip is used for enrollment and lookup. This
        # checks embedding, event transport and identity gating, not accuracy.
        embedding = analyser.matcher.enroll("p001", audio, rate)
        if not np.all(np.isfinite(embedding)):
            raise ValueError("无效声纹")
        ready = AudioReady("sample", 1, wav, None, rate, 1, "pcm_s16le",
                           0, 1000 * len(audio) / rate, "ok", None, 0)
        profile, acoustic = analyser(ready)
        if (profile["payload"].get("profile_id") != "p001"
                or profile["payload"]["match_status"] != "matched"
                or acoustic["payload"]["status"] != "ok"):
            raise RuntimeError("未取得声纹匹配或声音事件检测结果")
        with DialogService(phase3=True, unified_services=True, continuous=True) as service:
            chat = Chat(service, "sample")
            chat.ack(chat.opening)
            service.handle(profile)
            service.handle(acoustic)
            if chat.say("用药查询")["action"] != "ask_identity":
                raise RuntimeError("声纹匹配后未请求本人确认")
            if "模拟处方" not in chat.say("是我")["reply_text"]:
                raise RuntimeError("确认后未读取模拟处方")
    print("[PASS] CAM++ 同音频自匹配、YAMNet 推理、C 本人确认及模拟处方查询。未保存声纹。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--speaker-config", type=Path)
    args = parser.parse_args()
    check(args.wav.resolve(), args.speaker_config)
