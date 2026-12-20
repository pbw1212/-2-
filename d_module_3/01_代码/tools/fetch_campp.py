# -*- coding: utf-8 -*-
"""下载并校验 CAM++ ONNX（3D-Speaker，16 kHz）。

    python tools/fetch_campp.py            # 下载到 models/campplus.onnx
    python tools/fetch_campp.py --check    # 只校验已有文件

模型约 28 MB，超过 GitHub 网页上传的单文件限制，仓库里只保留本脚本和 SHA256。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
       "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx")
SHA256 = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
DEFAULT = os.path.join(BASE, "models", "campplus.onnx")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        if not os.path.exists(args.out):
            print("未找到：%s" % args.out)
            return 1
        ok = sha256(args.out) == SHA256
        print("%s  %s" % ("校验通过" if ok else "校验失败", args.out))
        return 0 if ok else 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out) and sha256(args.out) == SHA256:
        print("已存在且校验通过：%s" % args.out)
        return 0

    print("下载 CAM++（约 28 MB）…")
    request = urllib.request.Request(URL, headers={"User-Agent": "d-module/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response, \
            open(args.out + ".part", "wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    if sha256(args.out + ".part") != SHA256:
        os.remove(args.out + ".part")
        print("SHA256 校验失败，已删除临时文件")
        return 1
    os.replace(args.out + ".part", args.out)
    print("已保存：%s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
