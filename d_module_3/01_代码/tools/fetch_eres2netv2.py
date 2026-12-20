# -*- coding: utf-8 -*-
"""下载并校验 ERes2NetV2 ONNX（3D-Speaker，16 kHz）。

    python tools/fetch_eres2netv2.py            # 下载到 models/eres2netv2.onnx
    python tools/fetch_eres2netv2.py --check    # 只校验已有文件

模型约 68 MB，超过 GitHub 网页上传的单文件限制，仓库只保留本脚本和 SHA256。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = ("https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
       "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx?download=true")
SHA256 = "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5"
DEFAULT = os.path.join(BASE, "models", "eres2netv2.onnx")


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

    print("下载 ERes2NetV2（约 68 MB）…")
    request = urllib.request.Request(URL, headers={"User-Agent": "d-module/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response, \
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
