"""Run the matching MILC bytes codec and carry its archive in RGB volumes."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pixels
from volumes import check, destination, publish, sha

NAME = 'images.imgp'


def run_native(*args):
    exe = 'milc-cli.exe' if os.name == 'nt' else 'milc-cli'
    if getattr(sys, 'frozen', False):
        cli = Path(sys.executable).with_name(exe)
    else:
        target = Path(os.getenv('CARGO_TARGET_DIR') or Path(__file__).resolve().parents[2] / 'target')
        cli = Path(os.getenv('PIXPACK_MILC_CLI') or target / 'release' / exe)
    check(cli.is_file(), '找不到配套的 milc-cli，请完整解压发行包')
    subprocess.run([str(cli), *map(str, args)], check=True)


def snapshot(folder):
    items = pixels.input_manifest(folder)
    return {name: None if name.endswith('/') else sha(folder/name) for name in items}


def extract(src, tmp, out):
    payload = tmp/'payload'
    pixels.restore(src, payload)
    check(list(payload.iterdir()) == [payload/NAME] and (payload/NAME).is_file(),
          '未识别到图集归档，普通像素包请用菜单 7')
    run_native('decompress', payload/NAME, out)


def restore(src, dst):
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        tmp = Path(td)
        out = tmp/'unpacked'
        extract(src, tmp, out)
        publish(out, dst)


def pack(src, dst, speed='balanced', threads=4):
    check(src.is_dir(), '图集输入须为目录')
    dst = destination(dst, [src])
    print('图集 PNG 无加密。正在校验输入并进行文件字节无损压缩。', flush=True)
    before = snapshot(src)
    check(bool(before), '图集目录为空')
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        tmp = Path(td)
        archive, out = tmp/NAME, tmp/'images'
        run_native('compress', src.resolve(), archive, '--level', 'bytes', '--speed', speed,
                   '--threads', threads)
        pixels.pack(archive, out, workers=threads, optimize_png=True)
        extracted = tmp/'decoded'
        extract(out, tmp, extracted)
        check(before == snapshot(extracted) == snapshot(src),
              '文件清单、空目录或文件摘要不一致，请使用普通像素模式')
        publish(out, dst)
    print('图集已完整还原并核验 SHA-256', flush=True)
