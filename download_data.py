"""
download_data.py
================
표준 테스트셋(cv19_test_images.zip, 20장, 약 48 MB)을 내려받아
data/images/01.png ~ 20.png 로 저장합니다.

zip 안의 파일 이름은 한국어(UTF-8)인데 zip 헤더에 UTF-8 플래그가 없어서
파이썬 zipfile이 cp437로 잘못 읽습니다. 이를 다시 UTF-8로 복원한 뒤
data/conditions.csv 의 original_name 과 대응시켜 번호를 붙입니다.

사용법:
    python download_data.py            # 내려받기 + 압축 해제 (이미 있으면 건너뜀)
    python download_data.py --force    # 다시 내려받기
"""

import argparse
import csv
import os
import unicodedata
import urllib.request
import zipfile

URL = "https://download.codyssey.kr/cv19_test_images.zip"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ZIP_PATH = os.path.join(DATA_DIR, "cv19_test_images.zip")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
CONDITIONS_CSV = os.path.join(DATA_DIR, "conditions.csv")


def load_conditions(path=CONDITIONS_CSV):
    """conditions.csv 를 읽어 행(dict) 목록을 반환합니다."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fix_name(info):
    """cp437로 잘못 해석된 zip 파일 이름을 UTF-8로 복원하고 NFC로 정규화합니다."""
    name = info.filename
    if not info.flag_bits & 0x800:  # UTF-8 플래그가 없을 때만 복원
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return unicodedata.normalize("NFC", os.path.basename(name))


def main():
    parser = argparse.ArgumentParser(description="표준 테스트 이미지 내려받기")
    parser.add_argument("--force", action="store_true", help="이미 있어도 다시 내려받기")
    args = parser.parse_args()

    rows = load_conditions()
    targets = {unicodedata.normalize("NFC", r["original_name"]): r["id"] for r in rows}
    os.makedirs(IMAGE_DIR, exist_ok=True)

    if args.force or not os.path.exists(ZIP_PATH):
        print(f"내려받는 중: {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH)

    saved = 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for info in z.infolist():
            name = _fix_name(info)
            if name not in targets:
                continue
            out = os.path.join(IMAGE_DIR, f"{targets[name]}.png")
            if args.force or not os.path.exists(out):
                with open(out, "wb") as f:
                    f.write(z.read(info))
            saved += 1
    print(f"{saved}/{len(rows)}장 준비 완료 -> {IMAGE_DIR}")
    if saved != len(rows):
        print("경고: conditions.csv 의 일부 파일을 zip에서 찾지 못했습니다.")


if __name__ == "__main__":
    main()
