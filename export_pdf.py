"""
export_pdf.py
=============
(보너스 3) 스캔 결과 이미지를 PDF 파일로 저장합니다.
미션 규칙상 이 보너스에서만 PDF 생성 라이브러리(Pillow) 사용이 허용됩니다.

사용법:
    python export_pdf.py output/scanned_*.png              # 여러 장을 한 PDF로 (기본: output/scanned.pdf)
    python export_pdf.py output/scanned_01.png -o a.pdf
"""

import argparse
import glob
import os

import cv2


def save_pdf(images, path, dpi=200):
    """OpenCV 이미지(BGR 또는 흑백) 목록을 한 페이지에 한 장씩 PDF로 저장합니다."""
    from PIL import Image  # 보너스 3 전용 의존성이므로 필요할 때만 불러옴

    pages = []
    for img in images:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
        pages.append(Image.fromarray(rgb).convert("RGB"))
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=dpi)
    return path


def main():
    from scanner import imread

    parser = argparse.ArgumentParser(description="스캔 이미지를 PDF로 저장")
    parser.add_argument("images", nargs="+", help="이미지 경로 (와일드카드 가능)")
    parser.add_argument("-o", "--output", default=os.path.join("output", "scanned.pdf"))
    args = parser.parse_args()

    paths = sorted(p for pattern in args.images for p in glob.glob(pattern))
    if not paths:
        raise SystemExit("저장할 이미지를 찾지 못했습니다.")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    try:
        images = [imread(p) for p in paths]
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"오류: {e}")
    save_pdf(images, args.output)
    print(f"{len(paths)}쪽 PDF 저장: {args.output}")


if __name__ == "__main__":
    main()
