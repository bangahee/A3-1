"""
app.py
======
문서 스캐너 애플리케이션. 이미지 경로를 입력하면 바로 실행되며, 처리 과정을
5개의 윈도우로 단계별 시각화하고 트랙바로 파라미터를 실시간 조절할 수 있습니다.

    [1. Original]      검출용으로 축소한 원본
    [2. Preprocessed]  Grayscale + 가우시안 블러
    [3. Edges]         Canny 엣지 + 모폴로지 닫힘
    [4. Contours]      후보 윤곽선(초록)과 검출된 문서 사각형(빨강)
    [5. Result]        투시 변환 + 적응형 이진화 결과
    [Controls]         트랙바: Blur, Canny Low, Canny High, Close, Block, C

키 조작:
    s : 현재 결과를 output/ 에 저장 (scanned_*.png, warped_*.png, detect_*.png)
    p : 현재 결과를 PDF로 저장 (보너스 3, Pillow 필요)
    q 또는 ESC : 종료

사용법:
    python app.py data/images/01.png          # 경로를 인자로 전달
    python app.py                             # 실행 후 경로를 입력
    python app.py data/images/07.png --no-gui --blur 3 --low 10 --high 100
                                              # GUI 없는 환경(Colab 등): 단계별 이미지를 파일로 저장
"""

import argparse
import os

import cv2
import numpy as np

from scanner import Params, draw_detection, imread, imwrite, scan

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "output")
VIEW_HEIGHT = 480          # 각 윈도우에 표시할 높이 (px)
WINDOWS = ["1. Original", "2. Preprocessed", "3. Edges", "4. Contours", "5. Result"]
CONTROLS = "Controls"

# (트랙바 이름, Params 필드, 최댓값). 블러·블록 크기는 짝수가 들어오면 파이프라인에서 홀수로 바꿉니다.
TRACKBARS = [
    ("Blur Kernel", "blur", 31),
    ("Canny Low", "canny_low", 255),
    ("Canny High", "canny_high", 255),
    ("Close Kernel", "close", 25),
    ("Thresh Block", "block_size", 99),
    ("Thresh C", "C", 30),
]


def fit(image, height=VIEW_HEIGHT):
    """표시용으로 높이를 맞춰 축소합니다."""
    scale = height / image.shape[0]
    return cv2.resize(image, (max(1, int(image.shape[1] * scale)), height))


def stage_images(image, result):
    """파이프라인 결과에서 5개 윈도우에 띄울 이미지를 만듭니다."""
    contours = draw_detection(image, result)
    if result["scanned"] is not None:
        final = result["scanned"]
    else:
        final = np.full((VIEW_HEIGHT, int(VIEW_HEIGHT * 0.7)), 40, np.uint8)
        cv2.putText(final, "No document", (20, VIEW_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, 255, 2)
    return [result["small"], result["blurred"], result["edges"], contours, final]


def save_result(image, result, name):
    """결과물을 output/ 에 저장하고 저장한 경로 목록을 반환합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paths = []
    detect_path = os.path.join(OUTPUT_DIR, f"detect_{name}.jpg")
    imwrite(detect_path, draw_detection(image, result))
    paths.append(detect_path)
    if result["scanned"] is not None:
        for key in ("scanned", "warped"):
            path = os.path.join(OUTPUT_DIR, f"{key}_{name}.png")
            imwrite(path, result[key])
            paths.append(path)
    return paths


def run_no_gui(image, params, name):
    """GUI가 없는 환경: 단계별 이미지를 파일로 저장합니다."""
    result = scan(image, params)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    strip = []
    for title, img in zip(WINDOWS, stage_images(image, result)):
        stage = title.split(". ")[1].lower()
        imwrite(os.path.join(OUTPUT_DIR, f"{name}_{stage}.png"), img)
        tile = fit(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img)
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (30, 30, 30), -1)
        cv2.putText(tile, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        strip.append(cv2.copyMakeBorder(tile, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    # 5단계를 한 장으로 이어 붙인 요약 이미지
    imwrite(os.path.join(OUTPUT_DIR, f"{name}_stages.png"), cv2.hconcat(strip))
    paths = save_result(image, result, name)
    status = "검출 성공" if result["quad"] is not None else "문서를 찾지 못함"
    print(f"{status}. 단계별 이미지와 결과를 {OUTPUT_DIR} 에 저장했습니다.")
    for p in paths:
        print(" -", os.path.relpath(p, ROOT))


def run_gui(image, params, name):
    for i, title in enumerate(WINDOWS):
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.moveWindow(title, 40 + (i % 3) * 420, 40 + (i // 3) * 560)
    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS, 420, 300)
    cv2.moveWindow(CONTROLS, 40 + 2 * 420, 40 + 560)
    for label, field, maximum in TRACKBARS:
        cv2.createTrackbar(label, CONTROLS, int(getattr(params, field)), maximum, lambda _v: None)

    last = None
    print("트랙바로 파라미터를 조절하세요.  s: 저장  p: PDF 저장  q/ESC: 종료")
    while True:
        for label, field, _ in TRACKBARS:
            setattr(params, field, cv2.getTrackbarPos(label, CONTROLS))
        current = tuple(params.as_dict().values())
        if current != last:                 # 값이 바뀌었을 때만 다시 계산
            result = scan(image, params)
            for title, img in zip(WINDOWS, stage_images(image, result)):
                cv2.imshow(title, fit(img))
            last = current

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            for p in save_result(image, result, name):
                print("저장:", os.path.relpath(p, ROOT))
        if key == ord("p"):
            if result["scanned"] is None:
                print("검출된 문서가 없어 PDF를 만들 수 없습니다.")
            else:
                from export_pdf import save_pdf
                path = os.path.join(OUTPUT_DIR, f"scanned_{name}.pdf")
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                save_pdf([result["scanned"]], path)
                print("PDF 저장:", os.path.relpath(path, ROOT))
        # 사용자가 윈도우를 닫으면 종료
        if cv2.getWindowProperty(WINDOWS[0], cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    print("현재 파라미터:", params.as_dict())


def main():
    parser = argparse.ArgumentParser(description="문서 스캐너 (트랙바 GUI)")
    parser.add_argument("image", nargs="?", help="입력 이미지 경로 (생략하면 실행 후 입력)")
    parser.add_argument("--no-gui", action="store_true", help="GUI 없이 결과를 파일로 저장")
    d = Params()
    parser.add_argument("--blur", type=int, default=d.blur)
    parser.add_argument("--low", type=int, default=d.canny_low)
    parser.add_argument("--high", type=int, default=d.canny_high)
    parser.add_argument("--close", type=int, default=d.close)
    parser.add_argument("--block", type=int, default=d.block_size)
    parser.add_argument("--C", type=int, default=d.C)
    args = parser.parse_args()

    path = args.image or input("이미지 경로를 입력하세요: ").strip().strip("'\"")
    try:
        image = imread(path)
    except (FileNotFoundError, ValueError) as e:
        # 잘못된 경로는 traceback 대신 원인과 사용법을 안내하고 종료합니다.
        raise SystemExit(f"오류: {e}\n사용법: python app.py <이미지 경로>  (예: python app.py data/images/01.png)")
    params = Params(blur=args.blur, canny_low=args.low, canny_high=args.high, close=args.close,
                    block_size=args.block, C=args.C)
    name = os.path.splitext(os.path.basename(path))[0]
    if args.no_gui:
        run_no_gui(image, params, name)
    else:
        run_gui(image, params, name)


if __name__ == "__main__":
    main()
