"""
webcam.py
=========
(선택 과제) 웹캠 보드: 실시간 프레임에서 문서를 검출해 윤곽선을 표시합니다.

키 조작:
    s : 현재 프레임에서 문서를 펴서 output/webcam_YYYYmmdd_HHMMSS_*.png 로 저장
    q 또는 ESC : 정상 종료 (카메라 해제 후 윈도우 닫기)

macOS에서는 처음 실행할 때 터미널(또는 IDE)에 카메라 권한을 허용해야 합니다.
(시스템 설정 → 개인정보 보호 및 보안 → 카메라)

사용법:
    python webcam.py               # 기본 카메라 (0번)
    python webcam.py --camera 1    # 다른 카메라
"""

import argparse
import os
import time

import cv2

from scanner import Params, draw_detection, imwrite, scan

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "output")


def main():
    parser = argparse.ArgumentParser(description="웹캠 실시간 문서 검출")
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 연결 상태와 카메라 권한을 확인하세요.")

    params = Params()
    print("s: 현재 프레임 스캔 후 저장   q/ESC: 종료")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못해 종료합니다.")
                break
            result = scan(frame, params)
            view = draw_detection(frame, result)
            status = "Document found - press 's' to save" if result["quad"] is not None else "Searching..."
            cv2.putText(view, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow("Webcam Scanner", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                if result["scanned"] is None:
                    print("문서가 검출되지 않아 저장하지 않았습니다.")
                    continue
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                for k in ("scanned", "warped"):
                    path = os.path.join(OUTPUT_DIR, f"webcam_{stamp}_{k}.png")
                    imwrite(path, result[k])
                    print("저장:", os.path.relpath(path, ROOT))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
