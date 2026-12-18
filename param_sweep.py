"""
param_sweep.py
==============
"모든 이미지에 통하는 최적 파라미터가 존재하는가?"를 데이터로 확인하는 실험.

블러 커널 × Canny low × Canny high × 닫힘 커널 × 볼록 껍질 × 윤곽선 모드 × 최소 면적의 모든 조합을
20장 전체에 적용해, 조합마다 성공한 이미지 목록을 기록합니다.

출력:
    reports/param_sweep.csv          조합별 성공 이미지 수와 목록
    reports/param_sweep_log.txt      요약 (전역 최적 vs 이미지별 최적, 파라미터 충돌 사례)
    figures/param_success_matrix.png 이미지 × 파라미터 조합 성공 여부 행렬

사용법:
    python param_sweep.py              # 전체 격자 (노트북 CPU 기준 약 1분)
"""

import csv
import itertools
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from plot_style import use_korean_font
from scanner import imread
from scanner.evaluation import PARTIAL, judge, load_conditions, load_ground_truth
from scanner.pipeline import find_document, odd, preprocess, resize_for_detection

BLURS = [1, 3, 5, 7, 9, 11]
LOWS = [10, 20, 30, 50, 75, 100]
HIGHS = [50, 75, 100, 150, 200, 250]
CLOSES = [0, 3, 7, 11]
HULLS = [False, True]
RETRS = [False, True]          # False = RETR_EXTERNAL, True = RETR_LIST
MIN_AREAS = [0.10, 0.03]
ROOT = os.path.dirname(os.path.abspath(__file__))


def fmt(c):
    return (f"blur={c[0]:2d} low={c[1]:3d} high={c[2]:3d} close={c[3]:2d} hull={int(c[4])} "
            f"list={int(c[5])} area={c[6]:.2f}")


def sweep():
    """모든 조합 × 모든 이미지의 성공 여부를 dict[조합] -> set(id) 로 반환.

    조합 = (blur, low, high, close, hull, retr_list, min_area). 부분 성공(오차 6% 이하)은 따로 모읍니다.
    """
    gt = load_ground_truth()
    rows = load_conditions()
    combos = [c for c in itertools.product(BLURS, LOWS, HIGHS, CLOSES, HULLS, RETRS, MIN_AREAS)
              if c[2] > c[1]]
    success = {c: set() for c in combos}
    partial = {c: set() for c in combos}
    for r in rows:
        image = imread(os.path.join(ROOT, "data", "images", f"{r['id']}.png"))
        small, ratio = resize_for_detection(image)
        for blur in BLURS:
            blurred = preprocess(small, blur)
            for low, high in itertools.product(LOWS, HIGHS):
                if high <= low:
                    continue
                canny = cv2.Canny(blurred, low, high)
                for close in CLOSES:
                    edges = (cv2.morphologyEx(canny, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
                             if close > 1 else canny)
                    for hull, retr, area in itertools.product(HULLS, RETRS, MIN_AREAS):
                        quad, _ = find_document(edges, area, 0.02, hull, retr)
                        ok, _, rel = judge(None if quad is None else quad * ratio,
                                           gt[r["id"]]["quads"], image.shape)
                        key = (blur, low, high, close, hull, retr, area)
                        if ok:
                            success[key].add(r["id"])
                        elif rel <= PARTIAL:
                            partial[key].add(r["id"])
        print(f"  {r['id']} 완료")
    return combos, success, partial, rows


def main():
    use_korean_font()
    print("파라미터 격자 탐색 중...")
    combos, success, partial, rows = sweep()
    ids = [r["id"] for r in rows]
    solvable = sorted(set().union(*success.values()))

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "param_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["blur", "canny_low", "canny_high", "close", "use_hull", "retr_list", "min_area",
                    "n_success", "success_ids", "partial_ids"])
        for c in sorted(combos, key=lambda c: -len(success[c])):
            w.writerow([c[0], c[1], c[2], c[3], int(c[4]), int(c[5]), c[6], len(success[c]),
                        " ".join(sorted(success[c])), " ".join(sorted(partial[c]))])

    ranked = sorted(combos, key=lambda c: (-len(success[c]), -len(partial[c])))
    best = ranked[0]
    lines = []
    lines.append(f"조합 수: {len(combos)}개 (blur {BLURS}, low {LOWS}, high {HIGHS}, close {CLOSES}, "
                 f"hull {HULLS}, retr_list {RETRS}, min_area {MIN_AREAS})")
    lines.append("")
    lines.append(f"[전역 최적] 하나의 조합으로 성공한 최대 이미지 수: {len(success[best])}/20")
    for c in ranked[:5]:
        lines.append(f"  {fmt(c)} -> {len(success[c]):2d}장  {' '.join(sorted(success[c]))}"
                     f"  (부분 성공 {' '.join(sorted(partial[c])) or '-'})")
    lines.append("")
    lines.append(f"[이미지별 최적] 이미지마다 파라미터를 따로 고르면 성공 가능한 이미지: {len(solvable)}/20")
    lines.append(f"  {' '.join(solvable)}")
    lines.append(f"  어떤 조합으로도 실패: {' '.join(i for i in ids if i not in solvable)}")
    lines.append("")
    lines.append("[이미지별 성공 조합 비율] (전체 조합 중 몇 %에서 성공하는가)")
    for i in ids:
        n = sum(i in success[c] for c in combos)
        in_best = "O" if i in success[best] else "-"
        lines.append(f"  {i}: {100 * n / len(combos):5.1f}%  전역 최적에서 성공 {in_best}")
    lines.append("")
    lines.append("[파라미터 충돌] 이미지 A에서 성공한 조합이 이미지 B에서는 실패하는 정도")
    for a, b in [("07", "18"), ("12", "02"), ("10", "14"), ("16", "03")]:
        sa = {c for c in combos if a in success[c]}
        sb = {c for c in combos if b in success[c]}
        both = len(sa & sb)
        lines.append(f"  {a} 성공 조합 {len(sa):3d}개, {b} 성공 조합 {len(sb):3d}개, 둘 다 성공 {both:3d}개")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "reports", "param_sweep_log.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # 성공 행렬: 성공 이미지 수 상위 60개 조합 × 20장
    top = ranked[:60]
    mat = np.array([[i in success[c] for c in top] for i in ids], dtype=float)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(mat, cmap="Greens", aspect="auto", vmin=0, vmax=1.3)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels([f"{r['id']} {r['condition']}" for r in rows], fontsize=8)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([f"b{c[0]} {c[1]}/{c[2]} c{c[3]}{' H' if c[4] else ''}{' L' if c[5] else ''}"
                        f" a{c[6]:.2f}" for c in top],
                       rotation=90, fontsize=6)
    ax.set_xlabel("파라미터 조합 (성공 수 상위 60개) — b=블러, low/high=Canny, c=닫힘, H=볼록 껍질, "
                  "L=RETR_LIST, a=최소 면적")
    ax.set_title("이미지 × 파라미터 조합 성공 여부 (초록 = 성공)")
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "param_success_matrix.png"), dpi=150)
    print("저장: reports/param_sweep.csv, reports/param_sweep_log.txt, figures/param_success_matrix.png")


if __name__ == "__main__":
    main()
