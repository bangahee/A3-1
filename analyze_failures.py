"""
analyze_failures.py
===================
실패 원인 분석: 대표 실패 케이스마다 파라미터를 한 가지씩 바꿔 보며 결과를 기록하고,
이미지별로 가장 잘 맞는 조합이 다른 이미지에서는 어떻게 되는지 확인합니다.

출력:
    reports/failure_analysis_log.txt   케이스별 시도한 조정과 결과
    figures/failure_XX.png             원본 / 기본 엣지 / 최적 조합 엣지 / 최적 조합 검출 결과

사용법:
    python analyze_failures.py           (param_sweep.py 를 먼저 실행해야 합니다)
"""

import csv
import itertools
import os
from dataclasses import replace

import cv2
import matplotlib.pyplot as plt

from param_sweep import BLURS, CLOSES, HIGHS, HULLS, LOWS, MIN_AREAS, RETRS
from plot_style import use_korean_font
from scanner import Params, draw_detection, imread, scan
from scanner.evaluation import judge, load_conditions, load_ground_truth, verdict
from scanner.pipeline import detect_edges, find_document, preprocess, resize_for_detection

ROOT = os.path.dirname(os.path.abspath(__file__))
CASES = ["07", "10", "12", "16", "04", "08", "11", "17"]

ATTEMPTS = [
    ("기본값", {}),
    ("Canny 임계값 낮춤 (10/50)", {"canny_low": 10, "canny_high": 50}),
    ("Canny 임계값 높임 (100/250)", {"canny_low": 100, "canny_high": 250}),
    ("블러 약하게 (3)", {"blur": 3}),
    ("블러 강하게 (11)", {"blur": 11}),
    ("닫힘 커널 크게 (11)", {"close": 11}),
    ("볼록 껍질 끔", {"use_hull": False}),
    ("바깥 윤곽선만 (RETR_EXTERNAL)", {"retr_list": False}),
]


def describe(res, gt_quads, shape):
    _, err, rel = judge(res["quad"], gt_quads, shape)
    if res["quad"] is None:
        return "실패", "문서 후보 없음", rel
    if not gt_quads:
        return "실패", "사각형을 찾았지만 문서가 아님 (오검출: 표·칸)", rel
    return verdict(rel), f"오차 {err:.0f}px ({rel * 100:.1f}%)", rel


def best_combo(image, gt_quads):
    """param_sweep.py 와 같은 격자에서 오차가 가장 작은 조합을 찾습니다 (정답이 없으면 None)."""
    if not gt_quads:
        return float("inf"), None
    small, ratio = resize_for_detection(image)
    best = (float("inf"), None)
    for b, lo, hi, c, h, r, a in itertools.product(BLURS, LOWS, HIGHS, CLOSES, HULLS, RETRS, MIN_AREAS):
        if hi <= lo:
            continue
        edges = detect_edges(preprocess(small, b), lo, hi, c)
        quad, _ = find_document(edges, a, 0.02, h, r)
        _, _, rel = judge(None if quad is None else quad * ratio, gt_quads, image.shape)
        if rel < best[0]:
            best = (rel, Params(blur=b, canny_low=lo, canny_high=hi, close=c, use_hull=h,
                                retr_list=r, min_area_ratio=a))
    return best


def sweep_successes(p):
    """param_sweep.csv 에서 해당 조합이 20장 중 몇 장 성공했는지 찾습니다."""
    path = os.path.join(ROOT, "reports", "param_sweep.csv")
    key = [str(p.blur), str(p.canny_low), str(p.canny_high), str(p.close), str(int(p.use_hull)),
           str(int(p.retr_list)), str(p.min_area_ratio)]
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if [row["blur"], row["canny_low"], row["canny_high"], row["close"], row["use_hull"],
                    row["retr_list"], row["min_area"]] == key:
                return int(row["n_success"]), row["success_ids"]
    return None, ""


def main():
    use_korean_font()
    gt = load_ground_truth()
    conds = {r["id"]: r for r in load_conditions()}
    base = Params()
    lines = []
    for cid in CASES:
        image = imread(os.path.join(ROOT, "data", "images", f"{cid}.png"))
        quads = gt[cid]["quads"]
        c = conds[cid]
        lines.append(f"=== {cid} [{c['condition']}] 조명:{c['lighting']} 각도:{c['angle']} "
                     f"배경:{c['background']} {c['note']}")
        if gt[cid]["note"]:
            lines.append(f"    정답 메모: {gt[cid]['note']}")
        for name, override in ATTEMPTS:
            res = scan(image, replace(base, **override))
            v, detail, _ = describe(res, quads, image.shape)
            lines.append(f"    {name:<28} -> {v:<5} {detail}")

        rel, p = best_combo(image, quads)
        if p is None:
            lines.append("    [이 이미지 최적 조합] 정답 꼭짓점이 화면 밖이라 어떤 조합으로도 성공할 수 없음."
                         " 검출된 사각형은 모두 오검출(표·칸)임")
            lines.append("")
            p = base
        res = scan(image, p)
        v, detail, _ = describe(res, quads, image.shape)
        if not quads:
            v = "실패(정답 없음)"
        n, ids = sweep_successes(p) if quads else (None, "")
        if quads:
            lines.append(f"    [이 이미지 최적 조합] blur={p.blur} low={p.canny_low} high={p.canny_high} "
                         f"close={p.close} hull={int(p.use_hull)} list={int(p.retr_list)} "
                         f"area={p.min_area_ratio} -> {v} {detail}")
        if n is not None:
            lines.append(f"      이 조합을 20장 전체에 쓰면 성공 {n}장: {ids or '-'} (기본값은 8장)")
            lines.append("")

        base_res = scan(image, base)
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"{cid} 원본 ({c['condition']})")
        axes[1].imshow(base_res["edges"], cmap="gray")
        axes[1].set_title(f"기본값 엣지 (blur {base.blur}, {base.canny_low}/{base.canny_high})")
        axes[2].imshow(res["edges"], cmap="gray")
        axes[2].set_title(f"이 이미지 최적 엣지 (blur {p.blur}, {p.canny_low}/{p.canny_high}, close {p.close})")
        axes[3].imshow(cv2.cvtColor(draw_detection(image, res, thickness=8), cv2.COLOR_BGR2RGB))
        axes[3].set_title(f"최적 조합 검출: {v}")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "figures", f"failure_{cid}.png"), dpi=90)
        plt.close(fig)
        print(f"{cid} 분석 완료")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "reports", "failure_analysis_log.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("저장: reports/failure_analysis_log.txt, figures/failure_*.png")


if __name__ == "__main__":
    main()
