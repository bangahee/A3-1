"""
evaluation.py
=============
검출 결과를 정답 꼭짓점(data/ground_truth.json)과 비교해 성공 여부를 판정합니다.

성공 기준 (미션: "4개의 꼭짓점이 올바르게 검출되어 문서가 반듯하게 변환됨"):
    검출된 네 꼭짓점과 정답 네 꼭짓점의 거리 중 최댓값이
    이미지 대각선 길이의 TOLERANCE(3%) 이하이면 성공.
    (1448x1086 이미지에서 약 54 px. 이보다 크게 어긋나면 결과가 눈에 띄게 기울거나
    배경이 섞여 들어옵니다.) 3% 초과 6% 이하는 "부분 성공"으로 따로 기록합니다.

정답 목록이 비어 있는 이미지는 문서 꼭짓점이 화면 밖에 있어 "꼭짓점 4개 검출"이
원리적으로 불가능하므로, 무엇을 검출하든 실패로 처리합니다.
"""

import csv
import json
import os

import numpy as np

from .geometry import order_points

TOLERANCE = 0.03
PARTIAL = 0.06   # 3% 초과 6% 이하는 "부분 성공": 문서는 펴지지만 기울기·배경 섞임이 눈에 띔
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def load_ground_truth(path=os.path.join(DATA_DIR, "ground_truth.json")):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: {"quads": [np.array(q, dtype=np.float32) for q in v["quads"]], "note": v["note"]}
            for k, v in raw.items()}


def load_conditions(path=os.path.join(DATA_DIR, "conditions.csv")):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def corner_error(quad, gt_quads):
    """정답 후보들 중 가장 가까운 것과의 '최대 꼭짓점 거리'(px)를 반환합니다. 비교 불가면 inf.

    order_points 는 두 사각형을 모두 시계 방향으로 정렬하지만, 45도 근처로 기울어진
    사각형은 "x+y 최소" 꼭짓점(TL)이 1px 차이로도 바뀔 수 있습니다. 그러면 같은 사각형이
    한 칸 밀린 순서로 비교되어 오차가 수십 px로 부풀려지므로, 시계 방향 순서는 유지한 채
    네 가지 시작점(순환 이동)을 모두 비교해 가장 작은 값을 씁니다.
    """
    if quad is None or not gt_quads:
        return float("inf")
    q = order_points(quad)
    errors = []
    for g in gt_quads:
        g = order_points(g)
        errors += [float(np.sqrt(((q - np.roll(g, k, axis=0)) ** 2).sum(axis=1)).max()) for k in range(4)]
    return min(errors)


def judge(quad, gt_quads, image_shape, tol=TOLERANCE):
    """(성공 여부, 최대 꼭짓점 오차 px, 대각선 대비 오차 비율)을 반환합니다."""
    diag = float(np.hypot(image_shape[0], image_shape[1]))
    err = corner_error(quad, gt_quads)
    return err <= tol * diag, err, err / diag


def verdict(rel):
    """대각선 대비 오차 비율로 판정 문자열을 반환합니다."""
    if rel <= TOLERANCE:
        return "성공"
    if rel <= PARTIAL:
        return "부분 성공"
    return "실패"
