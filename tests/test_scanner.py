"""
문서 스캐너의 핵심 규칙(좌표 정렬, 투시 변환, 컨볼루션, 판정)에 대한 단위 테스트입니다.
실행 방법:  python -m unittest discover tests -v
"""

import unittest

import cv2
import numpy as np

from scanner import Params, four_point_transform, imread, order_points, scan, target_size
from scanner.convolution import gaussian_blur, gaussian_kernel
from scanner.evaluation import corner_error, judge, verdict
from scanner.geometry import order_points_sum_diff

EXPECTED = np.array([[10, 20], [110, 25], [105, 220], [5, 210]], dtype=np.float32)


class TestOrderPoints(unittest.TestCase):
    def test_every_permutation(self):
        # 입력 순서가 어떻든 항상 좌상-우상-우하-좌하 로 정렬되어야 함
        import itertools
        for perm in itertools.permutations(range(4)):
            np.testing.assert_allclose(order_points(EXPECTED[list(perm)]), EXPECTED)

    def test_rotated_45_degrees(self):
        # 정확히 45도 돌아간 정사각형(마름모): x+y 가 같은 점이 둘씩 생기는 경우
        diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype=np.float32)
        ordered = order_points(diamond)
        self.assertEqual(len({tuple(p) for p in ordered}), 4, "네 점이 모두 달라야 함")
        # 시계 방향인지 확인: 신발끈 공식의 부호 (이미지 좌표계에서 시계 방향이면 양수)
        x, y = ordered[:, 0], ordered[:, 1]
        self.assertGreater(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y), 0)

    def test_sum_diff_method_breaks_on_diamond(self):
        # 비교용 단순 방식은 마름모에서 같은 점을 두 번 뽑을 수 있음 (order_points 를 쓰는 이유)
        diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype=np.float32)
        ordered = order_points_sum_diff(diamond)
        self.assertLess(len({tuple(p) for p in ordered}), 4)


class TestPerspective(unittest.TestCase):
    def test_target_size_uses_longer_sides(self):
        # 위 변 (100, 5), 아래 변 (100, 10) 중 긴 쪽이 가로 / 왼쪽 변 (5, 190), 오른쪽 변 (5, 195) 중 긴 쪽이 세로
        w, h = target_size(order_points(EXPECTED))
        self.assertEqual(w, round(max(np.hypot(100, 5), np.hypot(100, 10))))
        self.assertEqual(h, round(max(np.hypot(5, 190), np.hypot(5, 195))))

    def test_warp_recovers_rectangle(self):
        # 흰 배경 위 검은 직사각형을 원근 왜곡한 뒤, 네 꼭짓점으로 다시 펴면 원래 모양이 나와야 함
        doc = np.full((200, 140), 255, np.uint8)
        cv2.rectangle(doc, (20, 20), (119, 179), 0, -1)
        src = np.array([[0, 0], [139, 0], [139, 199], [0, 199]], dtype=np.float32)
        dst = np.array([[60, 40], [230, 70], [250, 300], [30, 260]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        photo = cv2.warpPerspective(doc, M, (300, 340), borderValue=128)
        flat, _, _ = four_point_transform(photo, dst[[2, 0, 3, 1]], size=(140, 200))
        self.assertLess(np.abs(flat.astype(int) - doc.astype(int)).mean(), 8)


class TestConvolution(unittest.TestCase):
    def test_kernel_sums_to_one(self):
        for k in (3, 5, 7, 9, 11):
            self.assertAlmostEqual(gaussian_kernel(k).sum(), 1.0, places=10)

    def test_matches_opencv(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (40, 50), dtype=np.uint8)
        for k in (3, 5, 7, 9):
            ref = cv2.GaussianBlur(img, (k, k), 0)
            for method in ("loop", "vectorized", "strided", "separable"):
                out = gaussian_blur(img, k, method=method)
                self.assertLessEqual(np.abs(out.astype(int) - ref.astype(int)).max(), 1, (k, method))


class TestPipeline(unittest.TestCase):
    def test_synthetic_document_is_found(self):
        # 어두운 배경 위에 기울어진 흰 종이를 그린 합성 이미지
        img = np.full((800, 600, 3), 60, np.uint8)
        quad = np.array([[150, 120], [470, 160], [430, 690], [110, 640]], dtype=np.int32)
        cv2.fillConvexPoly(img, quad, (235, 235, 235))
        result = scan(img, Params())
        self.assertIsNotNone(result["quad"])
        ok, err, _ = judge(result["quad"], [quad.astype(np.float32)], img.shape)
        self.assertTrue(ok, f"꼭짓점 오차 {err:.1f}px")
        self.assertEqual(result["scanned"].ndim, 2)

    def test_blank_image_has_no_document(self):
        result = scan(np.full((400, 300, 3), 128, np.uint8), Params())
        self.assertIsNone(result["quad"])
        self.assertIsNone(result["scanned"])


class TestJudge(unittest.TestCase):
    def test_verdict_thresholds(self):
        self.assertEqual(verdict(0.01), "성공")
        self.assertEqual(verdict(0.05), "부분 성공")
        self.assertEqual(verdict(0.2), "실패")

    def test_no_ground_truth_is_failure(self):
        ok, err, _ = judge(EXPECTED, [], (300, 200))
        self.assertFalse(ok)
        self.assertEqual(err, float("inf"))

    def test_corner_error_ignores_start_corner_on_diamond(self):
        # 45도 마름모: 꼭짓점 하나가 1px 움직였을 뿐인데 TL이 바뀌는 경우.
        # 시작점을 고정해 비교하면 141px로 부풀려지지만, 실제 차이는 1px입니다.
        gt = np.array([[100, 1], [200, 100], [100, 200], [0, 100]], np.float32)
        quad = np.array([[100, 0], [200, 100], [100, 200], [0, 101]], np.float32)
        self.assertAlmostEqual(corner_error(quad, [gt]), 1.0, places=3)


class TestImageArray(unittest.TestCase):
    def setUp(self):
        # 2x2 컬러 이미지: 채널 순서는 B, G, R
        self.img = np.array([[[255, 0, 0], [0, 255, 0]],
                             [[0, 0, 255], [10, 120, 230]]], dtype=np.uint8)

    def test_shape_and_channel_indexing(self):
        self.assertEqual(self.img.shape, (2, 2, 3))           # (H, W, C)
        np.testing.assert_array_equal(self.img[:, :, 0], [[255, 0], [0, 10]])   # B 채널만
        np.testing.assert_array_equal(self.img[1, 1], [10, 120, 230])           # image[y, x]
        np.testing.assert_array_equal(self.img[:, :, ::-1][1, 1], [230, 120, 10])  # BGR -> RGB

    def test_grayscale_is_weighted_channel_sum(self):
        # Grayscale = 채널 축의 가중합 -> (H, W). OpenCV 결과와 반올림 차이(최대 1)만 있어야 함
        manual = np.rint(self.img.astype(np.float64) @ np.array([0.114, 0.587, 0.299]))
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.assertEqual(gray.shape, (2, 2))
        self.assertLessEqual(np.abs(gray.astype(int) - manual.astype(int)).max(), 1)


class TestImread(unittest.TestCase):
    def test_missing_path_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            imread("data/images/없는파일.png")
        with self.assertRaises(FileNotFoundError):
            imread("")

    def test_non_image_file_raises_value_error(self):
        with self.assertRaises(ValueError):
            imread(__file__)


if __name__ == "__main__":
    unittest.main()
