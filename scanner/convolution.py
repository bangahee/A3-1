"""
convolution.py
==============
(보너스 1) 가우시안 블러를 OpenCV 없이 NumPy만으로 구현합니다.

컨볼루션은 "필터(커널)와 이미지 조각의 내적"입니다. 출력 픽셀 (y, x) 는
입력에서 그 픽셀을 중심으로 한 k x k 영역과 커널을 원소별로 곱해 모두 더한 값입니다.

    out[y, x] = Σᵢ Σⱼ  kernel[i, j] · padded[y + i, x + j]

가우시안 커널은 대칭이므로 상관(correlation)과 컨볼루션의 결과가 같습니다.
"""

import numpy as np

SMALL_KERNELS = {
    1: [1],
    3: [1, 2, 1],
    5: [1, 4, 6, 4, 1],
    7: [2, 7, 14, 18, 14, 7, 2],    # OpenCV 표 [0.03125, 0.109375, 0.21875, 0.28125, ...] x 64
}


def gaussian_kernel(ksize, sigma=0.0):
    """ksize x ksize 가우시안 커널. sigma <= 0 이면 OpenCV와 같은 공식으로 정합니다."""
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("커널 크기는 양의 홀수여야 합니다.")
    if sigma <= 0 and ksize in SMALL_KERNELS:
        # OpenCV는 sigma 를 주지 않은 작은 커널(1, 3, 5, 7)에 미리 정한 정수 비율 커널을 씁니다.
        g = np.array(SMALL_KERNELS[ksize], dtype=np.float64)
        return np.outer(g, g) / g.sum() ** 2
    if sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8          # cv2.getGaussianKernel 과 동일
    ax = np.arange(ksize) - (ksize - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)                                      # 2D 가우시안 = 1D 가우시안의 외적


def _pad(image, r):
    # cv2.GaussianBlur 기본값(BORDER_REFLECT_101)과 같은 반사 패딩
    return np.pad(image.astype(np.float64), r, mode="reflect")


def convolve_loop(image, kernel):
    """이중 for문 버전: 출력 픽셀마다 k x k 영역과 커널의 내적을 직접 계산합니다."""
    k = kernel.shape[0]
    r = k // 2
    padded = _pad(image, r)
    h, w = image.shape
    out = np.empty((h, w), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            out[y, x] = np.sum(padded[y:y + k, x:x + k] * kernel)
    return out


def convolve_vectorized(image, kernel):
    """벡터화 버전: 커널 원소마다 '이미지 전체를 한 칸씩 민 배열'에 가중치를 곱해 누적합니다.

    for문이 픽셀 수(H·W)가 아니라 커널 원소 수(k²)만큼만 돌고, 각 반복은 NumPy가
    배열 전체를 한 번에 처리합니다.
    """
    k = kernel.shape[0]
    r = k // 2
    padded = _pad(image, r)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def convolve_strided(image, kernel):
    """완전 벡터화 버전: sliding_window_view 로 (H, W, k, k) 창 배열을 만든 뒤
    einsum 으로 모든 픽셀의 내적을 한 번에 계산합니다 (복사 없이 메모리 뷰만 생성)."""
    k = kernel.shape[0]
    windows = np.lib.stride_tricks.sliding_window_view(_pad(image, k // 2), (k, k))
    return np.einsum("hwij,ij->hw", windows, kernel)


def convolve_separable(image, ksize, sigma=0.0):
    """분리 가능 버전: 2D 가우시안 = 세로 1D * 가로 1D 이므로 k² 번 대신 2k 번의 곱셈으로 끝납니다."""
    g = gaussian_kernel(ksize, sigma)[ksize // 2]
    g = g / g.sum()
    r = ksize // 2
    padded = _pad(image, r)
    h, w = image.shape
    tmp = sum(g[i] * padded[i:i + h, :] for i in range(ksize))          # 세로 방향
    return sum(g[j] * tmp[:, j:j + w] for j in range(ksize))            # 가로 방향


def gaussian_blur(image, ksize, sigma=0.0, method="vectorized"):
    """NumPy 가우시안 블러. 결과를 uint8 로 반올림해 반환합니다."""
    if method == "separable":
        out = convolve_separable(image, ksize, sigma)
    else:
        fn = {"loop": convolve_loop, "vectorized": convolve_vectorized, "strided": convolve_strided}[method]
        out = fn(image, gaussian_kernel(ksize, sigma))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
