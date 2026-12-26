import cv2
import numpy as np


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    gray = to_grayscale(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def deskew(gray: np.ndarray, max_angle: float = 10.0):
    """Оценка перекоса по преобразованию Хафа и поворот изображения."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=200)
    if lines is None:
        return gray, 0.0
    angles = []
    for rho, theta in lines[:, 0]:
        angle = np.degrees(theta) - 90.0
        if abs(angle) <= max_angle:
            angles.append(angle)
    if not angles:
        return gray, 0.0
    angle = float(np.median(angles))
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def limit_max_side(img: np.ndarray, max_side: int = 2400) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / m
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def upscale(img: np.ndarray, factor: float = 1.5) -> np.ndarray:
    if factor == 1.0:
        return img
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def binarize_sauvola(gray: np.ndarray, window: int = 25, k: float = 0.2) -> np.ndarray:
    try:
        from skimage.filters import threshold_sauvola
    except ImportError:
        return binarize_otsu(gray)
    th = threshold_sauvola(gray, window_size=window, k=k)
    return ((gray > th) * 255).astype(np.uint8)


def denoise_nlm(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h=10,
                                        templateWindowSize=7, searchWindowSize=21)
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)


PREPROCESSORS = {
    "original": lambda img: img,
    "grayscale": to_grayscale,
    "clahe": apply_clahe,
    "otsu": lambda img: binarize_otsu(to_grayscale(img)),
    "sauvola": lambda img: binarize_sauvola(to_grayscale(img)),
    "upscale": lambda img: upscale(img, 1.5),
    "denoise": denoise_nlm,
    "deskew": lambda img: deskew(to_grayscale(img))[0],
    "clahe_deskew": lambda img: deskew(apply_clahe(img))[0],
    "clahe+deskew": lambda img: deskew(apply_clahe(img))[0],
}


def apply_pipeline(img: np.ndarray, steps) -> np.ndarray:
    if not steps:
        return img
    for step in steps:
        if step not in PREPROCESSORS:
            raise ValueError(f"Unknown preprocessing step: {step}")
        img = PREPROCESSORS[step](img)
    return img
