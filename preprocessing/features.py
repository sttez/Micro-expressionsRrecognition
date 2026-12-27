"""The same displacement scale is used for offline and live aligned faces."""
import cv2
import numpy as np


def compute_flow(prev_face, face):
    def gray(frame):
        return np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)

    flow = cv2.calcOpticalFlowFarneback(gray(prev_face), gray(face), None,
                                        0.5, 3, 15, 3, 5, 1.2, 0)
    return np.clip(flow / 20., -1, 1).transpose(2, 0, 1).copy()


# Dlib 68-point mirror permutation: jaw, brows, nose, eyes and lips.
MIRROR = np.array([*range(16, -1, -1), *range(26, 16, -1), 27, 28, 29, 30,
                   35, 34, 33, 32, 31, 45, 44, 43, 42, 47, 46,
                   39, 38, 37, 36, 41, 40, 54, 53, 52, 51, 50, 49, 48,
                   59, 58, 57, 56, 55, 64, 63, 62, 61, 60, 67, 66, 65])


def mirror(images, points, flows):
    landmarks = points[:, MIRROR].copy()
    landmarks[..., 0] = 1. - landmarks[..., 0]
    motion = flows[..., ::-1].copy()
    motion[:, 0] *= -1
    return images[..., ::-1].copy(), landmarks, motion
