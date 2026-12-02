import numpy as np


def acoustic_shadowing(image, beta_range=(0.3, 0.6)):
    h, w = image.shape[:2]
    shadow = np.ones((h, w), dtype=np.float32)
    for _ in range(np.random.randint(1, 3)):
        x = np.random.randint(0, w)
        width = np.random.randint(w // 10, w // 4)
        beta = np.random.uniform(*beta_range)
        x1, x2 = max(0, x - width // 2), min(w, x + width // 2)
        start = np.random.randint(h // 4, h // 2)
        rows = np.arange(start, h)
        atten = 1.0 - beta * (rows - start) / (h - start)
        shadow[start:, x1:x2] *= atten[:, None]
    return (image * shadow[:, :, None]).clip(0, 255).astype(np.uint8)


def gain_variation(image, low=(0.7, 1.0), high=(1.0, 1.3)):
    h = image.shape[0]
    gain = np.linspace(np.random.uniform(*low), np.random.uniform(*high), h).astype(np.float32)
    return (image * gain[:, None, None]).clip(0, 255).astype(np.uint8)
