import os
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from scipy.interpolate import CubicSpline
import cv2


# -----------------------------
# Вспомогательные функции
# -----------------------------

def save_img(arr, path):
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def slerp(t, v0, v1):
    v0_u = v0 / (np.linalg.norm(v0) + 1e-8)
    v1_u = v1 / (np.linalg.norm(v1) + 1e-8)
    dot = np.clip(np.dot(v0_u, v1_u), -1.0, 1.0)
    omega = np.arccos(dot)
    if abs(omega) < 1e-8:
        return v0
    so = np.sin(omega)
    return np.sin((1.0 - t) * omega) / so * v0 + np.sin(t * omega) / so * v1


def rgb_to_lab(img):
    img_255 = (img * 255).astype(np.uint8)
    return cv2.cvtColor(img_255, cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_to_rgb(lab):
    lab = lab.astype(np.uint8)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32) / 255.0


def fft_decompose(img):
    Y = img.mean(axis=2)
    f = np.fft.fftshift(np.fft.fft2(Y))
    H, W = Y.shape
    cy, cx = H // 2, W // 2
    r = min(H, W) // 6
    y, x = np.ogrid[:H, :W]
    mask = (y - cy)**2 + (x - cx)**2 <= r*r
    low = f * mask
    high = f * (~mask)
    return low, high


def fft_recompose(low, high):
    f = low + high
    Y = np.fft.ifft2(np.fft.ifftshift(f)).real
    Y = (Y - Y.min()) / (Y.max() - Y.min() + 1e-8)
    return Y


def apply_luminance(rgb, Y):
    eps = 1e-6
    s = rgb.mean(axis=2, keepdims=True) + eps
    out = rgb / s * Y[..., None]
    return np.clip(out, 0, 1)


# -----------------------------
# Генерация случайных изображений
# -----------------------------

def generate_random_images(n=4, size=256):
    imgs = []
    for _ in range(n):
        arr = np.random.rand(size, size, 3).astype(np.float32)
        imgs.append(arr)
    return imgs


# -----------------------------
# Основной демонстрационный пайплайн
# -----------------------------

def run_demo():
    os.makedirs("demo_out", exist_ok=True)

    # 1. Случайные изображения
    imgs = generate_random_images(4, 256)
    N = len(imgs)

    # 2. Латенты = просто flatten RGB
    latents = np.array([img.flatten() for img in imgs])

    # 3. PCA + spline
    s_vals = np.linspace(0, 1, N)
    pca = PCA(n_components=3)
    lat_pca = pca.fit_transform(latents)

    splines = [CubicSpline(s_vals, lat_pca[:, d]) for d in range(3)]

    def global_curve(s):
        p = np.array([spl(s) for spl in splines])
        return pca.inverse_transform(p.reshape(1, -1))[0]

    # 4. Локальные пути (slerp)
    steps = 10
    local_paths = []
    for i in range(N - 1):
        z1, z2 = latents[i], latents[i+1]
        path = [slerp(t/steps, z1, z2) for t in range(steps)]
        local_paths.append(path)

    # 5. LAB + FFT подготовка
    labs = [rgb_to_lab(img) for img in imgs]
    lows, highs = [], []
    for img in imgs:
        low, high = fft_decompose(img)
        lows.append(low)
        highs.append(high)

    # 6. Генерация кадров
    frame_id = 0
    for i in range(N - 1):
        z1, z2 = latents[i], latents[i+1]
        lab1, lab2 = labs[i], labs[i+1]
        low1, low2 = lows[i], lows[i+1]
        high1, high2 = highs[i], highs[i+1]

        for k in range(steps):
            t = k / steps

            # Латенты: глобальная + локальная
            L = (1 - t) * z1 + t * z2
            T = local_paths[i][k]
            C = global_curve(s_vals[i] + t*(1/(N-1)))
            z = 0.4 * C + 0.6 * L + 1.0 * (T - L)

            # Декодирование = reshape
            img_lat = z.reshape(256, 256, 3)
            img_lat = np.clip(img_lat, 0, 1)

            # LAB
            lab = (1 - t) * lab1 + t * lab2
            img_lab = lab_to_rgb(lab)

            # FFT
            low = (1 - t) * low1 + t * low2
            high = (1 - t) * high1 + t * high2
            Y = fft_recompose(low, high)
            img_fft = apply_luminance(img_lab, Y)

            save_img(img_fft, f"demo_out/frame_{frame_id:04d}.png")
            frame_id += 1

    print("Готово! Кадры лежат в demo_out/")


if __name__ == "__main__":
    run_demo()
