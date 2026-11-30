import os
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers import AutoencoderKL
from sklearn.decomposition import PCA
from scipy.interpolate import CubicSpline

import cv2


# ==========================
# Вспомогательные функции
# ==========================

def pil_to_np_rgb(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    return arr  # [H, W, 3]


def np_rgb_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def slerp_np(t: float, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    z1_norm = z1 / (np.linalg.norm(z1) + 1e-8)
    z2_norm = z2 / (np.linalg.norm(z2) + 1e-8)
    dot = np.clip(np.dot(z1_norm, z2_norm), -1.0, 1.0)
    omega = np.arccos(dot)
    if abs(omega) < 1e-8:
        return z1
    so = np.sin(omega)
    return (np.sin((1.0 - t) * omega) / so) * z1 + (np.sin(t * omega) / so) * z2


def lerp_np(z1: np.ndarray, z2: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * z1 + t * z2


# ==========================
# VAE encoder/decoder
# ==========================

class DiffusersVAEWrapper(nn.Module):
    """
    Обёртка над AutoencoderKL из diffusers.
    Используем только encode/decode.
    """

    def __init__(self, vae_name: str = "stabilityai/sd-vae-ft-mse", device: str = "cuda"):
        super().__init__()
        self.device = device
        self.vae: AutoencoderKL = AutoencoderKL.from_pretrained(vae_name).to(device)
        self.vae.eval()

    @torch.no_grad()
    def encode(self, img: Image.Image) -> np.ndarray:
        """
        Вход: PIL.Image RGB
        Выход: numpy латент shape [latent_dim]
        """
        # Приводим к размеру VAE (256x256 или 512x512 — тут возьмём 512)
        img = img.resize((512, 512), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) * 2.0  # [-1, 1]
        arr = np.transpose(arr, (2, 0, 1))  # [3, H, W]
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)  # [1, 3, H, W]

        moments = self.vae.encode(tensor).latent_dist
        z = moments.mean  # [1, 4, H/8, W/8]
        z = z * 0.18215   # как в SD

        z_np = z.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return z_np

    @torch.no_grad()
    def decode(self, z_np: np.ndarray) -> Image.Image:
        """
        Вход: numpy латент [latent_dim]
        Выход: PIL.Image RGB (512x512)
        """
        # Восстанавливаем форму латента исходя из VAE
        # Для sd-vae-ft-mse латент имеет форму [4, 64, 64] при входе 512x512
        z = torch.from_numpy(z_np.astype(np.float32)).to(self.device)
        z = z.view(1, 4, 64, 64)
        z = z / 0.18215

        img_tensor = self.vae.decode(z).sample  # [1, 3, 512, 512]
        img_tensor = (img_tensor / 2 + 0.5).clamp(0, 1)
        arr = img_tensor[0].detach().cpu().numpy()
        arr = np.transpose(arr, (1, 2, 0))  # [H, W, 3]
        img = (arr * 255.0).astype(np.uint8)
        return Image.fromarray(img, mode="RGB")


# ==========================
# Глубина (MiDaS DPT_Large)
# ==========================

class DepthEstimatorMiDaS(nn.Module):
    """
    Реальный depth estimator через MiDaS (torch.hub).
    Модель большая, но даёт приличную глубину.
    """

    def __init__(self, device: str = "cuda"):
        super().__init__()
        self.device = device
        self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large").to(device)
        self.midas.eval()
        self.transforms = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    @torch.no_grad()
    def predict_depth(self, img: Image.Image) -> np.ndarray:
        """
        Вход: PIL.Image
        Выход: depth карта [H, W] в float32, нормализованная в [0, 1]
        """
        input_batch = self.transforms(img).to(self.device)  # [1, 3, H, W]
        depth = self.midas(input_batch)  # [1, H, W]
        depth = depth[0].detach().cpu().numpy().astype(np.float32)
        # Нормализуем в [0,1]
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth


# ==========================
# Цвет (LAB), спектр (FFT)
# ==========================

def rgb_to_lab_np(img_rgb: np.ndarray) -> np.ndarray:
    """
    Вход: [H, W, 3] float32 [0..1]
    Выход: [H, W, 3] LAB (L~[0,100], A,B~[-128,127])
    """
    img_255 = (np.clip(img_rgb, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_255, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab


def lab_to_rgb_np(img_lab: np.ndarray) -> np.ndarray:
    lab = img_lab.astype(np.float32)
    rgb_255 = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    rgb = rgb_255.astype(np.float32) / 255.0
    return np.clip(rgb, 0, 1)


def interpolate_lab(lab1: np.ndarray, lab2: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * lab1 + t * lab2


def fft_decompose_luminance(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Разложение по FFT яркости:
      - low_freq: низкие частоты
      - high_freq: высокие
    """
    # Переводим в Y (простейшая яркость — среднее)
    Y = img_rgb.mean(axis=2)  # [H, W]
    f = np.fft.fft2(Y)
    fshift = np.fft.fftshift(f)

    H, W = Y.shape
    cy, cx = H // 2, W // 2
    radius = min(H, W) // 8

    mask = np.zeros_like(fshift, dtype=np.float32)
    y = np.arange(H)[:, None]
    x = np.arange(W)[None, :]
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    mask[dist2 <= radius ** 2] = 1.0

    low = fshift * mask
    high = fshift * (1.0 - mask)

    return low, high


def fft_recompose_luminance(low: np.ndarray, high: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    fshift = low + high
    f_ishift = np.fft.ifftshift(fshift)
    Y = np.fft.ifft2(f_ishift).real
    Y = np.clip(Y, 0, None)
    Y = Y / (Y.max() + 1e-8)
    return Y.astype(np.float32)


def interpolate_fft(low1, low2, high1, high2, t: float):
    low = (1.0 - t) * low1 + t * low2
    high = (1.0 - t) * high1 + t * high2
    return low, high


def apply_luminance_to_rgb(img_rgb: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Заменить яркость Y, сохранив цветовые отношения.
    Простейший способ: нормализовать RGB по сумме и умножить на Y.
    """
    eps = 1e-6
    H, W, _ = img_rgb.shape
    Y = Y.reshape(H, W, 1)
    s = img_rgb.mean(axis=2, keepdims=True) + eps
    out = img_rgb / s * Y
    return np.clip(out, 0, 1)


# ==========================
# Многоуровневый pipeline
# ==========================

class MultiLevelInterpolationPipeline:
    """
    Полный многоуровневый pipeline:

      - Latent: глобальная кривая (PCA+spline) + локальные slerp
      - Цвет: LAB-интерполяция между соседними
      - Глубина: MiDaS, линейная интерполяция
      - Спектр: FFT яркости (low/high) + интерполяция

    На выходе: последовательность RGB-кадров (PIL.Image).
    """

    def __init__(
        self,
        vae_name: str = "stabilityai/sd-vae-ft-mse",
        device: str = "cuda"
    ):
        self.device = device
        self.vae = DiffusersVAEWrapper(vae_name=vae_name, device=device)
        self.depth_est = DepthEstimatorMiDaS(device=device)

    # ---------- публичный метод ----------

    def run(
        self,
        image_paths: List[str],
        num_steps_between: int = 8,
        global_alpha: float = 0.6,
        local_alpha: float = 1.0,
        use_fft: bool = True,
        use_lab: bool = True,
        use_depth: bool = True,
        output_size: Tuple[int, int] = (512, 512),
    ) -> List[Image.Image]:

        # 1. Загрузка
        base_images = [Image.open(p).convert("RGB").resize(output_size, Image.LANCZOS)
                       for p in image_paths]
        N = len(base_images)

        # 2. Латенты
        latents = []
        for img in base_images:
            z = self.vae.encode(img)
            latents.append(z)
        latents = np.stack(latents, axis=0)  # [N, D]

        # 3. Цвет LAB
        lab_list = []
        for img in base_images:
            lab = rgb_to_lab_np(pil_to_np_rgb(img))
            lab_list.append(lab)

        # 4. Глубина
        depth_list = []
        if use_depth:
            for img in base_images:
                d = self.depth_est.predict_depth(img.resize((384, 384), Image.LANCZOS))
                # рескейлим до output_size
                d_resized = cv2.resize(d, output_size[::-1], interpolation=cv2.INTER_LINEAR)
                depth_list.append(d_resized)
        else:
            depth_list = [None] * N

        # 5. FFT по яркости
        fft_low_list, fft_high_list = [], []
        if use_fft:
            for img in base_images:
                rgb_np = pil_to_np_rgb(img)
                low, high = fft_decompose_luminance(rgb_np)
                fft_low_list.append(low)
                fft_high_list.append(high)
        else:
            fft_low_list = [None] * N
            fft_high_list = [None] * N

        # 6. Глобальная кривая по латентам
        global_curve = self._build_global_curve(latents)

        # 7. Локальные пути по латентам
        local_latent_paths = self._build_local_latent_paths(latents, num_steps_between)

        # 8. Генерация финальной последовательности
        frames: List[Image.Image] = []

        s_values = np.linspace(0.0, 1.0, N)
        delta_s = 1.0 / max(N - 1, 1)

        for i in range(N - 1):
            z1 = latents[i]
            z2 = latents[i + 1]
            lab1 = lab_list[i]
            lab2 = lab_list[i + 1]
            depth1 = depth_list[i]
            depth2 = depth_list[i + 1]
            low1 = fft_low_list[i]
            low2 = fft_low_list[i + 1]
            high1 = fft_high_list[i]
            high2 = fft_high_list[i + 1]

            s_i = s_values[i]
            local_path = local_latent_paths[i]

            for k in range(num_steps_between):
                t = k / float(num_steps_between)

                # --- латенты ---
                T_it = local_path[k]
                L_it = lerp_np(z1, z2, t)
                s = s_i + t * delta_s
                C_s = global_curve(s)

                z_final = (
                    (1.0 - global_alpha) * L_it
                    + global_alpha * C_s
                    + local_alpha * (T_it - L_it)
                )

                # Первичный decode
                img_latent = self.vae.decode(z_final)
                img_rgb = pil_to_np_rgb(img_latent)

                # --- цвет LAB ---
                if use_lab:
                    lab_interp = interpolate_lab(lab1, lab2, t)
                    rgb_lab = lab_to_rgb_np(lab_interp)
                else:
                    rgb_lab = img_rgb

                # --- глубина (можно использовать дальше в post-processing) ---
                if use_depth and depth1 is not None and depth2 is not None:
                    depth_interp = (1.0 - t) * depth1 + t * depth2
                    # простой псевдо-ambient occlusion: затемнить области с большей глубиной
                    depth_mask = 1.0 - 0.3 * depth_interp[..., None]
                    rgb_depth = np.clip(rgb_lab * depth_mask, 0, 1)
                else:
                    rgb_depth = rgb_lab

                # --- спектр (FFT по яркости) ---
                if use_fft and low1 is not None and low2 is not None:
                    low_i, high_i = interpolate_fft(low1, low2, high1, high2, t)
                    Y = fft_recompose_luminance(low_i, high_i, output_size)
                    rgb_fft = apply_luminance_to_rgb(rgb_depth, Y)
                else:
                    rgb_fft = rgb_depth

                frame = np_rgb_to_pil(rgb_fft)
                frames.append(frame)

        # Добавляем последний оригинальный кадр
        frames.append(base_images[-1])

        return frames

    # ---------- внутренние методы ----------

    def _build_global_curve(self, latents: np.ndarray):
        """
        PCA до 3D + CubicSpline по компонентам + обратный маппинг.
        Возвращает C(s): [0,1] -> latent[D]
        """
        N, D = latents.shape
        s_vals = np.linspace(0.0, 1.0, N)

        pca_dim = min(3, D)
        pca = PCA(n_components=pca_dim)
        latents_pca = pca.fit_transform(latents)  # [N, pca_dim]

        splines = []
        for d in range(pca_dim):
            spl = CubicSpline(s_vals, latents_pca[:, d])
            splines.append(spl)

        def C(s: float) -> np.ndarray:
            s_clamped = float(np.clip(s, 0.0, 1.0))
            p = np.array([spl(s_clamped) for spl in splines])
            p_full = pca.inverse_transform(p.reshape(1, -1))[0]
            return p_full

        return C

    def _build_local_latent_paths(
        self,
        latents: np.ndarray,
        num_steps_between: int
    ) -> List[List[np.ndarray]]:
        """
        Для каждой пары (i,i+1) строим список slerp-латентов.
        """
        N, D = latents.shape
        all_paths: List[List[np.ndarray]] = []
        for i in range(N - 1):
            z1 = latents[i]
            z2 = latents[i + 1]
            path_i = []
            for k in range(num_steps_between):
                t = k / float(num_steps_between)
                z_t = slerp_np(t, z1, z2)
                path_i.append(z_t)
            all_paths.append(path_i)
        return all_paths


# ==========================
# Пример использования
# ==========================

if __name__ == "__main__":
    """
    Пример запуска:
      - Берём все jpg/png из папки input_folder
      - Генерируем интерполированные кадры
      - Сохраняем в output_folder
    """

    input_folder = "path/to/your/images"
    output_folder = "path/to/output_frames"
    os.makedirs(output_folder, exist_ok=True)

    image_paths = [
        os.path.join(input_folder, f)
        for f in sorted(os.listdir(input_folder))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = MultiLevelInterpolationPipeline(device=device)

    frames = pipe.run(
        image_paths,
        num_steps_between=8,
        global_alpha=0.6,
        local_alpha=1.0,
        use_fft=True,
        use_lab=True,
        use_depth=True,
        output_size=(512, 512),
    )

    for i, frame in enumerate(frames): frame.save(os.path.join(output_folder, f"frame_{i:05d}.png"))
