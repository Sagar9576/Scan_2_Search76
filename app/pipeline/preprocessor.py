import cv2
import numpy as np
from typing import Tuple, Dict, Any, List

class ImagePreprocessor:
    def __init__(self, max_skew_correction: float = 45.0):
        self.max_skew_correction = max_skew_correction

    def compute_quality_metrics(self, image: np.ndarray) -> Dict[str, float]:
        """Calculates image quality metrics: sharpness (Laplacian variance), contrast, and skew angle."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 1. Sharpness via variance of Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = float(laplacian.var())

        # 2. Contrast via standard deviation of pixel intensities
        contrast = float(np.std(gray))

        # 3. Skew Angle
        skew_angle = self.detect_skew_angle(gray)

        # 4. Illumination uniformity
        p5 = float(np.percentile(gray, 5))
        p95 = float(np.percentile(gray, 95))
        illumination_ratio = float(p5 / (p95 + 1e-5))

        return {
            "sharpness": round(sharpness, 2),
            "contrast": round(contrast, 2),
            "skew_angle": round(skew_angle, 2),
            "illumination_ratio": round(illumination_ratio, 3)
        }

    def detect_skew_angle(self, gray: np.ndarray) -> float:
        """Detects dominant skew angle using fast downsampled Hough Line Transform and bounding boxes."""
        gh, gw = gray.shape[:2]
        if gw > 900:
            f = 900.0 / gw
            work = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        else:
            work = gray

        edges = cv2.Canny(work, 50, 150, apertureSize=3)
        min_len = max(40, int(work.shape[1] * 0.10))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=min_len, maxLineGap=10)

        angles = []
        if lines is not None:
            for line in lines:
                pts = line.reshape(-1)
                if len(pts) >= 4:
                    x1, y1, x2, y2 = pts[:4]
                    dx = float(x2 - x1)
                    dy = float(y2 - y1)
                    if abs(dx) > 1e-5:
                        angle = np.degrees(np.arctan2(dy, dx))
                        if abs(angle) <= self.max_skew_correction:
                            angles.append(angle)

        if len(angles) >= 5:
            return float(np.median(angles))

        thresh = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) > 50:
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            angle = -(90 + angle) if angle < -45 else -angle
            if abs(angle) <= self.max_skew_correction:
                return float(angle)

        return 0.0

    def deskew(self, image: np.ndarray, angle: float = None) -> Tuple[np.ndarray, float]:
        """Rotates image to correct skew."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if angle is None:
            angle = self.detect_skew_angle(gray)

        if abs(angle) < 0.3:
            return image, 0.0

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]

        deskewed = cv2.warpAffine(
            image, M, (new_w, new_h), 
            flags=cv2.INTER_CUBIC, 
            borderMode=cv2.BORDER_CONSTANT, 
            borderValue=(255, 255, 255) if len(image.shape) == 3 else 255
        )
        return deskewed, angle

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) on L channel."""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced_lab = cv2.merge((cl, a, b))
            return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            return clahe.apply(image)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Bilateral filtering to reduce noise while maintaining sharp text edges."""
        return cv2.bilateralFilter(image, d=7, sigmaColor=50, sigmaSpace=50)

    def binarize(self, gray: np.ndarray) -> np.ndarray:
        """Combines Otsu and Gaussian adaptive thresholding."""
        se = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, se)
        diff = cv2.absdiff(gray, bg)
        norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
        _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary

    def _wiener_deconvolve(self, gray_f: np.ndarray, sigma: float = 1.4, nsr: float = 0.03) -> np.ndarray:
        """
        Frequency-domain Wiener deconvolution with replicate boundary padding
        to invert optical Gaussian blur cleanly without border ringing artifacts.
        """
        h, w = gray_f.shape
        pad = max(16, int(np.ceil(sigma * 4)))
        opt_h = cv2.getOptimalDFTSize(h + 2 * pad)
        opt_w = cv2.getOptimalDFTSize(w + 2 * pad)
        pad_b = opt_h - h - pad
        pad_r = opt_w - w - pad
        padded = cv2.copyMakeBorder(gray_f, pad, pad_b, pad, pad_r, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape

        ksize = int(np.ceil(sigma * 6)) | 1
        g1d = cv2.getGaussianKernel(ksize, sigma)
        psf = g1d @ g1d.T
        psf_pad = np.zeros((ph, pw), dtype=np.float32)
        psf_pad[:ksize, :ksize] = psf
        psf_pad = np.roll(psf_pad, -(ksize // 2), axis=0)
        psf_pad = np.roll(psf_pad, -(ksize // 2), axis=1)

        G = np.fft.rfft2(padded)
        H = np.fft.rfft2(psf_pad)
        W = np.conj(H) / (np.abs(H) ** 2 + nsr)
        restored = np.fft.irfft2(G * W, s=(ph, pw))[pad:pad + h, pad:pad + w]
        return np.clip(restored, 0.0, 255.0)

    def compute_restoration_stats(self, raw_img: np.ndarray, clean_img: np.ndarray) -> Dict[str, float]:
        """Computes before/after sharpness, gain %, and pure white paper purity %."""
        raw_gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY) if len(raw_img.shape) == 3 else raw_img
        clean_gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY) if len(clean_img.shape) == 3 else clean_img
        raw_sharp = float(cv2.Laplacian(raw_gray, cv2.CV_64F).var())
        clean_sharp = float(cv2.Laplacian(clean_gray, cv2.CV_64F).var())
        gain_pct = round(((clean_sharp - raw_sharp) / max(1.0, raw_sharp)) * 100.0, 1)
        paper_purity = round(float(np.mean(clean_gray >= 245)) * 100.0, 1)
        return {
            "raw_sharpness": round(raw_sharp, 1),
            "clean_sharpness": round(clean_sharp, 1),
            "sharpness_gain_pct": max(0.0, gain_pct),
            "paper_purity_pct": paper_purity,
        }

    def restore_clean_document(self, image: np.ndarray, preset: str = "magic") -> np.ndarray:
        """
        Studio-Grade Document Restoration, Optical De-Blurring & Broken-Stroke Repair:
        - Corrects geometric skew cleanly before enhancement.
        - Adaptively upsamples low-resolution scans via Lanczos-4 interpolation.
        - Removes salt-and-pepper dust & JPEG blocking via impulse + bilateral filtering.
        - Uses morphological closing illumination surface so uneven shadows AND shaded table
          header cells normalize cleanly with zero border halos.
        - Inverts Gaussian optical blur via edge-guided 2D Wiener deconvolution.
        - Bridges hairline breaks in damaged/faded ink strokes at 2x supersampled resolution.
        - Prunes isolated noise dots & faint smudges with scale-aware connected-component filtering.
        """
        if image is None:
            return image

        preset_lower = (preset or "magic").lower()

        # 1. Geometric Deskew
        deskewed, _ = self.deskew(image)
        h0, w0 = deskewed.shape[:2]

        # Guard: Do NOT over-process an already crisp, high-contrast digital document (preserves shaded headers, decimal dots & sharp typography)
        gray_chk = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY) if len(deskewed.shape) == 3 else deskewed
        chk_sharp = float(cv2.Laplacian(gray_chk, cv2.CV_64F).var())
        chk_purity = float(np.mean(gray_chk >= 242))
        if chk_sharp >= 135.0 and chk_purity >= 0.62 and "extreme" not in preset_lower:
            return deskewed.copy() if len(deskewed.shape) == 3 else cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)

        # 2. Adaptive Lanczos4 upsampling for low-resolution / pixelated scans
        scale = 1.0
        if w0 < 1600:
            scale = min(2.5, 1800.0 / max(1, w0))
            work = cv2.resize(deskewed, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        else:
            work = deskewed.copy()
        area_scale = scale * scale

        has_color = len(work.shape) == 3
        if has_color:
            lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            gray = l
        else:
            gray = work.copy()
        h, w = gray.shape

        # 3. Impulse speckle cleanup + edge-preserving bilateral grain smoothing
        med3 = cv2.medianBlur(gray, 3)
        impulse_mask = np.abs(gray.astype(np.int16) - med3.astype(np.int16)) > 30
        cleaned_gray = np.where(impulse_mask, med3, gray).astype(np.uint8)
        denoised = cv2.bilateralFilter(cleaned_gray, d=7, sigmaColor=26, sigmaSpace=26)

        lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())

        # 4. Morphological-closing background surface (preserves shaded cell boundaries, zero halo)
        k_close = max(21, min(39, int((w // 65) | 1)))
        se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        bg_close = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, se_close)
        bg_smooth = cv2.GaussianBlur(bg_close, (5, 5), 0).astype(np.float32)

        # 5. Edge-guided Wiener optical blur inversion
        if lap_var < 15:
            sigma, nsr = 2.15, 0.022
        elif lap_var < 35:
            sigma, nsr = 1.80, 0.025
        elif lap_var < 95:
            sigma, nsr = 1.35, 0.022
        elif lap_var < 250:
            sigma, nsr = 0.85, 0.032
        else:
            sigma, nsr = 0.55, 0.050

        if "extreme" in preset_lower or "shock" in preset_lower:
            sigma *= 1.15
            nsr *= 0.80

        deconv = self._wiener_deconvolve(denoised.astype(np.float32), sigma=sigma, nsr=nsr)

        # Dynamic noise floor estimated from paper texture variation
        raw_ink = np.maximum(0.0, bg_smooth - denoised.astype(np.float32))
        flat_pixels = raw_ink[raw_ink < 26.0]
        if len(flat_pixels) > 500:
            paper_std = float(np.std(flat_pixels))
            noise_floor = max(10.0, min(22.0, 8.0 + paper_std * 2.0))
        else:
            noise_floor = 11.0
        if "extreme" in preset_lower or "shock" in preset_lower:
            noise_floor = max(8.5, noise_floor - 1.5)

        # Restrict Wiener restoration to text/edge activity neighborhoods so blank paper stays pure
        ink_region = cv2.dilate(
            (raw_ink > noise_floor * 0.65).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        ink_weight = cv2.GaussianBlur(ink_region.astype(np.float32), (7, 7), 0)
        guided_deconv = ink_weight * deconv + (1.0 - ink_weight) * denoised.astype(np.float32)

        ink_signal = np.maximum(0.0, bg_smooth - guided_deconv)
        ink_signal = np.where(ink_signal <= noise_floor, 0.0, ink_signal - noise_floor)

        # 6. Sigmoid S-Curve Normalization (shrinks blur halos while solidifying stroke cores)
        nz = ink_signal[ink_signal > 0]
        p90 = float(np.percentile(nz, 90)) if len(nz) > 100 else 65.0
        global_sat = max(28.0, min(p90 * 0.90, 92.0))

        se_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        local_peak = cv2.dilate(ink_signal, se_loc)
        local_peak = cv2.GaussianBlur(local_peak, (25, 25), 0)
        adaptive_sat = np.clip(0.60 * global_sat + 0.40 * np.maximum(22.0, local_peak * 0.90), 22.0, 95.0)

        x = np.clip(ink_signal / adaptive_sat, 0.0, 1.0)
        mid = 0.27 if ("extreme" in preset_lower or "shock" in preset_lower) else 0.31
        k_steep = 8.5 if ("extreme" in preset_lower or "shock" in preset_lower) else 7.8
        sig = 1.0 / (1.0 + np.exp(-k_steep * (x - mid)))
        s0 = 1.0 / (1.0 + np.exp(-k_steep * (0.0 - mid)))
        s1 = 1.0 / (1.0 + np.exp(-k_steep * (1.0 - mid)))
        norm = np.clip((sig - s0) / (s1 - s0), 0.0, 1.0)

        clean_gray = ((1.0 - norm) * 255.0).astype(np.uint8)
        clean_gray[x <= 0.06] = 255

        # 7. Crack-only Opposite-Neighbor Stroke Repair (heals broken strokes without pinching letter loops)
        inv = 255.0 - clean_gray.astype(np.float32)
        left = np.roll(inv, 1, axis=1)
        right = np.roll(inv, -1, axis=1)
        up_n = np.roll(inv, 1, axis=0)
        down_n = np.roll(inv, -1, axis=0)
        crack_fill = np.maximum(np.minimum(left, right), np.minimum(up_n, down_n)) * 0.72
        repaired = np.clip(255.0 - np.maximum(inv, crack_fill), 0, 255).astype(np.uint8)

        blur = cv2.GaussianBlur(repaired, (0, 0), 0.85)
        sharp = np.clip(cv2.addWeighted(repaired, 1.25, blur, -0.25, 0), 0, 255).astype(np.uint8)
        sharp[sharp >= 232] = 255

        # 8. Fast Vectorized Scale- & Proximity-Aware Connected-Component Despeckling
        dark_mask = (sharp < 232).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
        if n_lbl > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            min_tiny = int(round(7 * area_scale))
            max_orphan = int(round(30 * area_scale))

            keep_glyph = np.zeros(n_lbl, dtype=np.uint8)
            keep_glyph[1:] = (areas[1:] > max_orphan).astype(np.uint8)
            valid_glyph_mask = keep_glyph[labels]
            near_text = cv2.dilate(
                valid_glyph_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(28 * scale) | 1, int(28 * scale) | 1))
            )

            c_w = stats[1:, cv2.CC_STAT_WIDTH]
            c_h = stats[1:, cv2.CC_STAT_HEIGHT]
            c_x = np.minimum(w - 1, stats[1:, cv2.CC_STAT_LEFT] + c_w // 2)
            c_y = np.minimum(h - 1, stats[1:, cv2.CC_STAT_TOP] + c_h // 2)
            a_1 = areas[1:]

            tiny_mask = (a_1 <= max(2, int(round(2 * area_scale)))) | ((a_1 <= min_tiny) & (near_text[c_y, c_x] == 0))
            orphan_mask = (a_1 <= max_orphan) & (near_text[c_y, c_x] == 0)
            faint_mask = np.zeros(n_lbl - 1, dtype=bool)
            for k in np.where((a_1 > max_orphan) & (a_1 <= int(110 * area_scale)))[0]:
                idx_lbl = k + 1
                bx, by = stats[idx_lbl, cv2.CC_STAT_LEFT], stats[idx_lbl, cv2.CC_STAT_TOP]
                bw, bh = stats[idx_lbl, cv2.CC_STAT_WIDTH], stats[idx_lbl, cv2.CC_STAT_HEIGHT]
                roi_lbl = labels[by:by + bh, bx:bx + bw]
                roi_sh = sharp[by:by + bh, bx:bx + bw]
                if float(np.min(roi_sh[roi_lbl == idx_lbl])) > 165.0:
                    faint_mask[k] = True

            remove_ids = np.zeros(n_lbl, dtype=bool)
            remove_ids[1:] = tiny_mask | orphan_mask | faint_mask
            sharp[remove_ids[labels]] = 255

        # 9. Preserve inverted dark banners (e.g. navy table headers with white text) and color accents
        bg_open = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, se_close)
        dark_banner_mask = cv2.dilate((bg_open < 120).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))) > 0

        if has_color:
            chroma = cv2.absdiff(a, 128) + cv2.absdiff(b, 128)
            color_thresh = 10 if "color" in preset_lower else 16
            color_mask = ((chroma > color_thresh) & (gray < 236)) | dark_banner_mask

            out_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            out_bgr[color_mask] = work[color_mask]
            return out_bgr
        else:
            out_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            out_bgr[dark_banner_mask] = cv2.cvtColor(gray[dark_banner_mask], cv2.COLOR_GRAY2BGR) if len(work.shape) == 2 else work[dark_banner_mask]
            return out_bgr

    def clear_image_progressive(
        self,
        image: np.ndarray,
        iterations: int = 3,
        preset: str = "magic",
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Progressive Multi-Iteration Image Clearing Pipeline BEFORE Data Extraction:
        - When iterations == 1 (non-blurry crisp scan): performs 1 fast optical background/skew normalization.
        - When iterations == 3 (blurry, noisy, low-contrast, or skewed scan): performs 3 distinct optical refinement passes:
            1) Iteration 1: Geometric deskew, Lanczos4 scale normalization, bilateral denoising & shadow surface flattening.
            2) Iteration 2: Optical 2D Wiener PSF deconvolution, Sigmoid S-curve contrast & crack-only stroke healing.
            3) Iteration 3: High-frequency unsharp crisping, connected-component residual speck pruning & crisp ink lock.
        Returns (cleared_image, metadata_dict).
        """
        if image is None or image.size == 0:
            return image, {"iterations_completed": 0, "stage_metrics": [], "scale_factor": 1.0}

        iters = max(1, min(3, int(iterations or 3)))
        raw_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        raw_sharp = float(cv2.Laplacian(raw_gray, cv2.CV_64F).var())
        stage_metrics: List[Dict[str, Any]] = []

        # Fast path (1 iteration for crisp non-blurry image scan)
        if iters == 1:
            cleared_1 = self.restore_clean_document(image, preset=preset)
            g1 = cv2.cvtColor(cleared_1, cv2.COLOR_BGR2GRAY) if len(cleared_1.shape) == 3 else cleared_1
            s1 = float(cv2.Laplacian(g1, cv2.CV_64F).var())
            stage_metrics.append({"iteration": 1, "name": "Clean Scan Background & Skew Normalization", "sharpness": round(s1, 1)})
            scale_x = cleared_1.shape[1] / max(1, image.shape[1])
            scale_y = cleared_1.shape[0] / max(1, image.shape[0])
            return cleared_1, {
                "iterations_completed": 1,
                "raw_sharpness": round(raw_sharp, 1),
                "final_sharpness": round(s1, 1),
                "scale_x": round(scale_x, 4),
                "scale_y": round(scale_y, 4),
                "stage_metrics": stage_metrics,
            }

        # 3-Iteration Progressive Clearing for Blurry / Noisy / Degraded Inputs
        # --- Clearing Iteration 1: Deskew + Upscale + Bilateral Denoise + Morphological Illumination Equalization ---
        deskewed, skew_deg = self.deskew(image)
        h0, w0 = deskewed.shape[:2]
        scale = min(2.0, 1400.0 / max(1, w0)) if w0 < 1200 else 1.0
        work = cv2.resize(deskewed, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4) if scale > 1.0 else deskewed.copy()

        has_color = len(work.shape) == 3
        if has_color:
            lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            gray_work = l_ch
        else:
            gray_work = work.copy()
            a_ch = b_ch = None

        med3 = cv2.medianBlur(gray_work, 3)
        impulse_mask = np.abs(gray_work.astype(np.int16) - med3.astype(np.int16)) > 28
        imp_clean = np.where(impulse_mask, med3, gray_work).astype(np.uint8)
        denoised = cv2.bilateralFilter(imp_clean, d=5, sigmaColor=26, sigmaSpace=26)

        h, w = denoised.shape[:2]
        k_close = max(21, min(39, int((w // 65) | 1)))
        se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        bg_close = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, se_close)
        bg_smooth = cv2.GaussianBlur(bg_close, (5, 5), 0).astype(np.float32)

        # Stage 1 normalized image
        illum_diff = np.maximum(0.0, bg_smooth - denoised.astype(np.float32))
        stage1_gray = np.clip(255.0 - illum_diff * 1.45, 0, 255).astype(np.uint8)
        s1 = float(cv2.Laplacian(stage1_gray, cv2.CV_64F).var())
        stage_metrics.append({"iteration": 1, "name": "Spatial Denoise, Deskew & Illumination Normalization", "sharpness": round(s1, 1)})

        # --- Clearing Iteration 2: Optical 2D Wiener Deconvolution + Sigmoid Contrast + Crack Repair ---
        lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())
        if lap_var < 15:
            sigma, nsr = 2.20, 0.020
        elif lap_var < 35:
            sigma, nsr = 1.85, 0.022
        elif lap_var < 95:
            sigma, nsr = 1.40, 0.022
        else:
            sigma, nsr = 0.90, 0.030

        deconv = self._wiener_deconvolve(denoised.astype(np.float32), sigma=sigma, nsr=nsr)
        raw_ink = np.maximum(0.0, bg_smooth - denoised.astype(np.float32))
        flat_pixels = raw_ink[raw_ink < 26.0]
        noise_floor = max(9.0, min(21.0, 8.0 + float(np.std(flat_pixels)) * 1.9)) if len(flat_pixels) > 500 else 10.5

        ink_region = cv2.dilate((raw_ink > noise_floor * 0.65).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        ink_weight = cv2.GaussianBlur(ink_region.astype(np.float32), (7, 7), 0)
        guided_deconv = ink_weight * deconv + (1.0 - ink_weight) * denoised.astype(np.float32)

        ink_signal = np.maximum(0.0, bg_smooth - guided_deconv)
        ink_signal = np.where(ink_signal <= noise_floor, 0.0, ink_signal - noise_floor)

        nz = ink_signal[ink_signal > 0]
        p90 = float(np.percentile(nz, 90)) if len(nz) > 100 else 65.0
        global_sat = max(28.0, min(p90 * 0.90, 92.0))
        local_peak = cv2.GaussianBlur(cv2.dilate(ink_signal, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))), (25, 25), 0)
        adaptive_sat = np.clip(0.60 * global_sat + 0.40 * np.maximum(22.0, local_peak * 0.90), 22.0, 95.0)

        x = np.clip(ink_signal / adaptive_sat, 0.0, 1.0)
        mid, k_steep = 0.29, 8.1
        sig = 1.0 / (1.0 + np.exp(-k_steep * (x - mid)))
        s0 = 1.0 / (1.0 + np.exp(-k_steep * (0.0 - mid)))
        s1_sig = 1.0 / (1.0 + np.exp(-k_steep * (1.0 - mid)))
        norm = np.clip((sig - s0) / (s1_sig - s0), 0.0, 1.0)

        stage2_gray = ((1.0 - norm) * 255.0).astype(np.uint8)
        stage2_gray[x <= 0.06] = 255

        # Opposite-neighbor hairline crack repair
        inv = 255.0 - stage2_gray.astype(np.float32)
        crack_fill = np.maximum(
            np.minimum(np.roll(inv, 1, axis=1), np.roll(inv, -1, axis=1)),
            np.minimum(np.roll(inv, 1, axis=0), np.roll(inv, -1, axis=0)),
        ) * 0.72
        stage2_gray = np.clip(255.0 - np.maximum(inv, crack_fill), 0, 255).astype(np.uint8)
        s2 = float(cv2.Laplacian(stage2_gray, cv2.CV_64F).var())
        stage_metrics.append({"iteration": 2, "name": "Optical Wiener Deblur & Stroke Repair", "sharpness": round(s2, 1)})

        # --- Clearing Iteration 3: High-Frequency Crispness, Vectorized Despeckle & Ink Lock ---
        area_scale = scale * scale
        blur_u = cv2.GaussianBlur(stage2_gray, (0, 0), 0.85)
        sharp = np.clip(cv2.addWeighted(stage2_gray, 1.28, blur_u, -0.28, 0), 0, 255).astype(np.uint8)
        sharp[sharp >= 234] = 255

        dark_mask = (sharp < 234).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
        if n_lbl > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            min_tiny = int(round(7 * area_scale))
            max_orphan = int(round(30 * area_scale))
            keep_glyph = np.zeros(n_lbl, dtype=np.uint8)
            keep_glyph[1:] = (areas[1:] > max_orphan).astype(np.uint8)
            near_text = cv2.dilate(keep_glyph[labels], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(28 * scale) | 1, int(28 * scale) | 1)))

            c_w = stats[1:, cv2.CC_STAT_WIDTH]
            c_h = stats[1:, cv2.CC_STAT_HEIGHT]
            c_x = np.minimum(w - 1, stats[1:, cv2.CC_STAT_LEFT] + c_w // 2)
            c_y = np.minimum(h - 1, stats[1:, cv2.CC_STAT_TOP] + c_h // 2)
            a_1 = areas[1:]
            tiny_mask = (a_1 <= max(2, int(round(2 * area_scale)))) | ((a_1 <= min_tiny) & (near_text[c_y, c_x] == 0))
            orphan_mask = (a_1 <= max_orphan) & (near_text[c_y, c_x] == 0)

            faint_mask = np.zeros(n_lbl - 1, dtype=bool)
            for k in np.where((a_1 > max_orphan) & (a_1 <= int(110 * area_scale)))[0]:
                idx_lbl = k + 1
                bx, by = stats[idx_lbl, cv2.CC_STAT_LEFT], stats[idx_lbl, cv2.CC_STAT_TOP]
                bw, bh = stats[idx_lbl, cv2.CC_STAT_WIDTH], stats[idx_lbl, cv2.CC_STAT_HEIGHT]
                if float(np.min(sharp[by:by + bh, bx:bx + bw][labels[by:by + bh, bx:bx + bw] == idx_lbl])) > 165.0:
                    faint_mask[k] = True

            remove_ids = np.zeros(n_lbl, dtype=bool)
            remove_ids[1:] = tiny_mask | orphan_mask | faint_mask
            sharp[remove_ids[labels]] = 255

        s3 = float(cv2.Laplacian(sharp, cv2.CV_64F).var())
        stage_metrics.append({"iteration": 3, "name": "Stroke Crispness, Vector Despeckle & Paper Lock", "sharpness": round(s3, 1)})

        bg_open = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, se_close)
        dark_banner_mask = cv2.dilate((bg_open < 120).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))) > 0

        if has_color and a_ch is not None and b_ch is not None:
            chroma = cv2.absdiff(a_ch, 128) + cv2.absdiff(b_ch, 128)
            color_thresh = 10 if "color" in (preset or "").lower() else 16
            color_mask = ((chroma > color_thresh) & (gray_work < 236)) | dark_banner_mask
            out_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            out_bgr[color_mask] = work[color_mask]
        else:
            out_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            if len(work.shape) == 3:
                out_bgr[dark_banner_mask] = work[dark_banner_mask]

        scale_x = out_bgr.shape[1] / max(1, image.shape[1])
        scale_y = out_bgr.shape[0] / max(1, image.shape[0])
        return out_bgr, {
            "iterations_completed": 3,
            "skew_corrected_deg": round(float(skew_deg), 2),
            "raw_sharpness": round(raw_sharp, 1),
            "final_sharpness": round(s3, 1),
            "scale_x": round(scale_x, 4),
            "scale_y": round(scale_y, 4),
            "stage_metrics": stage_metrics,
        }

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Full preprocessing pipeline: deskew -> denoise -> contrast enhancement."""
        metrics_raw = self.compute_quality_metrics(image)
        deskewed, angle = self.deskew(image, metrics_raw["skew_angle"])
        denoised = self.denoise(deskewed)
        enhanced = self.enhance_contrast(denoised)
        metrics_final = self.compute_quality_metrics(enhanced)

        return enhanced, {
            "initial_metrics": metrics_raw,
            "final_metrics": metrics_final,
            "applied_skew_correction": angle
        }
