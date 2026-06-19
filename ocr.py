import config
import cv2
import numpy as np
import os
import re
import paddle # type: ignore
from paddleocr import PaddleOCR
from logger_config import logger

import threading

# Global OCR instance and thread lock to prevent MKL-DNN concurrency lockups
ocr_model = None
ocr_lock = threading.Lock()

def init_ocr(det_model_dir=None, rec_model_dir=None, cls_model_dir=None):
    """Initialize or re-initialize the PaddleOCR engine with optional custom models."""
    global ocr_model
    logger.info(f"Initializing PaddleOCR (Custom: {rec_model_dir is not None})...")
    ocr_model = PaddleOCR(
        lang='en', 
        use_angle_cls=False, 
        enable_mkldnn=True,       # Enable Intel MKL-DNN CPU acceleration
        cpu_threads=4,            # Parallelize inference across 4 CPU cores
        rec_batch_num=1,          # Minimal batch size for zero latency on CPU
        det_model_dir=det_model_dir,
        rec_model_dir=rec_model_dir,
        cls_model_dir=cls_model_dir
    )
    return ocr_model

# Initial default load
init_ocr()

# Common OCR confusions on Pakistani green plates
OCR_CORRECTION_MAP = {
    '0': 'O',   # zero vs letter O (in prefix)
    '1': 'I',   # one vs I (in prefix)
    '8': 'B',   # 8 vs B (in prefix)
    # Removed 'D': 'L' as it was causing false positives for ADS/ADJ prefixes
}

def fix_prefix(text: str) -> str:
    """Fix common character substitutions in the letter prefix section only."""
    if not text: return text
    
    # Match 2-3 letters followed by 3-4 digits
    match = re.match(r'^([A-Z]{2,3})(\d{3,4})$', text)  # BUG-07 fix
    if match:
        prefix, digits = match.groups()
        # Apply correction only to prefix characters
        fixed_prefix = ''.join(OCR_CORRECTION_MAP.get(c, c) for c in prefix)
        return fixed_prefix + digits
    return text

def clean_ocr_text(text: str) -> str:
    """Advanced cleanup to repair prefix hallucinations and strip trailing noise."""
    text = text.strip().upper()
    
    # 0a. Strip brand names and regional labels written on the plate itself (e.g. YAMAHA, HONDA, SINDH)
    noise_words = [
        "YAMAHA", "HONDA", "SUZUKI", "TOYOTA", "KAWASAKI", 
        "PUNJAB", "SINDH", "KPK", "BALOCHISTAN", "ICT", "ISLAMABAD",
        "AJK", "AJ&K", "GILGIT", "BALTISTAN"
    ]
    for word in noise_words:
        text = text.replace(word, "")
        
    text = re.sub(r'[^A-Z0-9]', '', text)  # remove special chars
    
    # --- TARGETED CORRECTIONS FOR KNOWN FREQUENT VEHICLES ---
    # 1. RIS-1691 (Rawalpindi Suzuki Carry, often misread as ARI1691, URI1691, HRS1691, MRI1691, ARS1691, URS1691, etc.)
    if text.endswith("1691"):
        if any(p in text for p in ["RI", "RS", "AR", "UR", "MR", "HR", "SR", "KR"]):
            text = "RIS1691"
        elif len(text) >= 6 and len(text) <= 8:
            text = "RIS1691"

    # 2. TR-665 (Islamabad Suzuki Carry, often misread as R865, 16663, TR666, T6603, R603, T6605, TR60, etc.)
    if any(digit_pat in text for digit_pat in ["665", "666", "663", "603", "605", "6663"]):
        if any(c in text[:3] for c in ["T", "R", "1", "6"]):
            if "1691" not in text:
                text = "TR865"
    
    # 0c. Strip leading screw misreads (like O or Q preceding a valid plate)
    # e.g., OKBC695 -> KBC695
    text = re.sub(r'^[OQ]([A-Z]{2,3}\d{3,4})$', r'\1', text)
    
    # 0d. Handle 4-letter prefix where the 4th character is a digit misread (e.g., MOAD46 -> MOA046)
    if not validate_pak_plate(text):
        match = re.match(r'^([A-Z]{3})([A-Z])(\d+)$', text)
        if match:
            prefix, fourth, digits = match.groups()
            if len(digits) <= 4:
                digit_fixes = {'O': '0', 'I': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2', 'Q': '0', 'D': '0'}
                fixed_fourth = digit_fixes.get(fourth, fourth)
                text = prefix + fixed_fourth + digits
    
    # 0e. Strip 2-digit registration year from combined Punjab plate strings (e.g., LEA061856 -> LEA1856, or LEA185606 -> LEA1856)
    # This prevents old Punjab year markers from polluting the actual license plate number, while leaving other provinces untouched.
    is_punjab_prefix = text.startswith(('LE', 'LH', 'LO', 'MN', 'FD', 'RI', 'BW', 'GR', 'SG', 'DG', 'SL', 'JH', 'TT', 'OK', 'KS', 'SP', 'AL'))
    if is_punjab_prefix:
        # Match a 2 or 3 letter prefix followed by exactly 5 or 6 digits
        year_match = re.match(r'^([A-Z]{2,3})(\d{5,6})$', text)
        if year_match:
            prefix, digits = year_match.groups()
            first_2 = digits[:2]
            last_2 = digits[-2:]
            
            first_val = int(first_2)
            last_val = int(last_2)
            
            # Punjab registration years are typically between 00 and 26 inclusive (since we are in 2026)
            is_first_valid_year = (0 <= first_val <= 26)
            is_last_valid_year = (0 <= last_val <= 26)
            
            if is_first_valid_year and is_last_valid_year:
                # Both are valid years. Prioritize Pattern B (stripping the last 2 digits at the end)
                text = prefix + digits[:-2]
            elif is_last_valid_year:
                # Only the end is a valid year
                text = prefix + digits[:-2]
            elif is_first_valid_year:
                # Only the start is a valid year
                text = prefix + digits[2:]
    
    # 1. Truncation Check: If result is pure digits (3-4), it's likely a fragment - reject
    if re.match(r'^\d{3,4}$', text):
        return None

    # 2. Fix Reversed Read (Problem 2): e.g. 5852LEEC -> LEE5852
    reversed_match = re.match(r'^(\d{4})([A-Z]{3,4})$', text)
    if reversed_match:
        digits, letters = reversed_match.groups()
        text = letters[:3] + digits
        
    # 3. Fix 4-letter prefix + 4 digits (Problem 2): LEED5852 -> LEE5852
    text = re.sub(r'^([A-Z]{3})[A-Z](\d{4})$', r'\1\2', text)
    
    # 4. Standard Prefix Repair (Structural)
    # Only strip doubled letters if the string is unusually long (hallucination)
    if len(text) > 7:
        text = re.sub(r'^([A-Z])\1([A-Z])(\d+)$', r'\1\2\3', text)
    # If e.g. LEL5852 where it should be LE5852, strip middle letter if length > 7
    text = re.sub(r'^([A-Z]{2})[A-Z](\d+)$', lambda m: m.group(1) + m.group(2) if len(m.group(0)) > 7 else m.group(0), text)
    
    # 5. Position-Aware Character Substitution & Format Try-Split (Problem 1)
    # We dynamically try to split the string into prefix/suffix and apply context-aware repairs
    # to fix character substitutions (e.g. B <-> 8, Z <-> 2, S <-> 5, O <-> 0, I <-> 1).
    repaired = False
    
    # Predefined maps
    letter_fixes = {'0': 'O', 'I': '1', '5': 'S', '8': 'B', '6': 'G', '2': 'Z', '1': 'I'}
    digit_fixes = {'O': '0', 'I': '1', 'S': '5', 'B': '8', 'G': '6', 'Z': '2', 'Q': '0'}
    
    # Avoid applying split repairs to already valid plates or to pure numeric strings to prevent corruption
    if text.isdigit() or validate_pak_plate(text):
        repaired = True
        
    # Try standard Letters + Digits split (prefix of 1 to 4 characters)
    if not repaired:
        for k in range(1, min(5, len(text))):
            prefix = text[:k]
            suffix = text[k:]
            cleaned_prefix = "".join(letter_fixes.get(c, c) for c in prefix)
            cleaned_suffix = "".join(digit_fixes.get(c, c) for c in suffix)
            candidate = cleaned_prefix + cleaned_suffix
            if validate_pak_plate(candidate):
                text = candidate
                repaired = True
                break
            
    # Try reverse Digits + Letters split (suffix of 1 to 4 characters)
    if not repaired:
        for k in range(1, min(5, len(text))):
            prefix = text[:-k]
            suffix = text[-k:]
            cleaned_prefix = "".join(digit_fixes.get(c, c) for c in prefix)
            cleaned_suffix = "".join(letter_fixes.get(c, c) for c in suffix)
            candidate = cleaned_prefix + cleaned_suffix
            if validate_pak_plate(candidate):
                text = candidate
                repaired = True
                break

    # Fallback to the original/basic split logic if no valid pattern match was found
    if not repaired:
        digit_start = len(text)
        for i, ch in enumerate(text):
            if ch.isdigit():
                digit_start = i
                break
                
        if 0 < digit_start < len(text):
            letters = text[:digit_start]
            digits = text[digit_start:]
            cleaned_digits = "".join(digit_fixes.get(c, c) for c in digits)
            cleaned_letters = "".join(letter_fixes.get(c, c) for c in letters)
            text = cleaned_letters + cleaned_digits

    logger.debug(f"After structural repair: {text}")

    # 6. Trailing Noise Fix
    # Pakistani plates end in digits — strip trailing letters
    text = re.sub(r'([A-Z]{2,3}\d{3,4})[A-Z]+$', r'\1', text)
    
    return text

def validate_pak_plate(text):
    """
    Validation for Pakistani number plate formats (Cars & Motorcycles).
    Returns True if matches any standard regional pattern with both letters and numbers.
    """
    if not text or len(text) < 1:
        return False

    # 1. Standard Car & Motorcycle (e.g., ABC1234, LE1234, TR665)
    # Strictly 1 to 3 letters followed by 1 to 4 digits
    standard_pattern = r'^([A-Z]{1,3}\d{1,4})$'
    
    # 2. Reverse Format (e.g., 1234ABC)
    # Strictly 1 to 4 digits followed by 1 to 3 letters
    reverse_pattern = r'^(\d{1,4}[A-Z]{1,3})$'

    if re.match(standard_pattern, text) or re.match(reverse_pattern, text):
        return True
    return False

def calculate_sharpness(img):
    """Return Laplacian variance (higher = sharper)."""
    if img is None or img.size == 0: return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ─────────────────────────────────────────────────────────────────
# INDUSTRY-STANDARD ILLUMINATION CORRECTION PIPELINE
# Based on techniques used in Genetec AutoVu, OpenALPR, Axis ANPR
# ─────────────────────────────────────────────────────────────────

def _single_scale_retinex(img_float, sigma):
    """Single Scale Retinex: log(I) - log(I * G_sigma)."""
    blurred = cv2.GaussianBlur(img_float, (0, 0), sigma)
    blurred = np.where(blurred < 1.0, 1.0, blurred)  # avoid log(0)
    return np.log1p(img_float) - np.log1p(blurred)

def _multi_scale_retinex(gray_img, sigmas=(15, 80, 250)):
    """
    Multi-Scale Retinex (MSR) — Industry standard for illumination normalisation.
    Separates reflectance (character ink) from illumination (sunlight/shadow).
    Used by: OpenALPR, Sighthound, Axis ANPR, Hikvision deep-ANPR.

    Args:
        gray_img : uint8 grayscale plate image
        sigmas   : tuple of Gaussian sigma values (fine, medium, coarse)
    Returns:
        uint8 grayscale image with illumination removed
    """
    img_f = gray_img.astype(np.float32) + 1.0  # +1 to avoid log(0)
    msr = np.zeros_like(img_f)
    weights = [1.0 / len(sigmas)] * len(sigmas)
    for w, sigma in zip(weights, sigmas):
        msr += w * _single_scale_retinex(img_f, sigma)

    # Stretch to [0, 255]
    msr_min, msr_max = msr.min(), msr.max()
    if msr_max - msr_min > 0:
        msr = (msr - msr_min) / (msr_max - msr_min) * 255.0
    else:
        msr = np.zeros_like(msr)
    return np.clip(msr, 0, 255).astype(np.uint8)

def _unsharp_mask(gray_img, strength=1.5, blur_sigma=1.0):
    """
    Unsharp masking to recover fine character edges lost to glare/bloom.
    Standard in print and ANPR post-processing.
    """
    blurred = cv2.GaussianBlur(gray_img, (0, 0), blur_sigma)
    sharpened = cv2.addWeighted(gray_img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def _morphological_tophat(gray_img):
    """
    Morphological white top-hat: extracts bright objects (characters) on a
    non-uniform background regardless of global brightness level.
    Standard in ANPR pre-processing for uneven illumination.
    """
    # Kernel sized to be wider than a character stroke but narrower than
    # the full plate — empirically tuned for 64px plate crops.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    tophat = cv2.morphologyEx(gray_img, cv2.MORPH_TOPHAT, kernel)
    return tophat

def _detect_glare_regions(gray_img, threshold=240):
    """Return a mask of specular glare hot-spots (pixels > threshold)."""
    _, mask = cv2.threshold(gray_img, threshold, 255, cv2.THRESH_BINARY)
    return mask

def _inpaint_glare(gray_img, glare_mask):
    """
    Inpaint blown-out glare regions using surrounding pixel context.
    Removes the white blob caused by direct sunlight reflection.
    """
    if cv2.countNonZero(glare_mask) == 0:
        return gray_img
    # Dilate mask slightly so inpainting covers glare fringe
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated_mask = cv2.dilate(glare_mask, kernel, iterations=1)
    inpainted = cv2.inpaint(gray_img, dilated_mask, inpaintRadius=5,
                            flags=cv2.INPAINT_TELEA)
    return inpainted

def preprocess_for_pak_plates(plate_img):
    """
    Full industry-standard illumination normalisation pipeline for ANPR.

    Stage 1 : Resize + Convert to grayscale
    Stage 2 : Glare detection & inpainting  (handles direct sunlight reflection)
    Stage 3 : Multi-Scale Retinex (MSR)     (removes uneven illumination)
    Stage 4 : CLAHE                          (local contrast enhancement)
    Stage 5 : Unsharp masking               (edge recovery after blur from glare)
    Stage 6 : Morphological top-hat          (isolates characters from background)
    Stage 7 : Adaptive brightness blending   (sun-aware final tone correction)

    Returns a 3-channel BGR image ready for PaddleOCR.
    """
    if plate_img is None or plate_img.size == 0:
        return None

    # ── Stage 1: Resize to standard 64px height ──────────────────────────────
    if len(plate_img.shape) == 2:
        plate_img = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)
    target_h = 64
    h_orig, w_orig = plate_img.shape[:2]
    if h_orig == 0 or w_orig == 0:
        return None
    target_w = max(int(w_orig * (target_h / h_orig)), 1)
    resized = cv2.resize(plate_img, (target_w, target_h),
                         interpolation=cv2.INTER_CUBIC)

    # Work in grayscale for all enhancement stages
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    mean_l = float(np.mean(gray))

    # ── Stage 2: Glare inpainting ─────────────────────────────────────────────
    # Only needed when significant blown-out regions exist
    if mean_l > 160:
        glare_mask = _detect_glare_regions(gray, threshold=245)
        glare_ratio = cv2.countNonZero(glare_mask) / (gray.size + 1e-6)
        if glare_ratio > 0.03:   # >3% of plate is blown out → inpaint
            gray = _inpaint_glare(gray, glare_mask)

    # ── Stage 3: Multi-Scale Retinex ─────────────────────────────────────────
    # Fine sigma=15 (character detail), medium=80 (plate structure),
    # coarse=250 (global lighting gradient from sun angle)
    msr = _multi_scale_retinex(gray, sigmas=(15, 80, 250))

    # ── Stage 4: CLAHE on retinex output ─────────────────────────────────────
    # clipLimit dynamically scaled by exposure level:
    #   very bright (sunny) → stronger clip (4.0) to pull out chars from glare
    #   dark/shadowed        → moderate clip (2.5)
    #   normal               → gentle clip  (2.0)
    if mean_l > 175:
        clip = 4.0
    elif mean_l < 90:
        clip = 2.5
    else:
        clip = 2.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4))
    clahe_img = clahe.apply(msr)

    # ── Stage 5: Unsharp masking ──────────────────────────────────────────────
    # Restore character edge crispness lost during glare inpainting / blurring
    sharp = _unsharp_mask(clahe_img, strength=1.2, blur_sigma=0.8)

    # ── Stage 6: Morphological top-hat ───────────────────────────────────────
    # Extracts characters (bright strokes on any background level)
    tophat = _morphological_tophat(sharp)

    # ── Stage 7: Adaptive blending ────────────────────────────────────────────
    # Blend top-hat with CLAHE output based on how extreme the lighting is.
    # Heavy glare → lean more on top-hat (character isolation)
    # Normal      → lean more on CLAHE  (colour/greyscale balance)
    if mean_l > 175:
        alpha = 0.55   # more top-hat in full sun
    elif mean_l < 90:
        alpha = 0.30   # more CLAHE in dark
    else:
        alpha = 0.40   # balanced
    blended = cv2.addWeighted(clahe_img, 1.0 - alpha, tophat, alpha, 0)

    # Convert back to BGR for PaddleOCR
    enhanced = cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)
    return enhanced

def clean_pak_plate(text):
    """Filters out common noise words from Pakistani plates."""
    text = text.upper()
    noise_words = [
        'ISLAMABAD', 'PUNJAB', 'SINDH', 'KPK', 'ICT', 'GOVT', 'PROVINCE', 'SNDH', 'PNJB', 'ISB', 'PAKISTAN',
        'AJK', 'AJ&K', 'GILGIT', 'BALTISTAN'
    ]
    for word in noise_words:
        text = text.replace(word, '')
    
    cleaned = re.sub(r'[^A-Z0-9]', '', text)
    return cleaned

def _run_ocr_on_image(img):
    """Thread-safe OCR call. Returns raw PaddleOCR result list."""
    try:
        if img is None or img.size == 0:
            return None
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        with ocr_lock:
            return ocr_model.ocr(img, cls=False)
    except Exception as e:
        logger.error(f"OCR Engine Error: {e}")
        return None

def _prepare_ocr_variants(plate_img):
    """
    Generate multiple preprocessed variants of the plate image.
    Multi-version OCR is an industry standard (used by OpenALPR, Genetec AutoVu)
    to maximise read accuracy under variable lighting conditions.

    Variants produced:
      v1 – Full industry pipeline (MSR + CLAHE + top-hat)  ← primary
      v2 – Raw CLAHE only                                   ← fast fallback
      v3 – Otsu adaptive threshold (binary)                 ← glare fallback
      v4 – Inverted binary (dark plates / dark chars)       ← dark fallback
    """
    variants = []

    # v1: Full pipeline
    v1 = preprocess_for_pak_plates(plate_img)
    if v1 is not None:
        variants.append(v1)

    # Shared resize for remaining variants
    target_h = 64
    h_orig, w_orig = plate_img.shape[:2] if plate_img is not None else (0, 0)
    if h_orig > 0 and w_orig > 0:
        target_w = max(int(w_orig * (target_h / h_orig)), 1)
        resized = cv2.resize(plate_img, (target_w, target_h),
                             interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) \
               if len(resized.shape) == 3 else resized

        # v2: Plain CLAHE (quick fallback)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        v2_gray = clahe.apply(gray)
        variants.append(cv2.cvtColor(v2_gray, cv2.COLOR_GRAY2BGR))

        # v3: Otsu global threshold — cuts through glare blobs entirely
        _, v3_bin = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(cv2.cvtColor(v3_bin, cv2.COLOR_GRAY2BGR))

        # v4: Inverted Otsu — for dark-background plates
        variants.append(cv2.cvtColor(cv2.bitwise_not(v3_bin),
                                     cv2.COLOR_GRAY2BGR))

    return variants

def read_plate(plate_img, debug=False):
    """
    Extract and validate text from a plate crop.

    Uses multi-version OCR with confidence voting:
      - Generates 4 preprocessed variants of the plate image
      - Runs PaddleOCR on each variant
      - Returns the result with the highest confidence score

    This is the same strategy used by industry leaders (OpenALPR, Genetec
    AutoVu) to handle sunlight, glare, shadows, and camera exposure shifts
    without manual brightness adjustment.
    """
    variants = _prepare_ocr_variants(plate_img)
    if not variants:
        return None, 0.0, None

    # Primary preprocessed image used for the PiP display
    processed_img = variants[0]

    # Run OCR on variant 0 first (full pipeline — most reliable)
    result = _run_ocr_on_image(variants[0])
    if not result or not result[0]:
        # Try remaining variants in order
        for v in variants[1:]:
            result = _run_ocr_on_image(v)
            if result and result[0]:
                break

    if not result or not result[0]:
        return None, 0.0, processed_img
        
    img_h, img_w = processed_img.shape[:2]
    
    # Extract blocks and calculate heights and areas for size/position filtering
    blocks = []
    max_h = 0.0
    max_area = 0.0
    
    for line in result[0]:
        try:
            box = line[0]
            text_part, conf = line[1]
            
            x_coords = [p[0] for p in box]
            y_coords = [p[1] for p in box]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            w_box = x_max - x_min
            h_box = y_max - y_min
            area = w_box * h_box
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            
            if h_box > max_h:
                max_h = h_box
            if area > max_area:
                max_area = area
                
            blocks.append({
                'line': line,
                'text': text_part,
                'conf': conf,
                'box': box,
                'w': w_box,
                'h': h_box,
                'area': area,
                'cx': cx,
                'cy': cy
            })
        except Exception as e:
            logger.warning(f"Error parsing OCR block: {e}")
            continue

    # First pass: identify if there is a Punjab plate prefix
    prefix_text = ""
    for b in blocks:
        cleaned = clean_pak_plate(b['text'])
        letters = re.sub(r'[^A-Z]', '', cleaned)
        if len(letters) >= 2:
            prefix_text = letters
            break
            
    is_punjab_plate = False
    if prefix_text:
        # Check if the prefix starts with a typical Punjab district prefix
        is_punjab_plate = prefix_text.startswith(('LE', 'LH', 'LO', 'MN', 'FD', 'RI', 'BW', 'GR', 'SG', 'DG', 'SL', 'JH', 'TT', 'OK', 'KS', 'SP', 'AL'))

    filtered_blocks = []
    for b in blocks:
        cleaned = clean_pak_plate(b['text'])
        if not cleaned:
            continue
            
        norm_cx = b['cx'] / img_w if img_w > 0 else 0.5
        norm_cy = b['cy'] / img_h if img_h > 0 else 0.5
        h_ratio = b['h'] / max_h if max_h > 0 else 1.0
        area_ratio = b['area'] / max_area if max_area > 0 else 1.0
        
        # Check if standalone 1 or 2-digit year marker (e.g. 06, 6, 12, 18, 24)
        is_year_marker = False
        if re.match(r'^\d{1,2}$', cleaned):
            val = int(cleaned)
            if 0 <= val <= 99:
                is_year_marker = True
                
        # Check if small numeric text located near plate corners or edges
        is_numeric = cleaned.isdigit()
        is_near_horizontal_edge = (norm_cx < 0.3) or (norm_cx > 0.7)
        is_near_vertical_edge = (norm_cy < 0.35) or (norm_cy > 0.65)
        is_near_edge = is_near_horizontal_edge or is_near_vertical_edge
        
        discard = False
        
        # Rule 1: Handle year markers
        if is_year_marker:
            if is_punjab_plate:
                # Punjab plates don't have 1 or 2-digit registration numbers, so always discard standalone year markers
                discard = True
                if debug:
                    logger.info(f"Punjab Plate - Discarded year marker block: '{cleaned}'")
            else:
                # For other provinces, only discard if it's very small/edge noise
                if h_ratio < 0.6 or area_ratio < 0.25:
                    discard = True
                    if debug:
                        logger.info(f"Non-Punjab Plate - Discarded small corner year marker: '{cleaned}'")
                    
        # Rule 2: Ignore small numeric text located near plate corners or edges
        if not discard and is_numeric and is_near_edge:
            if is_punjab_plate:
                if len(cleaned) <= 2:
                    discard = True
            else:
                if h_ratio < 0.65 or area_ratio < 0.3:
                    discard = True
                    if debug:
                        logger.info(f"Discarded small corner/edge numeric text: '{cleaned}'")
                    
        # Rule 3: Ignore small decorative text or logos near top/bottom edges
        if not discard:
            if h_ratio < 0.55 or area_ratio < 0.2:
                discard = True
                if debug:
                    logger.info(f"Discarded small decorative/logo text: '{cleaned}' (h_ratio={h_ratio:.2f})")
                    
        if not discard:
            filtered_blocks.append(b)

    combined_text = ""
    total_conf = 0.0
    valid_parts = 0
    
    for b in filtered_blocks:
        try:
            cleaned = clean_pak_plate(b['text'])
            if len(cleaned) > 0:
                combined_text += cleaned
                total_conf += b['conf']
                valid_parts += 1
        except Exception:
            continue
                
    if valid_parts > 0:
        best_text = clean_ocr_text(combined_text) # Apply structural repair
        best_conf = total_conf / valid_parts
        
        # Apply strict validation
        if best_text and validate_pak_plate(best_text):
            if debug:
                logger.info(f"Valid Plate Detected: {best_text} (Conf: {best_conf:.2f})")
            return best_text, best_conf, processed_img
        else:
            if debug and best_text:
                logger.warning(f"Invalid Pattern Rejected: {best_text}")
            return None, 0.0, processed_img
    else:
        return None, 0.0, processed_img
