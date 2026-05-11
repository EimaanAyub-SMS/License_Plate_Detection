import config
import cv2
import numpy as np
import os
import re
import paddle # type: ignore
from paddleocr import PaddleOCR
from logger_config import logger

# Global OCR instance
ocr_model = None

def init_ocr(det_model_dir=None, rec_model_dir=None, cls_model_dir=None):
    """Initialize or re-initialize the PaddleOCR engine with optional custom models."""
    global ocr_model
    logger.info(f"Initializing PaddleOCR (Custom: {rec_model_dir is not None})...")
    ocr_model = PaddleOCR(
        lang='en', 
        use_angle_cls=False, 
        show_log=False,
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
    match = re.match(r'^([A-Z0-9]{2,3})(\d{3,4})$', text)
    if match:
        prefix, digits = match.groups()
        # Apply correction only to prefix characters
        fixed_prefix = ''.join(OCR_CORRECTION_MAP.get(c, c) for c in prefix)
        return fixed_prefix + digits
    return text

def clean_ocr_text(text: str) -> str:
    """Advanced cleanup to repair prefix hallucinations and strip trailing noise."""
    text = text.strip().upper()
    text = re.sub(r'[^A-Z0-9]', '', text)  # remove special chars
    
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
    
    # 5. Character Substitution (D -> L, etc.) - Problem 1
    text = fix_prefix(text)
    logger.debug(f"After fix_prefix: {text}")

    # 6. Trailing Noise Fix
    # Pakistani plates end in digits — strip trailing letters
    text = re.sub(r'([A-Z]{2,3}\d{3,4})[A-Z]+$', r'\1', text)
    
    return text

def validate_pak_plate(text):
    """
    Strict validation for Pakistani number plate formats.
    Returns True if matches any standard regional pattern.
    """
    if not text or len(text) < 5:
        return False

    # Problem 3: Reject truncated 3-letter plates with only 2 digits
    if re.match(r'^[A-Z]{3}\d{2}$', text):
        return False

    # 1. Islamabad/Federal (e.g., ABC1234 or AB123)
    isb_pattern = r'^[A-Z]{2,3}\d{3,4}$'
    
    # 2. Punjab/Sindh/KPK (e.g., LE121234, LED1234)
    regional_pattern = r'^[A-Z]{1,3}\d{1,5}$'
    
    # 3. New Punjab Style (e.g., AAA1234)
    new_style = r'^[A-Z]{3}\d{4}$'

    if re.match(isb_pattern, text) or re.match(regional_pattern, text) or re.match(new_style, text):
        return True
    return False

def calculate_sharpness(img):
    """Return Laplacian variance (higher = sharper)."""
    if img is None or img.size == 0: return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def preprocess_for_pak_plates(plate_img):
    """Gentle enhancement for shadowed parking lot plates."""
    if plate_img is None or plate_img.size == 0: return None
    
    target_h = 64
    h_orig, w_orig = plate_img.shape[:2]
    target_w = int(w_orig * (target_h / h_orig))
    resized = cv2.resize(plate_img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    
    return enhanced

def clean_pak_plate(text):
    """Filters out common noise words from Pakistani plates."""
    text = text.upper()
    noise_words = ['ISLAMABAD', 'PUNJAB', 'SINDH', 'KPK', 'ICT', 'GOVT', 'PROVINCE', 'SNDH', 'PNJB', 'ISB', 'PAKISTAN']
    for word in noise_words:
        text = text.replace(word, '')
    
    cleaned = re.sub(r'[^A-Z0-9]', '', text)
    return cleaned

def read_plate(plate_img, debug=False):
    """Extract and validate text from a plate crop."""
    processed_img = preprocess_for_pak_plates(plate_img)
    if processed_img is None:
        return None, 0.0, None
    
    if len(processed_img.shape) == 2:
        processed_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR)

    # The preprocessing step already handles CLAHE enhancement.
    # Pass the result directly to the OCR engine.
    ocr_input = processed_img

    try:
        result = ocr_model.ocr(ocr_input, cls=False)
    except Exception as e:
        logger.error(f"OCR Engine Error: {e}")
        return None, 0.0, processed_img
    
    if not result or not result[0]:
        return None, 0.0, processed_img
    
    combined_text = ""
    total_conf = 0.0
    valid_parts = 0
    
    for line in result[0]:
        try:
            text_part, conf = line[1]
            cleaned = clean_pak_plate(text_part)
            
            if len(cleaned) > 0:
                combined_text += cleaned
                total_conf += conf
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
