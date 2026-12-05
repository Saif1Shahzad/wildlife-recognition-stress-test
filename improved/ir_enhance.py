"""Automatic night/IR and low-light detection with CLAHE crop enhancement."""


def is_ir_or_low_light(bgr_image, sat_threshold=15.0, val_threshold=55.0):
    """Detect infrared monochrome or severely underexposed frames in HSV space."""
    import cv2

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    mean_val = float(hsv[:, :, 2].mean())
    return mean_sat < sat_threshold or mean_val < val_threshold


def enhance_ir_crop(bgr_crop, clip_limit=2.5, tile_grid=(8, 8)):
    """Apply luminance-channel CLAHE while preserving color balance on non-IR low-light crops."""
    import cv2

    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def maybe_enhance_crop(bgr_crop, sat_threshold=15.0, val_threshold=55.0,
                       clip_limit=2.5, tile_grid=(8, 8)):
    """Apply CLAHE only when the crop/frame exhibits IR or low-light characteristics."""
    if is_ir_or_low_light(bgr_crop, sat_threshold=sat_threshold, val_threshold=val_threshold):
        return enhance_ir_crop(bgr_crop, clip_limit=clip_limit, tile_grid=tile_grid), True
    return bgr_crop, False
