"""
TTC-GTSMC Obstacle-Avoidance Controller
with Multi-Cue Otsu Segmentation for improved detection and steering.

Otsu pipeline  (new in this version)
──────────────────────────────────────
Three complementary cues are combined into a single saliency map before
Otsu thresholding is applied:

  Cue 1 – Optical-flow magnitude heatmap
    High-magnitude flow indicates something moving relative to the road
    (i.e. a static obstacle growing in the camera frame).

  Cue 2 – Laplacian-of-Gaussian local contrast
    Obstacles have sharp edges / texture boundaries against the relatively
    uniform road surface.  LoG responds strongly to those boundaries.

  Cue 3 – Inter-frame absolute difference
    Any pixel that changed between the previous and current ROI is moving
    (or is adjacent to something moving).  Combined with cue 1 this
    greatly reduces false positives on the road texture.

Each cue is independently normalized to [0,1] then blended with fixed
weights (0.50 / 0.30 / 0.20).  A single Otsu threshold is applied to the
combined map, followed by morphological close + open to remove noise and
fill holes.  Contours are extracted, filtered by minimum area, and used to
compute:

  • centroid_x  — pixel x of the largest contour's centroid
  • lateral_bias — (right_mass − left_mass) / total_mass  ∈ [−1, +1]
      +1 means the obstacle is entirely in the right half → steer LEFT
      −1 means the obstacle is entirely in the left  half → steer RIGHT
  • coverage  — fraction of the ROI covered; replaces the old obs_density

These outputs upgrade three existing decisions:

  resolve_evasion_sign()
    Otsu lateral_bias is inserted at priority-2 (after physical offset,
    before FOE), making direction choice much more robust for partially-
    visible or asymmetric obstacles.

  choose_dead_center_sign()
    Otsu centroid_x displacement is inserted at priority-2 (after the
    tiny physical bias, before FOE), which is the highest-quality signal
    available when the obstacle is nearly dead-ahead and the physical
    lateral distance is close to zero.

  vision_clear test
    obs_density (noisy) is replaced by otsu_seg.coverage (stable).
"""

import cv2
import numpy as np
import pybullet as p
import time
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from simulation_setup import setup_simulation
from Subtask1 import optical_flow

# ═══════════════════════════════════════════════════════════════════════════
#  TUNING CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
CAM_W, CAM_H     = 320, 180
ROI_TOP, ROI_BOT = 60, 140
ROI_H            = ROI_BOT - ROI_TOP
VISION_INTERVAL  = 2

# Speed
V_TARGET = 10.0
V_MIN    =  8.0

# TTC
TTC_EMERGENCY = 0.6
TTC_WARN      = 1.4
TTC_CLEAR     = 2.8

OBSTACLE_DETECT_M = 18.0

# Forward-cone half-angles (degrees)
CONE_HALF_NORMAL    = 32
CONE_HALF_EMERGENCY = 48

# GTSMC
C_R           = 10.0
U_0_NORMAL    =  5.0
U_0_EMERGENCY = 16.0
EPSILON       =  0.22

# Centering
CENTER_STRENGTH_CLEAR = 0.50
CENTER_STRENGTH_DODGE = 1.00
CENTER_DAMP           = 0.35
CENTER_SUPPRESS_STEER = 0.15
CENTER_SUPPRESS_SCALE = 0.20

# Wall repulsion
XI_SOFT          = 15000.0
XI_HARD          = 40000.0
WALL_SOFT_THR    = 80
WALL_HARD_THR    = 30
SAFE_MARGIN      = 5.0
DODGE_WALL_SCALE = 0.25

DODGE_STEER_THRESHOLD  = 0.22
POST_DODGE_HOLD_FRAMES = 50
REVERSE_FRAMES         = 55

# Urgency suppression thresholds
CENTERING_DISABLE_URG = 0.0
DRIFT_SUPPRESS_URG    = 0.20
MIN_EVASION_FORCE     = 8.0

# ───────────────────────────────────────────────────────────────────────────
#  OTSU SEGMENTATION CONSTANTS
# ───────────────────────────────────────────────────────────────────────────
# Saliency-map cue weights (must sum to 1.0)
OTSU_W_FLOW     = 0.50   # optical-flow magnitude heatmap
OTSU_W_CONTRAST = 0.30   # Laplacian-of-Gaussian local contrast
OTSU_W_DIFF     = 0.20   # inter-frame absolute difference

# Minimum blob area (pixels) — blobs smaller than this are noise
OTSU_MIN_AREA   = 60

# How far from centre the Otsu centroid must be to override evasion sign
OTSU_CENTROID_BIAS_THR = 10.0   # pixels

# Lateral-bias threshold used in resolve_evasion_sign
OTSU_LAT_BIAS_THR      = 0.15   # fraction of total obstacle mass

# Fraction of ROI coverage above which the road is considered NOT clear
OTSU_COVERAGE_THR      = 0.04

# Steering-force scale for the Otsu lateral-bias contribution
# (added to F_evasion as a bias term proportional to urgency)
OTSU_STEERING_SCALE    = 35.0

# ═══════════════════════════════════════════════════════════════════════════
#  DEAD-CENTER DETECTION CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
DEAD_CENTER_LATERAL_THR     = 0.40
DEAD_CENTER_URGENCY_THR     = 0.35
DEAD_CENTER_STEER_THR       = 0.18
DEAD_CENTER_HOLD_MIN_FRAMES = 35
DEAD_CENTER_FORCE_BOOST     = 2.80
DEAD_CENTER_NUDGE           = 22.0
DEAD_CENTER_RELEASE_RATIO   = 2.50


# ═══════════════════════════════════════════════════════════════════════════
#  DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class OtsuSegResult:
    """
    Rich per-frame output from the multi-cue Otsu obstacle segmentation.

    Attributes
    ----------
    mask        : uint8 binary mask (ROI_H × CAM_W), 255 = obstacle
    saliency    : float32 combined saliency map before thresholding
    centroid_x  : pixel x of the primary (largest) obstacle blob,
                  or CAM_W/2 when no obstacle is detected
    centroid_y  : pixel y of the primary blob
    left_mass   : total white pixels in the LEFT  half of the mask
    right_mass  : total white pixels in the RIGHT half of the mask
    lateral_bias: (right_mass − left_mass) / (left_mass + right_mass + 1)
                  range [−1, +1]; positive → obstacle heavier on right
    coverage    : fraction of ROI pixels marked as obstacle
    has_obstacle: True when coverage ≥ OTSU_COVERAGE_THR
    contours    : list of OpenCV contours (for visualisation)
    largest_bbox: (x, y, w, h) of the largest contour bounding box,
                  or None when no valid contour found
    """
    mask:         np.ndarray
    saliency:     np.ndarray
    centroid_x:   float
    centroid_y:   float
    left_mass:    float
    right_mass:   float
    lateral_bias: float
    coverage:     float
    has_obstacle: bool
    contours:     list
    largest_bbox: Optional[Tuple[int, int, int, int]]


@dataclass
class DeadCenterState:
    """Tracks the dead-center commitment across frames."""
    active:        bool  = False
    commit_sign:   float = 0.0
    hold_frames:   int   = 0
    trigger_count: int   = 0
    first_frame:   bool  = False


# ═══════════════════════════════════════════════════════════════════════════
#  MULTI-CUE OTSU SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

def otsu_segment_obstacles(
        roi_gray:      np.ndarray,
        prev_roi_gray: np.ndarray,
        good_new:      np.ndarray,
        good_old:      np.ndarray,
        cam_w:         int,
        roi_h:         int) -> OtsuSegResult:
    """
    Build a fused saliency map from three cues, apply Otsu threshold,
    clean up with morphology, and extract obstacle geometry.

    Parameters
    ----------
    roi_gray      : current  ROI frame  (uint8 grayscale, roi_h × cam_w)
    prev_roi_gray : previous ROI frame  (uint8 grayscale, roi_h × cam_w)
    good_new      : tracked feature positions in current frame  (N×2 float32)
    good_old      : tracked feature positions in previous frame (N×2 float32)
    cam_w, roi_h  : ROI dimensions

    Returns
    -------
    OtsuSegResult
    """
    # ── CUE 1: optical-flow magnitude heatmap ─────────────────────────────
    flow_map = np.zeros((roi_h, cam_w), dtype=np.float32)
    if len(good_new) > 0 and len(good_old) > 0:
        for new_pt, old_pt in zip(good_new, good_old):
            ix  = int(np.clip(new_pt[0], 0, cam_w - 1))
            iy  = int(np.clip(new_pt[1], 0, roi_h - 1))
            mag = float(np.hypot(new_pt[0] - old_pt[0],
                                 new_pt[1] - old_pt[1]))
            if mag > 1.0:           # ignore sub-pixel jitter
                cv2.circle(flow_map, (ix, iy), 12, mag, -1)
    flow_max = flow_map.max()
    cue_flow = flow_map / (flow_max + 1e-6)

    # ── CUE 2: Laplacian-of-Gaussian local contrast ───────────────────────
    # Blur first to suppress road texture noise, then Laplacian for edges
    blurred   = cv2.GaussianBlur(roi_gray, (5, 5), 1.2)
    lap       = cv2.Laplacian(blurred.astype(np.float32), cv2.CV_32F, ksize=3)
    lap_abs   = np.abs(lap)
    lap_max   = lap_abs.max()
    cue_contrast = lap_abs / (lap_max + 1e-6)

    # ── CUE 3: inter-frame absolute difference ────────────────────────────
    diff      = cv2.absdiff(prev_roi_gray, roi_gray).astype(np.float32)
    diff_max  = diff.max()
    cue_diff  = diff / (diff_max + 1e-6)

    # ── FUSE cues with fixed weights ──────────────────────────────────────
    saliency = (OTSU_W_FLOW     * cue_flow
              + OTSU_W_CONTRAST * cue_contrast
              + OTSU_W_DIFF     * cue_diff)

    # Mild smoothing to connect nearby blobs before thresholding
    saliency = cv2.GaussianBlur(saliency, (7, 7), 1.5)

    # ── OTSU threshold on 8-bit saliency ──────────────────────────────────
    sal_u8 = (saliency * 255.0).clip(0, 255).astype(np.uint8)
    _, mask = cv2.threshold(sal_u8, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── Morphological cleanup ─────────────────────────────────────────────
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)   # fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)   # remove tiny speckles

    # ── Contour extraction + filtering ────────────────────────────────────
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in cnts if cv2.contourArea(c) >= OTSU_MIN_AREA]

    # ── Geometry from valid contours ──────────────────────────────────────
    centroid_x   = float(cam_w) / 2.0
    centroid_y   = float(roi_h) / 2.0
    largest_bbox = None

    if valid_cnts:
        # Use the largest contour as the primary obstacle
        primary = max(valid_cnts, key=cv2.contourArea)
        M = cv2.moments(primary)
        if M["m00"] > 0:
            centroid_x = M["m10"] / M["m00"]
            centroid_y = M["m01"] / M["m00"]
        x, y, w, h = cv2.boundingRect(primary)
        largest_bbox = (x, y, w, h)

    # ── Left / right mass split ───────────────────────────────────────────
    mid         = cam_w // 2
    left_mass   = float(np.count_nonzero(mask[:, :mid]))
    right_mass  = float(np.count_nonzero(mask[:, mid:]))
    total_mass  = left_mass + right_mass + 1.0
    lateral_bias = (right_mass - left_mass) / total_mass   # [−1, +1]

    # ── Coverage ──────────────────────────────────────────────────────────
    coverage     = float(np.count_nonzero(mask)) / float(roi_h * cam_w)
    has_obstacle = coverage >= OTSU_COVERAGE_THR

    return OtsuSegResult(
        mask         = mask,
        saliency     = saliency,
        centroid_x   = centroid_x,
        centroid_y   = centroid_y,
        left_mass    = left_mass,
        right_mass   = right_mass,
        lateral_bias = lateral_bias,
        coverage     = coverage,
        has_obstacle = has_obstacle,
        contours     = valid_cnts,
        largest_bbox = largest_bbox,
    )


def draw_otsu_overlay(vis_img: np.ndarray,
                      seg: OtsuSegResult,
                      cam_w: int,
                      roi_h: int,
                      alpha: float = 0.28) -> None:
    """
    Render the Otsu mask and derived geometry onto vis_img in-place.

    Drawn elements:
      • Semi-transparent blue tint over obstacle pixels
      • Green bounding box around the largest contour
      • Yellow cross-hair at the obstacle centroid
      • Lateral-bias bar at the top of the ROI (green = clear, red = blocked)
    """
    if not seg.has_obstacle:
        return

    # Semi-transparent mask overlay (blue channel)
    mask_col          = np.zeros_like(vis_img)
    mask_col[:, :, 0] = seg.mask          # blue
    cv2.addWeighted(mask_col, alpha, vis_img, 1.0, 0, vis_img)

    # Contour outlines (all valid blobs, dim cyan)
    for cnt in seg.contours:
        cv2.drawContours(vis_img, [cnt], -1, (200, 200, 0), 1)

    # Primary bounding box (bright green)
    if seg.largest_bbox is not None:
        x, y, w, h = seg.largest_bbox
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 80), 1)

    # Centroid marker (yellow cross)
    cx, cy = int(seg.centroid_x), int(seg.centroid_y)
    cv2.drawMarker(vis_img, (cx, cy), (0, 255, 255),
                   cv2.MARKER_CROSS, 10, 1)
    cv2.putText(vis_img, "OBS",
                (cx + 5, cy - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 255, 255), 1)

    # Lateral bias bar (top 4 px of ROI)
    # bar fills from centre; red on the heavier side
    bar_half = int(abs(seg.lateral_bias) * cam_w // 2)
    bar_mid  = cam_w // 2
    bar_col  = (0, 0, 220) if seg.has_obstacle else (0, 180, 0)
    if seg.lateral_bias >= 0:                            # heavier on right
        cv2.rectangle(vis_img, (bar_mid, 0),
                      (min(bar_mid + bar_half, cam_w - 1), 3), bar_col, -1)
    else:                                                # heavier on left
        cv2.rectangle(vis_img, (max(bar_mid - bar_half, 0), 0),
                      (bar_mid, 3), bar_col, -1)


# ═══════════════════════════════════════════════════════════════════════════
#  FOCUS OF EXPANSION
# ═══════════════════════════════════════════════════════════════════════════
def calculate_foe(good_new, good_old):
    if len(good_new) < 2:
        return None
    dx  = good_new[:, 0] - good_old[:, 0]
    dy  = good_new[:, 1] - good_old[:, 1]
    mag = np.hypot(dx, dy)
    valid = mag > 0.5
    if valid.sum() < 2:
        return None

    pts_x, pts_y = good_new[valid, 0], good_new[valid, 1]
    alpha        = np.arctan2(dy[valid], dx[valid])
    em, cs       = 60, 5

    X_c = np.arange(em, CAM_W - em, cs)
    Y_c = np.arange(0, ROI_H, cs)
    XX_c, YY_c = np.meshgrid(X_c, Y_c)
    Xf, Yf     = XX_c.flatten(), YY_c.flatten()

    ad = (np.arctan2(pts_y[:, None] - Yf[None],
                     pts_x[:, None] - Xf[None])
          - alpha[:, None] + np.pi) % (2 * np.pi) - np.pi
    idx = np.argmin(np.sum(ad**2, axis=0))
    bx, by = Xf[idx], Yf[idx]

    fr  = cs
    X_f = np.arange(max(em, bx - fr), min(CAM_W - em, bx + fr + 1))
    Y_f = np.arange(max(0, by - fr),  min(ROI_H,      by + fr + 1))
    XX_f, YY_f = np.meshgrid(X_f, Y_f)
    Xf2, Yf2   = XX_f.flatten(), YY_f.flatten()

    ad2 = (np.arctan2(pts_y[:, None] - Yf2[None],
                      pts_x[:, None] - Xf2[None])
           - alpha[:, None] + np.pi) % (2 * np.pi) - np.pi
    idx2 = np.argmin(np.sum(ad2**2, axis=0))
    return float(Xf2[idx2]), float(Yf2[idx2])


# ═══════════════════════════════════════════════════════════════════════════
#  OBSTACLE DETECTION — Paper Eq.(4-6)
# ═══════════════════════════════════════════════════════════════════════════
def detect_obstacles_paper(good_new, good_old, roi_shape, cam_w):
    roi_h, roi_w = roi_shape
    flow_mag     = np.zeros((roi_h, roi_w), dtype=np.float32)

    for new, old in zip(good_new, good_old):
        ix  = int(np.clip(new[0], 0, roi_w - 1))
        iy  = int(np.clip(new[1], 0, roi_h - 1))
        mag = float(np.hypot(new[0] - old[0], new[1] - old[1]))
        if mag > 13.5:
            cv2.circle(flow_mag, (ix, iy), 15, mag, -1)

    norm = cv2.normalize(flow_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, O = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    sigma  = cam_w / 12.0
    G_star = cv2.GaussianBlur(O.astype(np.float32), (0, 0),
                               sigmaX=sigma, sigmaY=sigma)
    gx = cv2.Sobel(G_star, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(G_star, cv2.CV_32F, 0, 1, ksize=3)

    sy0, sy1 = int(roi_h * 0.10), int(roi_h)
    sx0, sx1 = 0, roi_w

    gx_roi = gx[sy0:sy1, sx0:sx1]
    if gx_roi.size > 0:
        rw        = np.linspace(1.0, 10.0, gx_roi.shape[0])
        obs_force = float(np.mean(np.average(gx_roi, axis=0, weights=rw))) * 1200.0
    else:
        obs_force = 0.0

    fm      = O[sy0:sy1, sx0:sx1]
    density = float(np.sum(fm > 0)) / max(fm.size, 1)
    return O, G_star, gx, gy, obs_force, density


# ═══════════════════════════════════════════════════════════════════════════
#  FORWARD-CONE PROXIMITY SCAN
# ═══════════════════════════════════════════════════════════════════════════
def obstacle_within_range(car_id, car_orn, car_pos_arr,
                          detect_m=OBSTACLE_DETECT_M, urgency=0.0):
    rot   = np.array(p.getMatrixFromQuaternion(car_orn)).reshape(3, 3)
    fwd   = rot[:, 0]
    right = rot[:, 1]

    half_angle = np.radians(
        CONE_HALF_NORMAL + urgency * (CONE_HALF_EMERGENCY - CONE_HALF_NORMAL))
    cos_half   = np.cos(half_angle)

    min_fwd_dist = float('inf')
    obs_lateral  = 0.0

    for i in range(p.getNumBodies()):
        bid = p.getBodyUniqueId(i)
        if bid == car_id:
            continue
        pts = p.getClosestPoints(bodyA=car_id, bodyB=bid,
                                  distance=detect_m + 1.0)
        if not pts:
            continue
        for pt in pts:
            vec       = np.array(pt[7]) - car_pos_arr
            vec_norm  = np.linalg.norm(vec)
            if vec_norm < 0.05:
                continue
            cos_angle = float(np.dot(vec / vec_norm, fwd))
            if cos_angle < cos_half:
                continue
            fwd_proj = float(np.dot(vec, fwd))
            if fwd_proj < 0.5:
                continue
            d = float(pt[8])
            if d < min_fwd_dist:
                min_fwd_dist = d
                obs_lateral  = float(np.dot(vec, right))

    is_near = min_fwd_dist < detect_m
    return is_near, min_fwd_dist, obs_lateral


# ═══════════════════════════════════════════════════════════════════════════
#  TTC
# ═══════════════════════════════════════════════════════════════════════════
def compute_ttc(fwd_dist_m, speed_ms):
    if fwd_dist_m >= OBSTACLE_DETECT_M or speed_ms < 0.3:
        return TTC_CLEAR + 1.0
    return min(max(fwd_dist_m, 0.0) / speed_ms, TTC_CLEAR + 1.0)


def ttc_urgency(ttc):
    if ttc >= TTC_CLEAR:      return 0.0
    if ttc <= TTC_EMERGENCY:  return 1.0
    if ttc <= TTC_WARN:
        t = (TTC_WARN - ttc) / (TTC_WARN - TTC_EMERGENCY)
        return 0.5 * (1.0 - np.cos(np.pi * t))
    return (TTC_CLEAR - ttc) / (TTC_CLEAR - TTC_WARN)


# ═══════════════════════════════════════════════════════════════════════════
#  ROAD CENTERING — turn-suppressed
# ═══════════════════════════════════════════════════════════════════════════
def compute_centering_force(foe_x, cam_w, steer_angle, strength, damp):
    F = -strength * (foe_x - cam_w / 2.0) - damp * steer_angle
    turn_mag = abs(steer_angle)
    if turn_mag > CENTER_SUPPRESS_STEER:
        t  = min((turn_mag - CENTER_SUPPRESS_STEER) / 0.30, 1.0)
        F *= (1.0 - t * (1.0 - CENTER_SUPPRESS_SCALE))
    return float(F)


# ═══════════════════════════════════════════════════════════════════════════
#  WALL REPULSION — split soft / hard
# ═══════════════════════════════════════════════════════════════════════════
def compute_wall_forces(good_new, good_old, cam_w, roi_h,
                        is_curved, urgency, vis_img):
    total_drift  = 0.0
    total_weight = 0.001
    soft_rep     = 0.0
    hard_rep     = 0.0
    wall_thr     = 100 if is_curved else WALL_SOFT_THR

    for new, old in zip(good_new, good_old):
        dx   = new[0] - old[0]
        ew   = abs(new[0] - cam_w / 2) / (cam_w / 2)
        total_drift  += dx * ew
        total_weight += ew

        ld = new[0]
        rd = cam_w - new[0]

        if ld < WALL_HARD_THR:
            hard_rep += XI_HARD / ((ld + SAFE_MARGIN) ** 3)
            cv2.circle(vis_img, (int(new[0]), int(new[1])), 3, (0, 0, 255), -1)
        elif rd < WALL_HARD_THR:
            hard_rep -= XI_HARD / ((rd + SAFE_MARGIN) ** 3)
            cv2.circle(vis_img, (int(new[0]), int(new[1])), 3, (0, 0, 255), -1)
        elif ld < wall_thr:
            soft_rep += XI_SOFT / ((ld + SAFE_MARGIN) ** 3)
            cv2.circle(vis_img, (int(new[0]), int(new[1])), 2, (255, 0, 255), -1)
        elif rd < wall_thr:
            soft_rep -= XI_SOFT / ((rd + SAFE_MARGIN) ** 3)
            cv2.circle(vis_img, (int(new[0]), int(new[1])), 2, (255, 0, 255), -1)
        else:
            cv2.line(vis_img,
                     (int(new[0]), int(new[1])), (int(old[0]), int(old[1])),
                     (0, 200, 0), 1)

    return total_drift, total_weight, soft_rep, hard_rep


# ═══════════════════════════════════════════════════════════════════════════
#  RESOLVE EVASION DIRECTION
#
#  Priority (highest → lowest):
#   1. Physical lateral offset          (pybullet, ±0.15 m threshold)
#   2. Otsu lateral bias                (NEW — replaces weak FOE fallback)
#   3. FOE position offset
#   4. Persistent last-known direction
#   5. Default LEFT
# ═══════════════════════════════════════════════════════════════════════════
def resolve_evasion_sign(obs_lateral: float,
                         foe_x:       float,
                         cam_w:       int,
                         last_evasion_sign: float,
                         seg:         Optional[OtsuSegResult] = None) -> float:

    # 1. Physical offset (most reliable when clearly asymmetric)
    if abs(obs_lateral) > 0.15:
        return -float(np.sign(obs_lateral))

    # 2. Otsu lateral bias — heavier obstacle mass on one side
    if seg is not None and seg.has_obstacle:
        if abs(seg.lateral_bias) > OTSU_LAT_BIAS_THR:
            # lateral_bias > 0 → more on right → steer LEFT (−1)
            return -float(np.sign(seg.lateral_bias))

    # 3. FOE off-centre
    foe_offset = foe_x - cam_w / 2.0
    if abs(foe_offset) > 15:
        return -float(np.sign(foe_offset))

    # 4. Last known direction
    if last_evasion_sign != 0.0:
        return last_evasion_sign

    # 5. Default
    return -1.0


# ═══════════════════════════════════════════════════════════════════════════
#  DEAD-CENTER HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _wall_clearance_sides(good_new, cam_w):
    left_min  = cam_w
    right_min = cam_w
    for pt in good_new:
        x = float(pt[0])
        left_min  = min(left_min,  x)
        right_min = min(right_min, cam_w - x)
    return left_min, right_min


def choose_dead_center_sign(obs_lateral:       float,
                             foe_x:             float,
                             cam_w:             int,
                             good_new,
                             last_evasion_sign: float,
                             seg: Optional[OtsuSegResult] = None) -> float:
    """
    Pick the dodge direction when the obstacle is dead-ahead.

    Priority (highest → lowest):
      1. Physical lateral offset        (any detectable physical bias)
      2. Otsu centroid displacement     (NEW — most direct geometric cue)
      3. Otsu lateral mass bias         (NEW — robust even for large blobs)
      4. FOE offset
      5. Flow-based wall clearance
      6. Persistent last direction
      7. Default LEFT
    """
    # 1. Physical
    if abs(obs_lateral) > 0.05:
        return -float(np.sign(obs_lateral))

    # 2. Otsu centroid — obstacle centroid displaced from image centre
    if seg is not None and seg.has_obstacle:
        centroid_offset = seg.centroid_x - cam_w / 2.0
        if abs(centroid_offset) > OTSU_CENTROID_BIAS_THR:
            # centroid right of centre → steer LEFT
            return -float(np.sign(centroid_offset))

    # 3. Otsu lateral mass bias
    if seg is not None and seg.has_obstacle:
        if abs(seg.lateral_bias) > 0.10:
            return -float(np.sign(seg.lateral_bias))

    # 4. FOE
    foe_offset = foe_x - cam_w / 2.0
    if abs(foe_offset) > 8.0:
        return -float(np.sign(foe_offset))

    # 5. Wall clearance
    if good_new is not None and len(good_new) > 0:
        left_clear, right_clear = _wall_clearance_sides(good_new, cam_w)
        if right_clear - left_clear > 10:
            return  1.0
        if left_clear - right_clear > 10:
            return -1.0

    # 6. Last direction
    if last_evasion_sign != 0.0:
        return last_evasion_sign

    # 7. Default LEFT
    return -1.0


def update_dead_center(dc: DeadCenterState,
                       phys_near: bool,
                       obs_lateral: float,
                       urgency: float,
                       current_steering_angle: float,
                       foe_x: float,
                       cam_w: int,
                       good_new,
                       last_evasion_sign: float,
                       seg: Optional[OtsuSegResult] = None) -> DeadCenterState:
    dc.first_frame = False

    is_dead_center = (
        phys_near
        and abs(obs_lateral) < DEAD_CENTER_LATERAL_THR
        and urgency          > DEAD_CENTER_URGENCY_THR
        and abs(current_steering_angle) < DEAD_CENTER_STEER_THR
    )

    if dc.active:
        dc.hold_frames = max(0, dc.hold_frames - 1)

        obstacle_gone    = not phys_near
        drifted_sideways = (abs(obs_lateral)
                            > DEAD_CENTER_LATERAL_THR * DEAD_CENTER_RELEASE_RATIO)
        hold_expired     = dc.hold_frames == 0

        if hold_expired and (obstacle_gone or drifted_sideways):
            dc.active      = False
            dc.commit_sign = 0.0
            print(f"[DEAD-CENTER] Released  (lateral={obs_lateral:.2f} m, "
                  f"phys_near={phys_near})")

    elif is_dead_center:
        dc.active      = True
        dc.first_frame = True
        dc.hold_frames = DEAD_CENTER_HOLD_MIN_FRAMES
        dc.commit_sign = choose_dead_center_sign(
            obs_lateral, foe_x, cam_w, good_new, last_evasion_sign, seg)
        dc.trigger_count += 1
        print(f"[DEAD-CENTER] Activated #{dc.trigger_count}  "
              f"sign={'RIGHT' if dc.commit_sign > 0 else 'LEFT'}  "
              f"lat={obs_lateral:.3f} m  urg={urgency:.2f}  "
              f"otsu_bias={seg.lateral_bias:.2f if seg else 'N/A'}")

    return dc


# ═══════════════════════════════════════════════════════════════════════════
#  COMBINE LATERAL FORCES
# ═══════════════════════════════════════════════════════════════════════════
def combine_forces(road_force, F_evasion, F_center,
                   urgency, road_is_clear, phys_near, post_dodge_timer):
    if road_is_clear:
        return road_force + F_center

    if post_dodge_timer > 0 and not phys_near:
        return road_force + F_center * CENTER_SUPPRESS_SCALE

    return road_force + F_evasion


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    car_id, steer_joints, motor_joints = setup_simulation(gui=True)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    prev_roi_gray          = None
    p0                     = None
    step_count             = 0
    prev_psi_e             = 0.0
    current_steering_angle = 0.0
    current_speed          = V_TARGET
    last_time              = time.time()
    urgency                = 0.0

    state          = "DRIVE"
    recovery_timer = 0

    post_dodge_timer   = 0
    large_dodge_active = False
    last_evasion_sign  = 0.0

    dc = DeadCenterState()

    print("AI ACTIVE — multi-cue Otsu segmentation + dead-center overtake …")

    try:
        while True:
            step_count += 1
            pos, orn = p.getBasePositionAndOrientation(car_id)
            car_pos  = np.array(pos)
            euler    = p.getEulerFromQuaternion(orn)
            cam_yaw  = np.degrees(euler[2]) - 90
            p.resetDebugVisualizerCamera(0.8, cam_yaw, -15, pos)

            # ── REVERSE STATE ─────────────────────────────────────────────
            if state == "REVERSE":
                for sj in steer_joints:
                    p.setJointMotorControl2(car_id, sj, p.POSITION_CONTROL,
                                            targetPosition=current_steering_angle)
                for mj in motor_joints:
                    p.setJointMotorControl2(car_id, mj, p.VELOCITY_CONTROL,
                                            targetVelocity=-5.0, force=900)
                p.stepSimulation()
                recovery_timer -= 1
                if recovery_timer <= 0:
                    print("[RECOVERY] Done.")
                    state                  = "DRIVE"
                    current_steering_angle = 0.0
                    prev_roi_gray          = None
                    p0                     = None
                    last_evasion_sign      = 0.0
                    post_dodge_timer       = POST_DODGE_HOLD_FRAMES
                    dc                     = DeadCenterState()
                continue

            # ── DRIVE STATE ───────────────────────────────────────────────
            for sj in steer_joints:
                p.setJointMotorControl2(car_id, sj, p.POSITION_CONTROL,
                                        targetPosition=current_steering_angle)
            for mj in motor_joints:
                p.setJointMotorControl2(car_id, mj, p.VELOCITY_CONTROL,
                                        targetVelocity=current_speed, force=600)
            p.stepSimulation()

            # ── CRASH DETECTION ───────────────────────────────────────────
            for c in (p.getContactPoints(bodyA=car_id) or []):
                if c[6][2] > 0.06:
                    print(f"[CRASH] Step {step_count}! Reversing …")
                    state          = "REVERSE"
                    recovery_timer = REVERSE_FRAMES
                    current_steering_angle = (
                        -np.sign(current_steering_angle) * 0.15 or 0.15)
                    break

            if step_count % VISION_INTERVAL != 0:
                continue

            now       = time.time()
            dt        = max(now - last_time, 0.005)
            last_time = now

            # ── FORWARD-CONE PROXIMITY + TTC ──────────────────────────────
            phys_near, phys_dist, obs_lateral = obstacle_within_range(
                car_id, orn, car_pos,
                detect_m=OBSTACLE_DETECT_M, urgency=urgency)

            ttc     = compute_ttc(phys_dist, current_speed)
            urgency = ttc_urgency(ttc)

            # ── SPEED ─────────────────────────────────────────────────────
            target_speed  = V_TARGET - urgency * (V_TARGET - V_MIN)
            current_speed += 0.3 * (target_speed - current_speed)
            current_speed  = float(np.clip(current_speed, V_MIN, V_TARGET))

            # ── CAMERA ────────────────────────────────────────────────────
            rot_mat    = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
            cam_eye    = np.array(pos) + rot_mat.dot([0.5, 0, 0.3])
            cam_target = cam_eye + rot_mat.dot([1, 0, 0])
            view_mat   = p.computeViewMatrix(cam_eye, cam_target, [0, 0, 1])
            proj_mat   = p.computeProjectionMatrixFOV(60, CAM_W / CAM_H, 0.1, 10)
            img_data   = p.getCameraImage(CAM_W, CAM_H, view_mat, proj_mat,
                                          renderer=p.ER_TINY_RENDERER)
            rgba       = np.array(img_data[2], dtype=np.uint8).reshape(
                         (CAM_H, CAM_W, 4))
            frame_gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
            roi_gray   = frame_gray[ROI_TOP:ROI_BOT, :]

            F_lateral = 0.0
            u_0       = U_0_NORMAL + (U_0_EMERGENCY - U_0_NORMAL) * urgency

            if prev_roi_gray is not None:
                if p0 is None or len(p0) < 20 or step_count % 60 == 0:
                    p0 = cv2.goodFeaturesToTrack(
                        prev_roi_gray, mask=None, maxCorners=60,
                        qualityLevel=0.05, minDistance=5)

                vis_img = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)
                overlay = vis_img.copy()

                if p0 is not None:
                    p1, st   = optical_flow(prev_roi_gray, roi_gray, p0,
                                            window_size=7)
                    good_new = p1[st]
                    good_old = p0.reshape(-1, 2)[st]

                    # ── MULTI-CUE OTSU SEGMENTATION ────────────────────────
                    # Run every frame; cheap enough at 320×80.
                    seg = otsu_segment_obstacles(
                        roi_gray, prev_roi_gray,
                        good_new, good_old, CAM_W, ROI_H)

                    # ── FOE ───────────────────────────────────────────────
                    foe = calculate_foe(good_new, good_old)
                    foe_x    = CAM_W / 2.0
                    is_curved = False
                    if foe is not None:
                        foe_x = foe[0]
                        cv2.circle(vis_img, (int(foe_x), int(foe[1])),
                                   8, (0, 255, 0), 2)
                        cv2.putText(vis_img, "FOE",
                                    (int(foe_x) + 10, int(foe[1])),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, (0, 255, 0), 1)
                        is_curved = abs(foe_x - CAM_W / 2) > 20

                    # ── DEAD-CENTER STATE UPDATE ───────────────────────────
                    dc = update_dead_center(
                        dc, phys_near, obs_lateral, urgency,
                        current_steering_angle,
                        foe_x, CAM_W, good_new, last_evasion_sign, seg)

                    # ── WALL FORCES ────────────────────────────────────────
                    (total_drift, total_weight,
                     soft_rep, hard_rep) = compute_wall_forces(
                        good_new, good_old, CAM_W, ROI_H,
                        is_curved, urgency, vis_img)

                    drift_scale   = max(0.0, 1.0 - urgency / DRIFT_SUPPRESS_URG)
                    drift_contrib = -total_drift / total_weight * 0.15 * drift_scale

                    dodge_wall_scale = 1.0 - urgency * (1.0 - DODGE_WALL_SCALE)
                    road_force = (
                        drift_contrib
                        + 100.0 * soft_rep * dodge_wall_scale
                        + 100.0 * hard_rep
                    )

                    # ── PAPER Eq.(4-6) OBSTACLE DETECTION ─────────────────
                    (O, G_star, gx, gy,
                     obs_force_x, obs_density) = detect_obstacles_paper(
                        good_new, good_old,
                        roi_shape=(ROI_H, CAM_W), cam_w=CAM_W)

                    # ── EVASION SIGN ───────────────────────────────────────
                    if dc.active:
                        evasion_sign = dc.commit_sign
                    else:
                        evasion_sign = resolve_evasion_sign(
                            obs_lateral, foe_x, CAM_W,
                            last_evasion_sign, seg)

                    if phys_near and urgency > 0.1:
                        last_evasion_sign = evasion_sign
                    else:
                        last_evasion_sign = 0.0

                    # ── EVASION MAGNITUDE ──────────────────────────────────
                    obs_mag = abs(float(np.clip(obs_force_x, -100.0, 100.0)))
                    ev_mag  = max(obs_mag * urgency * 3.5,
                                  MIN_EVASION_FORCE * urgency)

                    opt_sign = np.sign(obs_force_x) if obs_mag > 1.0 else 0.0
                    if opt_sign != 0.0 and opt_sign == evasion_sign:
                        ev_mag *= 1.25

                    # Otsu lateral-bias contribution to evasion magnitude.
                    # When the obstacle sits asymmetrically, the bias adds a
                    # signed force that both reinforces the sign AND adds
                    # magnitude proportional to how asymmetric it is.
                    if seg.has_obstacle and phys_near:
                        otsu_force = (-seg.lateral_bias
                                      * OTSU_STEERING_SCALE
                                      * urgency)
                        # Only add if it agrees with the chosen sign
                        if np.sign(otsu_force) == evasion_sign or ev_mag < 1.0:
                            ev_mag += abs(otsu_force)

                    if dc.active:
                        ev_mag *= DEAD_CENTER_FORCE_BOOST
                        if dc.first_frame:
                            ev_mag += DEAD_CENTER_NUDGE

                    F_evasion = evasion_sign * ev_mag

                    # ── NEW: EXTREME CLOSE-PROXIMITY TURN FORCE ───────────────
                    # If the car is dangerously close (e.g., under 5 meters), 
                    # apply a sharp lateral boost to swing around the obstacle.
                    if phys_near and phys_dist < 5.0:
                        # The force scales up inversely as distance shrinks.
                        # (The max(..., 0.5) prevents division-by-zero explosions)
                        close_turn_force = 1000.0 / max(phys_dist, 0.5) 
                        F_evasion += evasion_sign * close_turn_force
                    # ──────────────────────────────────────────────────────────

                    # ── CENTERING ──────────────────────────────────────────
                    # Use Otsu coverage instead of obs_density — more stable

                    # ── CENTERING ──────────────────────────────────────────
                    # Use Otsu coverage instead of obs_density — more stable
                    vision_clear  = not seg.has_obstacle
                    road_is_clear = (not phys_near) and vision_clear

                    cur_dodging = abs(current_steering_angle) > DODGE_STEER_THRESHOLD
                    if cur_dodging:
                        large_dodge_active = True
                    if large_dodge_active and not cur_dodging:
                        large_dodge_active = False
                        if road_is_clear:
                            post_dodge_timer = POST_DODGE_HOLD_FRAMES
                    if post_dodge_timer > 0:
                        post_dodge_timer -= 1

                    F_center = 0.0
                    apply_center = (
                        road_is_clear
                        or (post_dodge_timer > 0 and not phys_near)
                    ) and urgency < CENTERING_DISABLE_URG and not dc.active

                    if apply_center and foe is not None:
                        c_strength = (CENTER_STRENGTH_DODGE
                                      if post_dodge_timer > 0
                                      else CENTER_STRENGTH_CLEAR)
                        F_center = compute_centering_force(
                            foe_x, CAM_W, current_steering_angle,
                            strength=c_strength, damp=CENTER_DAMP)

                    # ── COMBINE FORCES ─────────────────────────────────────
                    F_lateral = combine_forces(
                        road_force, F_evasion, F_center,
                        urgency, road_is_clear, phys_near, post_dodge_timer)

                    # ═══════════════════════════════════════════════════════
                    #  HUD VISUALISATION
                    # ═══════════════════════════════════════════════════════

                    # Paper gradient arrows (Eq.4-6)
                    O_col = np.zeros_like(vis_img)
                    O_col[:, :, 2] = O
                    cv2.addWeighted(O_col, 0.20, vis_img, 1.0, 0, vis_img)

                    for ay in range(0, ROI_H, 16):
                        for ax in range(0, CAM_W, 16):
                            gvx, gvy = float(gx[ay, ax]), float(gy[ay, ax])
                            gm       = np.hypot(gvx, gvy)
                            if gm > 1.0:
                                sc = min(12.8 / gm, 1.5)
                                cv2.arrowedLine(vis_img, (ax, ay),
                                    (int(ax - gvx * sc), int(ay - gvy * sc)),
                                    (255, 200, 0), 1, tipLength=0.4)

                    cv2.addWeighted(overlay, 0.4, vis_img, 0.6, 0, vis_img)

                    # Otsu segmentation overlay (drawn after blend)
                    draw_otsu_overlay(vis_img, seg, CAM_W, ROI_H, alpha=0.30)

                    # Net force arrow
                    sp = (int(CAM_W / 2), ROI_H - 10)
                    ep = (int(np.clip(CAM_W / 2 + F_lateral * 3,
                                      0, CAM_W)), ROI_H - 40)
                    cv2.arrowedLine(vis_img, sp, ep,
                                    (0, 255, 255), 3, tipLength=0.2)

                    # Dead-center indicator
                    if dc.active:
                        dc_label = ("<< DC-LEFT"
                                    if dc.commit_sign < 0 else "DC-RIGHT >>")
                        cv2.putText(vis_img, f"[DEAD-CTR] {dc_label}",
                                    (int(CAM_W / 2) - 55, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.38, (0, 255, 255), 1)
                        cv2.rectangle(vis_img, (0, 0),
                                      (CAM_W - 1, ROI_H - 1),
                                      (0, 255, 255), 1)

                    if urgency > 0.1:
                        ddir = "<< DODGE LEFT" if evasion_sign < 0 else "DODGE RIGHT >>"
                        dcol = (0, 0, 255) if urgency > 0.7 else (0, 140, 255)
                        cv2.putText(vis_img, ddir,
                                    (int(CAM_W / 2) - 40, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, dcol, 1)

                    cone_deg = CONE_HALF_NORMAL + urgency * (
                        CONE_HALF_EMERGENCY - CONE_HALF_NORMAL)
                    urg_col  = ((0, 0, 255)   if urgency > 0.75 else
                                (0, 140, 255) if urgency > 0.40 else
                                (0, 220, 80))
                    cv2.putText(vis_img,
                                f"TTC:{ttc:.2f}s  URG:{urgency:.2f}  "
                                f"CONE:{cone_deg:.0f}deg  dist:{phys_dist:.1f}m",
                                (4, ROI_H - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.30, urg_col, 1)
                    cv2.putText(vis_img,
                                f"F_lat:{F_lateral:.1f}  "
                                f"F_ev:{F_evasion:.1f}  "
                                f"F_cen:{F_center:.1f}  "
                                f"spd:{current_speed:.1f}",
                                (4, 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                                (0, 255, 255), 1)

                    # Otsu status line
                    otsu_col = (0, 80, 255) if seg.has_obstacle else (0, 180, 80)
                    cv2.putText(vis_img,
                                f"OTSU cov:{seg.coverage:.2f}  "
                                f"bias:{seg.lateral_bias:+.2f}  "
                                f"cx:{seg.centroid_x:.0f}",
                                (4, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.28, otsu_col, 1)

                    p0 = good_new.reshape(-1, 1, 2)

                # ── GTSMC YAW CONTROLLER ───────────────────────────────────
                F_forward = 20.0
                psi_d     = np.arctan(F_lateral / F_forward)
                psi_e     = -psi_d
                d_psi_e   = (psi_e - prev_psi_e) / dt
                prev_psi_e = psi_e

                s_r = C_R * psi_e + d_psi_e
                u   = -u_0 * np.tanh(s_r / EPSILON)

                current_steering_angle += u * dt
                current_steering_angle  = current_steering_angle*0.8
                current_steering_angle  = float(
                   np.clip(current_steering_angle, -0.9, 0.9))

                cv2.putText(vis_img,
                            f"Steer:{current_steering_angle:.2f}  u0:{u_0:.1f}",
                            (10, ROI_H - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

                disp = cv2.resize(vis_img, (640, 360),
                                   interpolation=cv2.INTER_NEAREST)
                cv2.imshow("TTC-GTSMC HUD", disp)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            prev_roi_gray = roi_gray.copy()

    except KeyboardInterrupt:
        print("\nClosed.")
    finally:
        p.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()