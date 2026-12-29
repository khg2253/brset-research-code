"""Conservative optic-disc component selection; no fabricated fallback mask.

Rules are quality-control heuristics, not validated clinical thresholds.
Only segmentation components are eligible. Missing/ambiguous detection must
remain visible in the returned metadata and downstream feature tables.
"""
import numpy as np
from scipy import ndimage
from skimage import measure

SELECTOR_VERSION = 'brset-odfix-1'


def select_optic_disc(disc_union, cup, cfp_img, vessel_mask=None):
    disc_union = np.asarray(disc_union, dtype=bool)
    cup = np.asarray(cup, dtype=bool)
    if disc_union.ndim != 2 or cup.shape != disc_union.shape:
        raise ValueError('Disc/cup masks must be matching 2D arrays')
    if np.asarray(cfp_img).shape[:2] != disc_union.shape:
        raise ValueError('CFP and disc mask coordinates differ')
    h, w = disc_union.shape
    rgb = np.asarray(cfp_img)
    fov = (rgb.max(axis=2) if rgb.ndim == 3 else rgb) > 15
    fov = ndimage.binary_fill_holes(fov)
    fov_labels = measure.label(fov, connectivity=2)
    fov_regions = measure.regionprops(fov_labels)
    if fov_regions:
        fov = fov_labels == max(fov_regions, key=lambda r: r.area).label
    margin = max(1, round(min(h, w) * 2 / 912))
    inner_fov = ndimage.binary_erosion(fov, iterations=margin)
    labels = measure.label(disc_union, connectivity=2)
    candidates, rejected = [], []
    for region in measure.regionprops(labels):
        y0, x0, y1, x1 = region.bbox
        ratio = (y1 - y0) / max(1, x1 - x0)
        yy, xx = region.coords.T
        reason = None
        if y0 == 0 or x0 == 0 or y1 == h or x1 == w:
            reason = 'image_boundary'
        elif np.mean(inner_fov[yy, xx]) < 0.98:
            reason = 'fov_boundary'
        elif not 0.67 <= ratio <= 1.5:
            reason = 'aspect_ratio'
        elif region.solidity < 0.8:
            reason = 'solidity'
        elif not 0.001 <= region.area / (h * w) <= 0.06:
            reason = 'area'
        if reason:
            rejected.append(reason)
            continue
        overlap = int(cup[yy, xx].sum())
        # Cup support is preferred, but absence of a cup is not disc failure.
        cup_support = overlap / max(1, int(cup.sum()))
        roundness = region.axis_minor_length / max(1e-8, region.axis_major_length)
        candidates.append((overlap > 0, cup_support, roundness, region.solidity, region))
    info = dict(disc_valid=0, disc_source='invalid',
                disc_selection_reason='no_eligible_component',
                disc_candidate_count=len(candidates), disc_component_count=int(labels.max()),
                disc_rejected_reasons=';'.join(sorted(set(rejected))),
                disc_center_x=np.nan, disc_center_y=np.nan, disc_radius_px=np.nan,
                disc_selector_version=SELECTOR_VERSION)
    empty = np.zeros_like(disc_union, dtype=np.uint8)
    if not candidates:
        return empty, empty.copy(), info
    candidates.sort(key=lambda item: item[:4], reverse=True)
    winner = candidates[0]
    # Several equally plausible cup-free regions are kept invalid for review.
    if len(candidates) > 1 and not winner[0] and winner[2] - candidates[1][2] < 0.10:
        info['disc_selection_reason'] = 'ambiguous_components'
        return empty, empty.copy(), info
    region = winner[-1]
    selected = labels == region.label
    cup_labels = measure.label(cup & selected, connectivity=2)
    cup_regions = measure.regionprops(cup_labels)
    selected_cup = (cup_labels == max(cup_regions, key=lambda r: r.area).label
                    if cup_regions else np.zeros_like(selected))
    info.update(disc_valid=1,
                disc_source='cup_supported' if winner[0] else 'shape_only',
                disc_selection_reason='selected',
                disc_center_x=float(region.centroid[1]),
                disc_center_y=float(region.centroid[0]),
                disc_radius_px=float(max(1, int((region.axis_minor_length + region.axis_major_length) / 4))))
    return (selected.astype(np.uint8) * 255,
            selected_cup.astype(np.uint8) * 255, info)
