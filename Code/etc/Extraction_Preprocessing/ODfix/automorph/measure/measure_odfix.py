import os
import sys

SCRIPT_PATH = os.path.realpath(os.path.dirname(__file__))
MODULE_PATH = os.path.split(SCRIPT_PATH)[0]
PACKAGE_PATH = os.path.split(MODULE_PATH)[0]
sys.path.append(SCRIPT_PATH)
sys.path.append(MODULE_PATH)
sys.path.append(PACKAGE_PATH)

import numpy as np
import cv2
import bottleneck as bn
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from skimage.draw import polygon
from skimage import morphology, measure, transform
from tqdm import tqdm

import get_vessel_coords
from od_select import select_optic_disc
from preprocess import fundus_prep as prep

DISC_COLS = ['laterality', 'macular_centred', 'disc_height', 'disc_width', 'cup_height', 'cup_width', 'CDR_vertical', 'CDR_horizontal', 'disc_valid', 'disc_source', 'disc_selection_reason', 'disc_candidate_count', 'disc_component_count', 'disc_rejected_reasons', 'disc_center_x', 'disc_center_y', 'disc_radius_px', 'disc_selector_version', 'measurement_status', 'measurement_error', 'empty_vessel_zones']

VESSEL_COLS = ['vessel_density', 'fractal_dimension', 'average_global_calibre', 'average_local_calibre', 'tortuosity_distance', 'tortuosity_density'] 
LARGE_VESSEL_COLS = ['CRAE_Knudtson_artery_B', 'CRAE_Knudtson_artery_C', 'CRVE_Knudtson_vein_B', 'CRVE_Knudtson_vein_C', 'AVR_B', 'AVR_C']
ALL_COLS = [f'{f}_{v}_{z}'for z in ['whole', 'B', 'C']  for v in ['binary', 'artery', 'vein'] for f in VESSEL_COLS] + LARGE_VESSEL_COLS


def load_annotation(path, task='binary_vessel', raw=False):

    # Default grayscale intensity encoding from ITK-Snap for 
    # manual CFP segmentation
    a_i = 191
    o_i = 255
    v_i = 127

    # If it's already a numpy array, skip to organising segmentation
    if isinstance(path, np.ndarray):
        segmentations = path
    else:
        # Read the .nii image containing thevsegmentations
        import SimpleITK as sitk
        sitk_t1 = sitk.ReadImage(path)
            
        # and access the numpy array, saved as (1, N, N)
        segmentations = sitk.GetArrayFromImage(sitk_t1)[0]

    # returning raw segmentation map
    if raw:
        return segmentations

    # if binary, only return vessels with label 255
    if task == 'binary_vessel':
        mask = (segmentations == o_i).astype(bool)
    elif task == 'artery_vein':
        artery = (segmentations == a_i)
        vein = (segmentations == v_i)
        overlap = (segmentations == o_i)
        mask = np.concatenate([artery[...,np.newaxis], 
                                overlap[...,np.newaxis],
                                vein[...,np.newaxis]], axis=-1).astype(bool)
    elif task == 'optic_disc':
        od = (segmentations == v_i)
        oc = (segmentations == o_i)
        mask = np.concatenate([od[...,np.newaxis], 
                               oc[...,np.newaxis],
                               np.zeros_like(od)[...,np.newaxis]], axis=-1).astype(bool)

    return mask

def _create_circular_mask(center, img_shape, radius):
    """
    Given a center, radius and image shape, draw a filled circle
    as a binary mask.
    """
    # Circular mask
    h, w = img_shape
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)
    mask = (dist_from_center <= radius).astype(int)
    
    return mask

def generate_zonal_masks(img_shape, od_radius, od_centre):

    mask_rois = {}
    for roi_type in ['whole', 'B', 'C']:
        if roi_type == 'whole':
            mask = np.ones(img_shape)
        else:
            if roi_type == "B":
                od_circ = _create_circular_mask(img_shape=img_shape, 
                                            radius=2*od_radius, 
                                            center=od_centre)
                
                mask  = _create_circular_mask(img_shape=img_shape, 
                                                    radius=3*od_radius, 
                                                    center=od_centre)
            elif roi_type == "C":
                od_circ = _create_circular_mask(img_shape=img_shape, 
                                            radius=2*od_radius, 
                                            center=od_centre)
                
                mask = _create_circular_mask(img_shape=img_shape, 
                                                radius=5*od_radius, 
                                                center=od_centre)

            mask -= od_circ
        mask_rois[roi_type] = mask

    return mask_rois

def format_exception(error, verbose=True):
    lines = traceback.format_exception(type(error), error, error.__traceback__)
    if verbose:
        print(''.join(lines))
    return lines


def boxcount(Z, k):
    S = np.add.reduceat(np.add.reduceat(Z,
                        np.arange(0, Z.shape[0], k), axis=0),
                        np.arange(0, Z.shape[1], k), axis=1)
    return len(np.where((S > 0) & (S < k*k))[0])



def fractal_dimension(Z):

    p = min(Z.shape)
    n = 2**np.floor(np.log(p)/np.log(2))
    n = int(np.log(n)/np.log(2))
    sizes = 2**np.arange(n, 1, -1)
    counts = []
    for size in sizes:
        counts.append(boxcount(Z, size))

    positive = np.asarray(counts) > 0
    if positive.sum() < 2:
        return np.nan
    coeffs = np.polyfit(np.log(np.asarray(sizes)[positive]), np.log(np.asarray(counts)[positive]), 1)
    return -coeffs[0]



def global_metrics(vessel_, skeleton):

    vessel_ = (vessel_ > 0).astype(int)
    skeleton = (skeleton > 0).astype(int)
        
    fractal_d = fractal_dimension(vessel_)
    global_width = np.sum(vessel_)/np.sum(skeleton) if np.sum(skeleton) else np.nan
    
    return fractal_d, global_width



def Hubbard_cal(w1,w2):
    w_artery = np.sqrt(0.87*np.square(w1) + 1.01*np.square(w2) - 0.22*w1*w2 - 10.76) 
    w_vein = np.sqrt(0.72*np.square(w1)+0.91*np.square(w2)+450.05)
    return w_artery, w_vein



def Knudtson_cal(w1,w2):
    w_artery = 0.88*np.sqrt(np.square(w1) + np.square(w2)) 
    w_vein = 0.95*np.sqrt(np.square(w1) + np.square(w2)) 
    return w_artery, w_vein



def _distance_2p(x1, y1, x2, y2):
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5



def _curve_length(x, y):
    return np.sum(((x[:-1] - x[1:]) ** 2 + (y[:-1] - y[1:]) ** 2) ** 0.5)



def _chord_length(x, y):
    return _distance_2p(x[0], y[0], x[len(x) - 1], y[len(y) - 1])



def _detect_inflection_points(x, y):
    cf = np.convolve(y, [1, -1])
    inflection_points = []
    for i in range(2, len(x)):
        if np.sign(cf[i]) != np.sign(cf[i - 1]):
            inflection_points.append(i - 1)
    return inflection_points



def tortuosity_density(x, y, curve_length):
    inflection_points = _detect_inflection_points(x, y)
    n = len(inflection_points)
    if not n:
        return 0
    starting_position = 0
    sum_segments = 0
    
    # we process the curve dividing it on its inflection points
    for in_point in inflection_points:
        segment_x = x[starting_position:in_point]
        segment_y = y[starting_position:in_point]
        seg_curve = _curve_length(segment_x, segment_y)
        seg_chord = _chord_length(segment_x, segment_y)
        if seg_chord:
            sum_segments += seg_curve / seg_chord - 1
        starting_position = in_point

    # return ((n - 1)/curve_length)*sum_segments  # This is the proper formula
    return (n - 1)/n + (1/curve_length)*sum_segments # This is not



def _refine_coords(coords: list[np.ndarray], dtype: type = np.int16):
    return [_refine_path(c).astype(dtype) for c in coords]



def _refine_path(data: np.ndarray, window: int = 4):
    # Simple moving average
    return bn.move_mean(data, window=window, axis=0, min_count=1)


    
def _compute_vessel_edges(coords: list[np.ndarray], dist_map: np.ndarray):
    edges1 = []
    edges2 = []
    for path in coords:
        x, y = path[:,0], path[:,1]
        delta = np.gradient(path, axis=0)
        angles = np.arctan2(delta[:,1], delta[:,0])
        d = dist_map[x, y]
        offset_x = d * np.cos(angles + np.pi/2)
        offset_y = d * np.sin(angles + np.pi/2)
        x_edge1 = x + offset_x
        y_edge1 = y + offset_y
        x_edge2 = x - offset_x
        y_edge2 = y - offset_y
        edges1.append(np.stack([x_edge1, y_edge1], axis=1))
        edges2.append(np.stack([x_edge2, y_edge2], axis=1))
        
    return edges1, edges2


    
def _calculate_vessel_widths(mask, coords):
    
    # Refine coordinates
    coords_refined = _refine_coords(coords) # dtype = np.int16
    
    # Distance transform
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    
    # Get diameter of refined vessel skeleton
    vessel_map = np.zeros_like(dist, dtype=bool)
    c_r = np.concatenate(coords_refined, axis=0)
    vessel_map[c_r[:,0], c_r[:,1]] = True
    vessel_map = dist * vessel_map + 2.0
    
    # Calculate edges of the vessels
    edges1, edges2 = _compute_vessel_edges(coords_refined, vessel_map)
    
    # Binary image of pixels within the edges
    mask_edges = np.zeros_like(mask, dtype=bool)
    for edge1, edge2 in zip(edges1, edges2):
        combined = np.vstack((edge1, edge2[::-1]))
        rr, cc = polygon(combined[:, 0], combined[:, 1], shape=mask.shape)
        mask_edges[rr, cc] = True
        
    # AND with segmentation mask
    mask_edges = mask_edges & (mask > 0)
    
    # Identify the edges of the vessels (Canny edge detection)
    mask_edges = cv2.Canny(mask_edges.astype(np.uint8), 0, 1)
    
    # Locate edges in the original image for each vessel
    on_pixels = np.argwhere(mask_edges).astype(np.float32)
    tree = KDTree(on_pixels)
    edges1 = [on_pixels[tree.query(e)[1]] for e in edges1]
    edges2 = [on_pixels[tree.query(e)[1]] for e in edges2]
    
    # Calculate vessel width at each point + average width
    widths = [np.linalg.norm(e1 - e2, axis=1) for e1, e2 in zip(edges1, edges2)]
    avg_width = [np.mean(w, dtype=float) for w in widths]
    
    return avg_width




def vessel_metrics(vessels,
                   vessel_coords,
                   roi_masks,
                   min_pixels_per_vessel: int = 10, 
                   vessel_type: str = "binary"):
    """
    Re-write of tortuosity_measures.evaluate_window() to include only necessary code.
    """
    # collect outputs in a dictionary
    vessels = (vessels > 0).astype(np.uint8)
    cfp_dict = {'whole':{}, 'B':{}, 'C':{}}
    logging_list = []

    # Number of vessel pixels
    vessel_total_count = np.sum(vessels==1) 
    pixel_total_count = vessels.shape[0]*vessels.shape[1]
    vessel_density = vessel_total_count / pixel_total_count

    # Compute FD, VD and Average width over whole image
    skeleton = morphology.skeletonize(vessels)
    fractal_dimension, average_width_all = global_metrics(vessels, skeleton) 
    cfp_dict['whole']["fractal_dimension"] = fractal_dimension
    cfp_dict['whole']["vessel_density"] = vessel_density
    cfp_dict['whole']["average_global_calibre"] = average_width_all
    
    for roi_type, mask in roi_masks.items():

        # Get zonal vessel map
        zonal_mask = (vessels * mask).astype(np.uint8)
        
        # Loop over windows
        tcurve = 0
        tcc = 0
        td = 0
        
        # Initialise vessel widths and count lists
        vessel_count = 0
        zonal_vessels = []
        for i, vessel in enumerate(vessel_coords):

            if roi_type in ['B', 'C']:
                idx_in_zone = np.where(zonal_mask[vessel[:,0], vessel[:,1]])[0]
                if idx_in_zone.shape[0] < min_pixels_per_vessel:
                    continue
                else:
                    vessel = vessel[idx_in_zone]
            # Degenerate paths cannot define chord/arc tortuosity.
            if len(vessel) < 2:
                continue
            v_length = _curve_length(vessel[:,0], vessel[:,1])
            c_length = _chord_length(vessel[:,0], vessel[:,1])
            if v_length <= 0 or c_length <= 0:
                continue
            vessel_count += 1
            zonal_vessels.append(vessel)
                         
            # Work out length of current vessel
            vessel = vessel.T
            N = len(vessel[0])
            v_length = _curve_length(vessel[0], vessel[1])
            c_length = _chord_length(vessel[0], vessel[1])
            tcc += v_length / c_length
                    
            # tcurve is simply the pixel length of the vessel
            tcurve += v_length
            
            # td measures curve_chord_ratio for subvessel segments per inflection point 
            # and cumulatively add them, and scale by number of inflections and overall curve length
            # formula comes from https://ieeexplore.ieee.org/document/1279902
            td += tortuosity_density(vessel[0], vessel[1], v_length)

        cfp_dict[roi_type]['eligible_vessel_count'] = vessel_count
        if vessel_count == 0:
            for metric in ['tortuosity_density', 'tortuosity_distance',
                           'average_local_calibre', 'CRAE_Knudtson', 'CRVE_Knudtson']:
                cfp_dict[roi_type][metric] = np.nan
            continue

        # Normalise tortuosity density and tortuosity distance by vessel_count
        td = td/vessel_count
        tcc = tcc/vessel_count
    
        # This is measuring the same thing as average_width computed in global_metrics, but should be smaller as 
        # individual vessel segments exclude branching points in their calculation
        all_vessel_widths = _calculate_vessel_widths(zonal_mask, zonal_vessels)
        local_caliber = np.mean(all_vessel_widths)
        
        # collect outputs
        cfp_dict[roi_type]["tortuosity_density"] = td
        cfp_dict[roi_type]['tortuosity_distance'] = tcc
        cfp_dict[roi_type]["average_local_calibre"] = local_caliber

        # Do not calculate CRAE/CRVE if binary vessels.
        #print('CRAE/CRVE')
        if (vessel_type != "binary") & (roi_type in ['B', 'C']):   
        
            # calculate the CRAE/CRVE with Knudtson calibre
            vtype = vessel_type[0].upper()
            sorted_vessel_widths_average = sorted(all_vessel_widths)[-6:]
            N_vessels = len(sorted_vessel_widths_average)
        
            # Error handle if detected less than 6 vessels, must be even number
            if N_vessels < 6:
                msg1 = f'        WARNING: Less than 6 vessels detected in zone. Please check segmentation. Returning -1 for CR{vtype}E.'
                msg2 = f'                 Note that this means AVR cannot be computed for this image'
                cfp_dict[roi_type]["CRAE_Knudtson"] = -1
                cfp_dict[roi_type]["CRVE_Knudtson"] = -1
        
                # log to user
                print(msg1)
                print(msg2)
                logging_list.append(msg1)
                logging_list.append(msg2)
        
            #  Compute calibre, taking into account number of available vessels
            else:
                
                w_first_artery_Knudtson_1, w_first_vein_Knudtson_1 = Knudtson_cal(sorted_vessel_widths_average[0],
                                                                                  sorted_vessel_widths_average[5])
                
                w_first_artery_Knudtson_2, w_first_vein_Knudtson_2 = Knudtson_cal(sorted_vessel_widths_average[1],
                                                                                  sorted_vessel_widths_average[4])
                    
                w_first_artery_Knudtson_3, w_first_vein_Knudtson_3 = Knudtson_cal(sorted_vessel_widths_average[2],
                                                                                  sorted_vessel_widths_average[3])
                
                CRAE_first_round = sorted([w_first_artery_Knudtson_1,
                                           w_first_artery_Knudtson_2,
                                           w_first_artery_Knudtson_3])
                CRVE_first_round = sorted([w_first_vein_Knudtson_1,
                                           w_first_vein_Knudtson_2,
                                           w_first_vein_Knudtson_3])
                
                if vessel_type=='artery': 
                    w_second_artery_Knudtson_1, w_second_vein_Knudtson_1 = Knudtson_cal(CRAE_first_round[0],
                                                                                        CRAE_first_round[2])  
                
                    CRAE_second_round = sorted([w_second_artery_Knudtson_1,CRAE_first_round[1]])
                    CRAE_Knudtson,_ = Knudtson_cal(CRAE_second_round[0],CRAE_second_round[1])
                    cfp_dict[roi_type]["CRAE_Knudtson"] = CRAE_Knudtson
                    cfp_dict[roi_type]["CRVE_Knudtson"] = -1
                
                else:
                    w_second_artery_Knudtson_1, w_second_vein_Knudtson_1 = Knudtson_cal(CRVE_first_round[0],
                                                                                        CRVE_first_round[2])  
                
                    CRVE_second_round = sorted([w_second_vein_Knudtson_1,CRVE_first_round[1]])
                    _,CRVE_Knudtson = Knudtson_cal(CRVE_second_round[0],CRVE_second_round[1])
                    cfp_dict[roi_type]["CRAE_Knudtson"] = -1
                    cfp_dict[roi_type]["CRVE_Knudtson"] = CRVE_Knudtson
                
        else:
            cfp_dict[roi_type]["CRAE_Knudtson"] = -1
            cfp_dict[roi_type]["CRVE_Knudtson"] = -1
        
        
    return cfp_dict



def get_disc_metrics(disc_mask, cup_mask, vessel_mask):
    metrics = dict.fromkeys(['laterality', 'macular_centred', 'disc_height',
        'disc_width', 'cup_height', 'cup_width', 'CDR_vertical', 'CDR_horizontal',
        'cup_centre_x', 'cup_centre_y'], np.nan)
    yy, xx = np.where(disc_mask > 0)
    if len(yy) == 0:
        return metrics
    metrics['disc_height'] = float(yy.max() - yy.min())
    metrics['disc_width'] = float(xx.max() - xx.min())
    cy, cx = float(yy.mean()), float(xx.mean())
    metrics['macular_centred'] = bool(np.hypot(cy-disc_mask.shape[0]/2,
        cx-disc_mask.shape[1]/2)/disc_mask.shape[0] >= 0.1)
    metrics['laterality'] = ('Right' if vessel_mask[:, :int(cx)].sum() >
                             vessel_mask[:, int(cx):].sum() else 'Left')
    yy, xx = np.where(cup_mask > 0)
    if len(yy):
        metrics.update(cup_height=float(yy.max()-yy.min()),
                       cup_width=float(xx.max()-xx.min()),
                       cup_centre_x=float(xx.mean()), cup_centre_y=float(yy.mean()))
        if metrics['disc_height'] > 0:
            metrics['CDR_vertical'] = metrics['cup_height']/metrics['disc_height']
        if metrics['disc_width'] > 0:
            metrics['CDR_horizontal'] = metrics['cup_width']/metrics['disc_width']
    return metrics


def merge_results(all_cfp_dict, all_disc_metrics, output_directory):
    # Keep invalid/missing rows and a stable schema, including all-NaN columns.
    rows = []
    for filename, metadata in all_disc_metrics.items():
        row = dict(Filename=filename, **metadata)
        for vessel_type, zones in all_cfp_dict.get(filename, {}).items():
            for zone, metrics in zones.items():
                for metric, value in metrics.items():
                    row[f'{metric}_{vessel_type}_{zone}'] = value
        rows.append(row)
    frame = pd.DataFrame(rows).reindex(columns=['Filename'] + DISC_COLS + ALL_COLS)
    frame[ALL_COLS] = frame[ALL_COLS].apply(pd.to_numeric, errors='coerce').replace(
        [-1, np.inf, -np.inf], np.nan)
    for zone in ['B', 'C']:
        a = frame[f'CRAE_Knudtson_artery_{zone}']
        v = frame[f'CRVE_Knudtson_vein_{zone}']
        frame[f'AVR_{zone}'] = a.div(v.where(v > 0)).where(a > 0)
    quality = pd.read_csv(Path(output_directory)/'M0/crop_info.csv', usecols=['Name', 'quality'])
    quality['image_id'] = quality.Name.map(lambda x: Path(str(x)).stem.lower())
    if quality.image_id.duplicated().any():
        raise ValueError('Duplicate M0 crop_info IDs')
    frame['image_id'] = frame.Filename.map(lambda x: Path(str(x)).stem.lower())
    frame = frame.merge(quality[['image_id', 'quality']], on='image_id', how='left',
                        validate='one_to_one').rename(columns={'quality':'QuickQual_quality'})
    return frame.drop(columns='image_id')


def write_disc_overlay(cfp_img, disc_mask, cup_mask, disc_info, output_directory, fname):
    # Show actual selected contours rather than fitted ellipses.
    overlay = np.ascontiguousarray(cfp_img.copy())
    for mask, colour in [(disc_mask, (0,255,0)), (cup_mask, (255,255,0))]:
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, colour, 2)
    center = (round(disc_info['disc_center_x']), round(disc_info['disc_center_y']))
    cv2.drawMarker(overlay, center, (255,0,0), cv2.MARKER_CROSS, 16, 2)
    for scale in [2,3,5]:
        cv2.circle(overlay, center, round(scale*disc_info['disc_radius_px']), (0,180,255), 1)
    cv2.putText(overlay, disc_info['disc_source'], (12,28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255,0,0), 2)
    prep.imwrite(str(Path(output_directory)/(fname+'.png')), overlay)


def df_to_dict(img_feat_df):

    vessel_types = ['binary', 'artery', 'vein']
    zone_types = ['whole', 'B', 'C']
    img_all_dict = {vtype:{zone:{} for zone in zone_types} for vtype in vessel_types}
    for col in img_feat_df.columns:
        if 'AVR' in col:
            continue
        vessel_col = '_'.join(col.split('_')[:2]) if 'calibre' not in col else '_'.join(col.split('_')[:3])
        value = np.unique(img_feat_df[col])[0]
        for vtype in vessel_types:
            if f'_{vtype}' in col:
                for zone in zone_types:
                    if f'_{zone}' in col:
                        img_all_dict[vtype][zone][vessel_col] = value

    return img_all_dict



def feature_measurement(image_list, output_directory):

    # Directory structure
    save_path = os.path.join(output_directory, 'M3', 'segmentations')
    image_directory = os.path.join(output_directory, 'M0', 'images')
    segmentation_directory = os.path.join(output_directory, 'M2')
    annotate_directory = os.path.join(output_directory, 'annotations')

    # Check for manual annotations
    annot_list = set(Path(annotate_directory).glob('*.nii.gz'))
    used_list = set(Path(annotate_directory).glob('*used.nii.gz'))
    annot_list = list(annot_list - used_list)

    # Create directory to store superimposed segmentations
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Check if feature_measurements exist already and load in if so
    results_path = os.path.join(output_directory, 'M3', 'feature_measurements.csv')
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
    else:
        results_df = None

    # Loop over images
    all_disc_metrics = {} 
    all_cfp_dict = {}
    img_size = (912,912)
    N = len(image_list)
    problem_log = []
    error_rows = []
    manual_annotation_paths = []
    for i, img_name in tqdm(enumerate(image_list), total=N, desc='Visualisation and feature measurement', unit='image'):

        disc_info = {}
        try:
            # Extract filename
            fname = os.path.splitext(img_name)[0]
                    
            # Load in image (already at (912,912) dimensions)
            cfp_img = prep.imread(os.path.join(image_directory, fname + '.png'))

            # Check for any manual annotations and load in, otherwise load in original segmentation masks
            binmask_path = os.path.join(annotate_directory, f'{fname}_binary_vessel.nii.gz')
            av_path = os.path.join(annotate_directory, f'{fname}_artery_vein.nii.gz')
            od_path = os.path.join(annotate_directory, f'{fname}_optic_disc.nii.gz')
            segmentation_masks = []
            v_manuals = []
            manual_annot = False
            for path, vtype in zip([binmask_path, av_path, od_path], ['binary_vessel', 'artery_vein', 'optic_disc']):
                if os.path.exists(path):
                    manual_annotation_paths.append(path)
                    v_manuals.append(vtype)
                    manual_annot = True
                    mask = load_annotation(path, vtype).astype(bool)
                else:
                    mask = prep.imread(os.path.join(segmentation_directory, vtype, 'raw_binary', fname + '.png'))[...,0]
                    mask = load_annotation(mask, vtype).astype(bool)
                segmentation_masks.append(mask)
            binmask, avmask, odmask = segmentation_masks

            # Print out to end-user of detection of manual annotation
            if manual_annot:
                v_str = ', ' .join(v_manuals)
                print(f'Detected {v_str} manual annotations for {img_name}. Using these for feature measurement.')

            # Post-process disc segmentation to obtain radius and centre
            disc_mask, cup_mask, disc_info = select_optic_disc(
                odmask[..., 0] | odmask[..., 1], odmask[..., 1], cfp_img, binmask)
            disc_info.update(measurement_status='ok', measurement_error='', empty_vessel_zones='')
            if not disc_info['disc_valid']:
                disc_info['measurement_status'] = 'disc_invalid'
                all_disc_metrics[img_name] = dict(
                    get_disc_metrics(disc_mask, cup_mask, binmask), **disc_info)
                all_cfp_dict[img_name] = {}
                overlay = np.ascontiguousarray(cfp_img.copy())
                contours, _ = cv2.findContours((odmask[..., 0] | odmask[..., 1]).astype(np.uint8),
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (255,0,0), 2)
                cv2.putText(overlay, 'INVALID: '+disc_info['disc_selection_reason'], (12,28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,0,0), 2)
                prep.imwrite(str(Path(save_path)/(fname+'.png')), overlay)
                continue
            od_radius = disc_info['disc_radius_px']
            od_centre = np.array([disc_info['disc_center_x'], disc_info['disc_center_y']])

            # Check to see if results exist for this file and skip if so
            prev_analysed = False
            if results_df is not None and not manual_annot:
                if img_name in results_df.Filename.values:
                    prev_analysed = True
                    # print(f'{img_name} previously measured. Skipping!')
                    img_df = results_df[results_df.Filename == img_name]
                    all_disc_metrics[img_name] = img_df[DISC_COLS].iloc[0].to_dict()   
                    img_feat_df = img_df[[col for col in ALL_COLS if col in img_df.columns]]
                    all_cfp_dict[img_name] = df_to_dict(img_feat_df)
                    continue

            # Superimpose segmentations together and save out, only if not previously analysed or manual annotation
            if not prev_analysed or manual_annot:
                write_disc_overlay(cfp_img, disc_mask, cup_mask, disc_info, save_path, fname)

            # Create dictionary to store disc metrics for each image
            all_disc_metrics[img_name] = dict(get_disc_metrics(disc_mask, cup_mask, binmask), **disc_info)

            # Create dictionary to store vessel metrics for each image
            all_cfp_dict[img_name] = {}
            cfp_keys = ['binary', 'artery', 'vein']

            # Extract vessel maps
            cfp_vbinmap = binmask.copy()
            artery_vbinmap = avmask[:,:,[0,1]].sum(axis=-1) * ~disc_mask.astype(bool)
            vein_vbinmap = avmask[:,:,[2,1]].sum(axis=-1) * ~disc_mask.astype(bool)

            # Create fullest binary vessel map by adding AV-maps
            cfp_vbinmap = (cfp_vbinmap.astype(bool) + artery_vbinmap.astype(bool) + vein_vbinmap.astype(bool)) * ~disc_mask.astype(bool)

            # Generate zones to measure in
            mask_rois = generate_zonal_masks(img_size, od_radius, od_centre)

            for v_map, v_type in zip([cfp_vbinmap, artery_vbinmap, vein_vbinmap], cfp_keys):

                # detect individual vessels, similar to skelentonisation but detects individual vessels, and
                # splits them at any observed intersection
                vcoords = get_vessel_coords.generate_vessel_skeleton(v_map, disc_mask, od_centre, min_length=10)
                    
                # log to user 
                all_cfp_dict[img_name][v_type] = {}
                msg = f"Measuring {v_type} vessel map"

                # Compute features 
                all_cfp_dict[img_name][v_type] = vessel_metrics(v_map,
                                                        vcoords,
                                                        mask_rois,
                                                        vessel_type=v_type)
            empty_zones = [f'{vtype}_{zone}' for vtype, zones in all_cfp_dict[img_name].items()
                           for zone, metrics in zones.items()
                           if metrics.get('eligible_vessel_count') == 0]
            all_disc_metrics[img_name]['empty_vessel_zones'] = ';'.join(empty_zones)
            if empty_zones:
                all_disc_metrics[img_name]['measurement_status'] = 'partial'
        except (MemoryError, PermissionError):
            raise
        except Exception as e:
            # Do not let partially computed measurements enter a training CSV.
            metadata = all_disc_metrics.get(img_name, dict.fromkeys(DISC_COLS, np.nan))
            metadata.update(disc_info)
            metadata.update(measurement_status='error',
                            measurement_error=f'{type(e).__name__}: {e}')
            all_disc_metrics[img_name] = metadata
            all_cfp_dict[img_name] = {}
            error_rows.append(dict(Filename=img_name, error_type=type(e).__name__, error_message=str(e)))
            msg = f"\n\nError measuring {img_name}. Outputting error recieved:"
            problem_log.append(msg)
            print(msg)
            log = format_exception(e, verbose=True)
            problem_log.extend(log)
            continue
            
    # Collect all metrics to save out
    metric_df = merge_results(all_cfp_dict, all_disc_metrics, output_directory)

    # Save out log storing any problems
    if len(problem_log) > 0:
        with open(os.path.join(output_directory, 'M3', 'feature_measurement_log.txt'), 'w') as f:
            for item in problem_log:
                f.write("%s\n" % item)

    # Save out dataframe
    metric_df.to_csv(os.path.join(output_directory, 'M3', 'feature_measurements.csv'), index=False)
    pd.DataFrame(error_rows, columns=['Filename','error_type','error_message']).to_csv(
        Path(output_directory)/'M3/measurement_errors.csv', index=False)

    # Rename the manual annotation paths to prevent pipeline from detecting them again
    # This now occurs right at the end of the pipeline to prevent any unexpected errors from renaming.
    if len(manual_annotation_paths) > 0:
        for path in manual_annotation_paths:
            path_fname = os.path.split(path)[1]
            used_path = os.path.join(annotate_directory, path_fname.split(".")[0]+"_used.nii.gz")
            if os.path.exists(used_path):
                os.remove(used_path)
            os.rename(path, used_path)
