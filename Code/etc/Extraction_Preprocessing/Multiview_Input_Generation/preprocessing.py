"""Aspect-preserving FOV scaling and masked local-colour normalization."""
import cv2
import numpy as np
from scipy.optimize import least_squares

def fov_mask(rgb):
    mask=(rgb.max(axis=2)>15).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if n<2: raise ValueError('No visible retinal field')
    mask=(labels==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))).astype(np.uint8)
    # Fill holes using contours while retaining the observed clipped field.
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask,contours,-1,1,cv2.FILLED)
    return mask

def estimate_retina_circle(rgb,fallback):
    mask=fov_mask(rgb); h,w=mask.shape
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    points=max(contours,key=cv2.contourArea)[:,0,:].astype(float)
    # Frame-truncation edges cannot supply a circle boundary.
    points=points[(points[:,0]>2)&(points[:,0]<w-3)&(points[:,1]>2)&(points[:,1]<h-3)]
    if len(points)>700: points=points[np.linspace(0,len(points)-1,700).astype(int)]
    rng=np.random.default_rng(42); best=None; tolerance=max(3,.006*min(h,w))
    if len(points)>=30:
        for _ in range(180):
            a,b,c=points[rng.choice(len(points),3,replace=False)]
            matrix=2*np.stack((b-a,c-a)); rhs=np.array([b@b-a@a,c@c-a@a])
            if abs(np.linalg.det(matrix))<1e-3: continue
            center=np.linalg.solve(matrix,rhs); radius=np.linalg.norm(a-center)
            if not .2*min(h,w)<radius<1.2*max(h,w): continue
            residual=np.abs(np.linalg.norm(points-center,axis=1)-radius)
            inliers=residual<tolerance
            if best is None or inliers.sum()>best[0]: best=(int(inliers.sum()),center,radius,inliers)
        if best is not None and best[0]>=max(30,.45*len(points)):
            p=points[best[3]]
            result=least_squares(lambda q:np.linalg.norm(p-q[:2],axis=1)-q[2],
                                 [*best[1],best[2]],loss='soft_l1',f_scale=tolerance)
            cx,cy,r=result.x; angles=np.sort(np.mod(np.arctan2(p[:,1]-cy,p[:,0]-cx),2*np.pi))
            coverage=2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max()
            residual=np.abs(np.linalg.norm(p-[cx,cy],axis=1)-r)
            if (coverage>np.deg2rad(150) and np.quantile(residual,.95)<.04*r
                and .2*min(h,w)<r<1.2*max(h,w) and -.2*w<cx<1.2*w and -.2*h<cy<1.2*h):
                return (float(cx),float(cy),float(r)),mask,{'radius_source':'visible_arc_fit','arc_degrees':float(np.rad2deg(coverage))}
    return tuple(map(float,fallback)),mask,{'radius_source':'automorph_crop_info_fallback','arc_degrees':None}

def m0_to_original(shape,crop,m0_size=912):
    """Legacy centre_w stores row/y, centre_h stores column/x (verified in AutoMorph)."""
    h,w=shape[:2]; cy=float(crop['centre_w']); cx=float(crop['centre_h']);r=int(crop['radius'])
    top=max(0,int(cy-r));left=max(0,int(cx-r))
    ch=min(h-top,2*r);cw=min(w-left,2*r);side=max(ch,cw)
    if side<=0:raise ValueError('Invalid source crop geometry')
    py=int(side/2-ch/2);px=int(side/2-cw/2);scale=side/m0_size
    return np.array([[scale,0,left-px+(scale-1)/2],
                     [0,scale,top-py+(scale-1)/2],[0,0,1]],dtype=float)

def warp(array,matrix,size,border=0):
    return cv2.warpAffine(array,np.asarray(matrix)[:2].astype(np.float32),(size,size),
                          flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=border)

def normalize_inputs(rgb,probability,disc,crop,cfg):
    fallback=(float(crop['centre_h']),float(crop['centre_w']),float(crop['radius']))
    circle,mask,qc=estimate_retina_circle(rgb,fallback)
    cx,cy,r=circle; size=int(cfg['global_size']);target=float(cfg['retina_radius'])
    if size<2*target:raise ValueError('global_size must accommodate target diameter')
    scale=target/r
    transform=np.array([[scale,0,(size-1)/2-scale*cx],
                        [0,scale,(size-1)/2-scale*cy],[0,0,1]],dtype=float)
    global_rgb=warp(rgb.astype(np.float32),transform,size)
    observed=warp(mask.astype(np.float32),transform,size)>.99
    sigma=target*cfg['blur_sigma_radius_fraction']
    denominator=cv2.GaussianBlur(observed.astype(np.float32),(0,0),sigma)
    numerator=cv2.GaussianBlur(global_rgb*observed[...,None],(0,0),sigma)
    mean=numerator/np.maximum(denominator[...,None],1e-6)
    normalized=np.clip(cfg['contrast_alpha']*(global_rgb-mean)+127.5,0,255)
    normalized[~observed]=127.5
    m0_transform=transform@m0_to_original(rgb.shape,crop)
    vessel=warp(probability.astype(np.float32),m0_transform,size)
    vessel[~observed]=0
    vessel=cv2.resize(vessel,(cfg['vessel_size'],cfg['vessel_size']),interpolation=cv2.INTER_AREA)
    od_center=m0_transform@np.array([disc['disc_center_x'],disc['disc_center_y'],1.])
    od_r=float(disc['disc_radius_px'])*m0_transform[0,0]
    od_size=int(cfg['od_size']); half=cfg['od_crop_radius_multiple']*od_r
    factor=od_size/(2*half)
    local=np.array([[factor,0,(od_size-1)/2-factor*od_center[0]],
                    [0,factor,(od_size-1)/2-factor*od_center[1]],[0,0,1]])
    od=warp(normalized.astype(np.float32),local,od_size,border=(127.5,127.5,127.5))
    qc.update(retina_center_x=cx,retina_center_y=cy,retina_radius_original=r,
              scale=scale,od_center_x=float(od_center[0]),od_center_y=float(od_center[1]),
              od_radius_normalized=od_r,od_crop_half_size=half)
    return normalized.astype(np.uint8),od.astype(np.uint8),np.clip(vessel,0,1).astype(np.float16),qc
