"""Configuration, eligibility and provenance shared by all stages."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [f'{f}_{v}_whole' for v in ('binary','artery','vein') for f in
            ('vessel_density','fractal_dimension','average_global_calibre',
             'average_local_calibre','tortuosity_distance','tortuosity_density')]
FEATURES += [f'{f}_{v}_{z}' for z in ('B','C') for v in ('binary','artery','vein')
             for f in ('average_local_calibre','tortuosity_distance','tortuosity_density')]
FEATURES += ['CRAE_Knudtson_artery_B','CRAE_Knudtson_artery_C',
             'CRVE_Knudtson_vein_B','CRVE_Knudtson_vein_C','AVR_B','AVR_C']
CLASS_NAMES = ['Normal','NPDR','PDR']

def load_config(path):
    cfg = json.loads(Path(path).read_text())
    root = Path(cfg['project_root'])
    for key in ('labels_csv','automorph_root','automorph_repo','probability_root',
                'prepared_root','run_root','baseline_split','exclude_csv'):
        if cfg.get(key):
            p = Path(cfg[key]); cfg[key] = str(p if p.is_absolute() else root/p)
    return cfg

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def file_record(path):
    p = Path(path); s = p.stat()
    return {'path':str(p.resolve()),'size':s.st_size,'mtime_ns':s.st_mtime_ns}

def save_json(path, value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp'); temp.write_text(json.dumps(value,indent=2,ensure_ascii=False))
    temp.replace(p)

def cohort(cfg):
    df=pd.read_csv(cfg['labels_csv'])
    df['image_id']=df.image_id.astype(str).map(lambda x:Path(x).stem.lower())
    if df.image_id.duplicated().any(): raise ValueError('Duplicate image IDs')
    required=['image_id','patient_id','DR_3class','disc_valid','disc_source',
              'disc_center_x','disc_center_y','disc_radius_px','source_chunk',*FEATURES]
    missing=set(required)-set(df)
    if missing: raise ValueError(f'Missing columns: {missing}')
    reason=pd.Series('',index=df.index,dtype='object')
    def exclude(mask,label): reason.loc[mask & reason.eq('')]=label
    exclude(df.automorph_matched.ne(1),'unmeasured')
    exclude(df.disc_valid.ne(1),'disc_invalid')
    exclude(df.measurement_status.eq('error'),'measurement_error')
    exclude(df.patient_id.isna() | ~df.DR_3class.isin([0,1,2]),'missing_patient_or_label')
    exclude(~np.isfinite(df[['disc_center_x','disc_center_y','disc_radius_px']]).all(axis=1)
            | df.disc_radius_px.le(0),'invalid_disc_geometry')
    excluded=set(cfg.get('known_bad_ids',[]))
    if cfg.get('exclude_csv'):
        extra=pd.read_csv(cfg['exclude_csv'])
        if 'image_id' not in extra: raise ValueError('exclude_csv needs image_id column')
        excluded.update(extra.image_id.astype(str).map(lambda x:Path(x).stem.lower()))
    exclude(df.image_id.isin(excluded),'explicit_od_exclusion')
    if cfg['split_mode']=='baseline':
        split=pd.read_csv(cfg['baseline_split'],usecols=['image_id','split'])
        if split.image_id.duplicated().any(): raise ValueError('Duplicate baseline split IDs')
        split.image_id=split.image_id.astype(str).str.lower()
        df=df.drop(columns=['baseline_split'],errors='ignore').merge(split,on='image_id',how='left',validate='one_to_one')
        exclude(df['split'].isna(),'outside_baseline_cohort')
    rejected=df.loc[reason.ne('')].copy(); rejected['exclusion_reason']=reason.loc[reason.ne('')].values
    kept=df.loc[reason.eq('')].copy().reset_index(drop=True)
    kept['target']=kept.DR_3class.astype(int)
    return kept,rejected

def validate_splits(df):
    if set(df['split']) != {'train','val','test'}: raise ValueError('Need train/val/test splits')
    if df.groupby('patient_id')['split'].nunique().gt(1).any():
        raise ValueError('Patient leakage across splits. Use a patient-level split; do not silently resplit.')
    for name,g in df.groupby('split'):
        if set(g.target) != {0,1,2}: raise ValueError(f'{name} does not contain all three classes')

def make_patient_split(df,seed):
    from sklearn.model_selection import train_test_split
    patients=df.groupby('patient_id').target.max()
    trainval,test=train_test_split(patients.index,test_size=.30,stratify=patients,random_state=seed)
    train,val=train_test_split(trainval,test_size=.20,stratify=patients.loc[trainval],random_state=seed)
    lookup={p:s for s,ids in [('train',train),('val',val),('test',test)] for p in ids}
    df=df.copy(); df['split']=df.patient_id.map(lookup); return df
