"""Prepare aligned global/OD/probability inputs and freeze the cohort/split."""
import argparse
import hashlib
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from common import cohort,load_config,digest,file_record,save_json,make_patient_split,validate_splits
from preprocessing import normalize_inputs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    p.add_argument('--execute',action='store_true');p.add_argument('--limit',type=int,help='Pilot only: no training manifest')
    args=p.parse_args();cfg=load_config(args.config);df,rejected=cohort(cfg)
    if cfg['split_mode']=='patient':df=make_patient_split(df,cfg['seed'])
    validate_splits(df)
    if args.limit is not None:df=df.head(args.limit)
    root=Path(cfg['prepared_root']);probs=Path(cfg['probability_root'])
    missing=[id for id in df.image_id if not (probs/f'{id}.npz').exists()]
    print('Eligible:',len(df),'excluded:',len(rejected),'missing probability maps:',len(missing))
    print('Split counts:',pd.crosstab(df['split'],df.target).to_dict())
    print('Output:',root)
    if not args.execute:print('DRY RUN. Export probabilities first; then add --execute.');return
    if missing:raise FileNotFoundError(f'{len(missing)} missing probability maps; first: {missing[:5]}. Binary maps are never substituted.')
    prov=json.loads((probs/'provenance.json').read_text())
    if prov['models']!=cfg['expected_ensemble_models']:raise ValueError('Debug/subset ensemble is not the configured training ensemble')
    prob_signature=digest(prov)
    geometry={k:cfg[k] for k in ['retina_radius','global_size','od_size','vessel_size',
              'od_crop_radius_multiple','blur_sigma_radius_fraction','contrast_alpha']}
    geometry['preprocessing_sha256']=hashlib.sha256(Path(__file__).with_name('preprocessing.py').read_bytes()).hexdigest()
    root.mkdir(parents=True,exist_ok=True);(root/'inputs').mkdir(exist_ok=True)
    import fcntl
    with (root/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=root/'geometry.json'
        if meta.exists() and json.loads(meta.read_text())!=geometry:raise ValueError('Preprocessing changed; use a new prepared_root')
        save_json(meta,geometry)
        crop_tables={};records=[];quality=[]
        for row in tqdm(df.to_dict('records'),desc='Preparing aligned inputs'):
            id=row['image_id'];chunk=row['source_chunk']
            if chunk not in crop_tables:
                table=pd.read_csv(Path(cfg['automorph_root'])/chunk/'M0/crop_info.csv')
                table['image_id']=table.Name.map(lambda x:Path(x).stem);crop_tables[chunk]=table.set_index('image_id')
            crop=crop_tables[chunk].loc[id].to_dict()
            image=Path(cfg['project_root'])/'Data/Brset/images'/f'{id}.jpg'
            probability=probs/f'{id}.npz'
            with np.load(probability,allow_pickle=False) as data:
                if str(data['signature'].item())!=prob_signature or int(data['ensemble_models'])!=prov['models']:
                    raise ValueError(f'Wrong probability provenance: {id}')
                prob=data['probability'].astype(np.float32)
                src=Path(cfg['automorph_root'])/chunk/'M0/images'/f'{id}.png'
                if str(data['input_record'].item())!=digest(file_record(src)):raise ValueError(f'M0 changed: {id}')
            if prob.shape!=(912,912) or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:
                raise ValueError(f'Invalid probability: {id}')
            sign=digest({'geometry':geometry,'image':file_record(image),'probability':file_record(probability),
                         'crop':crop,'disc':{k:row[k] for k in ['disc_center_x','disc_center_y','disc_radius_px']}})
            out=root/'inputs'/f'{id}.npz'
            if out.exists():
                with np.load(out,allow_pickle=False) as old:
                    if str(old['signature'].item())!=sign:raise ValueError(f'Stale prepared sample: {id}; use a new prepared_root')
                    qc=json.loads(str(old['qc'].item()))
            else:
                rgb=cv2.imread(str(image))
                if rgb is None:raise FileNotFoundError(image)
                rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
                full,local,vessel,qc=normalize_inputs(rgb,prob,row,crop,cfg)
                temp=out.with_suffix('.tmp.npz')
                np.savez_compressed(temp,fundus=full,od=local,vessel=vessel,signature=sign,qc=json.dumps(qc))
                temp.replace(out)
            row['input_path']=str(out.resolve());records.append(row);quality.append({'image_id':id,**qc})
        manifest=pd.DataFrame(records)
        suffix='_pilot' if args.limit is not None else ''
        manifest.to_csv(root/f'manifest{suffix}.csv',index=False)
        pd.DataFrame(quality).to_csv(root/f'preprocessing_qc{suffix}.csv',index=False)
        rejected.to_csv(root/'excluded_inputs.csv',index=False)
        save_json(root/f'prepare_summary{suffix}.json',{'prepared':len(manifest),'excluded':len(rejected),
            'pilot':args.limit is not None,'exclusion_reasons':rejected.exclusion_reason.value_counts().to_dict(),
            'radius_sources':pd.DataFrame(quality).radius_source.value_counts().to_dict(),
            'split_counts':{s:g.target.value_counts().to_dict() for s,g in manifest.groupby('split')}})
        print('Prepared:',len(manifest),'manifest:',root/f'manifest{suffix}.csv')
        if suffix:print('Pilot only. Training requires the full manifest.csv.')

if __name__=='__main__':main()
