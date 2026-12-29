"""Stream AutoMorph ensemble sigmoid outputs; never reconstruct from binary PNGs."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import torch
from common import cohort,load_config,digest,file_record,save_json

def provenance(cfg,weights):
    model=Path(cfg['automorph_repo'])/'automorph/segment/binary/model.py'
    return {'format':'automorph_binary_mean_sigmoid_v1','models':len(weights),
            'weights':[{**file_record(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in weights],
            'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),
            'input':'existing M0 RGB, mean/std over red-channel-positive pixels',
            'shape':[912,912]}

def worker(cfg,ids,weights,device,signature):
    model_path=Path(cfg['automorph_repo'])/'automorph/segment/binary/model.py'
    spec=importlib.util.spec_from_file_location('automorph_binary_model',model_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    networks=[]
    for p in weights:
        net=module.Segmenter(input_channels=3,n_filters=32,n_classes=1,bilinear=False)
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        networks.append(net.eval().to(device))
    df,_=cohort(cfg);lookup=df.set_index('image_id');root=Path(cfg['probability_root'])
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        for id in ids:
            row=lookup.loc[id];src=Path(cfg['automorph_root'])/row.source_chunk/'M0/images'/f'{id}.png'
            record=file_record(src);out=root/f'{id}.npz'
            if out.exists():
                with np.load(out,allow_pickle=False) as old:
                    if str(old['signature'].item())!=signature or str(old['input_record'].item())!=digest(record):
                        raise ValueError(f'Stale probability: {out}; choose a new probability_root')
                print('Resume probability',id,flush=True);continue
            image=np.asarray(Image.open(src).convert('RGB'),dtype=np.float32)
            pixels=image[image[...,0]>0]
            if not len(pixels):raise ValueError(f'Empty M0: {id}')
            mean=pixels.mean(axis=0);std=pixels.std(axis=0)
            if np.any(std<=0):raise ValueError(f'Zero channel variance: {id}')
            # Match the original AutoMorph binary preprocessing, including black pixels.
            tensor=torch.from_numpy(((image-mean)/std).transpose(2,0,1)).unsqueeze(0).to(device)
            prediction=torch.zeros((1,1,912,912),device=device)
            for net in networks:prediction+=torch.sigmoid(net(tensor))
            prob=(prediction/len(networks))[0,0].cpu().numpy()
            if not np.isfinite(prob).all():raise ValueError(f'Nonfinite probability: {id}')
            temp=out.with_suffix('.tmp.npz')
            np.savez_compressed(temp,probability=prob.astype(np.float16),image_id=id,
                                signature=signature,input_record=digest(record),ensemble_models=len(networks))
            temp.replace(out);print('Saved probability',id,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    p.add_argument('--execute',action='store_true');p.add_argument('--device',default='cuda')
    p.add_argument('--limit',type=int);p.add_argument('--max-models',type=int,help='Debug only; use a separate output root')
    p.add_argument('--images-per-worker',type=int,default=20)
    p.add_argument('--worker-timeout',type=float,default=1800)
    p.add_argument('--worker-ids',nargs='+',help=argparse.SUPPRESS)
    args=p.parse_args();cfg=load_config(args.config)
    weights=sorted((Path(cfg['automorph_repo'])/'automorph/segment/binary/model_weights').glob('*.pth'))
    if len(weights)!=10:raise ValueError(f'Expected 10 local AutoMorph weights, found {len(weights)}; no automatic download')
    if args.max_models:
        if not 1<=args.max_models<=10:raise ValueError('max-models must be 1..10')
        weights=weights[:args.max_models]
    if args.worker_ids:
        prov=provenance(cfg,weights);worker(cfg,args.worker_ids,weights,args.device,digest(prov));return
    df,rejected=cohort(cfg)
    if args.limit is not None:df=df.head(args.limit)
    print('Eligible:',len(df),'excluded:',len(rejected),'ensemble:',len(weights),'device:',args.device,flush=True)
    print('Output:',cfg['probability_root'],flush=True)
    if not args.execute:print('DRY RUN. Add --execute to export real probabilities.');return
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check nvidia-smi and CUDA in this Python. For a small debug pilot use --device cpu.')
    if args.images_per_worker<1 or args.worker_timeout<=0:raise ValueError('Positive worker size/timeout required')
    root=Path(cfg['probability_root']);root.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (root/'.export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prov=provenance(cfg,weights);signature=digest(prov);meta=root/'provenance.json'
        if meta.exists() and digest(__import__('json').loads(meta.read_text()))!=signature:
            raise ValueError('Probability provenance changed; use a new probability_root')
        save_json(meta,prov)
        pending=[]
        for row in df.itertuples():
            out=root/f'{row.image_id}.npz'
            if not out.exists():pending.append(row.image_id);continue
            src=Path(cfg['automorph_root'])/row.source_chunk/'M0/images'/f'{row.image_id}.png'
            with np.load(out,allow_pickle=False) as old:
                if str(old['signature'].item())!=signature or str(old['input_record'].item())!=digest(file_record(src)):
                    raise ValueError(f'Stale probability: {out}')
        print('Pending:',len(pending),flush=True)
        for offset in range(0,len(pending),args.images_per_worker):
            ids=pending[offset:offset+args.images_per_worker]
            for attempt in range(2):
                command=[sys.executable,str(Path(__file__).resolve()),'--config',str(Path(args.config).resolve()),
                         '--device',args.device,'--worker-ids',*ids]
                if args.max_models:command+=['--max-models',str(args.max_models)]
                env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','NUMBA_NUM_THREADS':'1'}
                proc=subprocess.Popen(command,env=env,start_new_session=True)
                try:
                    code=proc.wait(timeout=args.worker_timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,9);proc.wait(timeout=10)
                    if attempt==0:print('Timed-out worker killed; retrying once',flush=True);continue
                    raise RuntimeError('Probability worker timed out twice; completed files preserved')
                except BaseException:
                    # Ctrl+C must not leave an independent inference worker alive.
                    try:os.killpg(proc.pid,9)
                    except ProcessLookupError:pass
                    proc.wait(timeout=10)
                    raise
                if code:raise RuntimeError(f'Probability worker failed with exit {code}; completed files preserved')
                break
        print('Probability export completed for requested cohort.',flush=True)

if __name__=='__main__':main()
