"""Evaluate a frozen checkpoint on every test frame, including empty-mask groups."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.blindspot.segformer_risk import load_checkpoint, model_from_checkpoint
from src.datasets.occlusion_dataset import OcclusionDataset


FIELDS = ['pixels', 'risk_pixels', 'absolute_error', 'risk_error', 'background_error',
          'target_sum', 'tp', 'tn', 'fp', 'fn', 'predicted_positive_pixels', 'target_positive_pixels']


def frame_statistics(pred, target, threshold):
    """One row per frame; continuous support is GT>0, binary labels use fixed threshold."""
    if pred.shape != target.shape or not torch.isfinite(pred).all():
        raise ValueError('Prediction shape/finite check failed')
    pred = pred.flatten(1)
    target = target.flatten(1)
    error = (pred-target).abs()
    support = target > 0
    pb, tb = pred >= threshold, target >= threshold
    return torch.stack([
        torch.full_like(error[:, 0], target.shape[1]), support.sum(1), error.sum(1),
        (error*support).sum(1), (error*~support).sum(1), target.sum(1),
        (pb & tb).sum(1), (~pb & ~tb).sum(1), (pb & ~tb).sum(1), (~pb & tb).sum(1),
        pb.sum(1), tb.sum(1),
    ], dim=1).double().cpu().numpy()


class Accumulator:
    def __init__(self):
        self.sums = {name: np.zeros(len(FIELDS), dtype=np.float64) for name in ('all','empty','nonempty')}
        self.counts = dict.fromkeys(self.sums, 0)
        self.presence_correct = dict.fromkeys(self.sums, 0)

    def add(self, rows, nonempty):
        for row, positive in zip(rows, nonempty):
            group = 'nonempty' if positive else 'empty'
            correct = bool(row[FIELDS.index('predicted_positive_pixels')] > 0) == bool(positive)
            for name in ('all',group):
                self.sums[name] += row
                self.counts[name] += 1
                self.presence_correct[name] += int(correct)

    def result(self):
        output = {}
        for name, values in self.sums.items():
            d = dict(zip(FIELDS, map(float, values)))
            n = self.counts[name]
            pixels, risk = d['pixels'], d['risk_pixels']
            bg = pixels-risk
            tp,tn,fp,fn = [d[k] for k in ('tp','tn','fp','fn')]
            components = ([d['risk_error']/risk] if risk else []) + ([d['background_error']/bg] if bg else [])
            zero_components = ([d['target_sum']/risk] if risk else []) + ([0.] if bg else [])
            output[name] = {
                'frames':n, 'pixel_accuracy':(tp+tn)/pixels if pixels else None,
                'presence_accuracy':self.presence_correct[name]/n if n else None,
                'presence_correct_frames':self.presence_correct[name],
                'mae':d['absolute_error']/pixels if pixels else None,
                'risk_mae':d['risk_error']/risk if risk else None,
                'background_mae':d['background_error']/bg if bg else None,
                'balanced_mae':sum(components)/len(components) if components else None,
                'zero_baseline_balanced_mae':sum(zero_components)/len(zero_components) if zero_components else None,
                'precision':tp/(tp+fp) if tp+fp else 0.,
                'recall':tp/(tp+fn) if tp+fn else 0.,
                'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                'iou':tp/(tp+fp+fn) if tp+fp+fn else 0.,
                'zero_baseline_pixel_accuracy':1-d['target_positive_pixels']/pixels if pixels else None,
                'zero_baseline_presence_accuracy':(self.counts['empty']/n if name=='all' else float(name=='empty')) if n else None,
                'counts':{k:int(d[k]) for k in ('pixels','risk_pixels','tp','tn','fp','fn')},
            }
        groups = [output[g] for g in ('empty','nonempty') if output[g]['frames']]
        output['equal_group_average'] = {k:sum(g[k] for g in groups)/len(groups) for k in ('pixel_accuracy','presence_accuracy')}
        return output


def save_example(path, rgb, target, pred, threshold, frame_id):
    # Diagnostic plots use the same fixed 0..0.5 heat scale for GT and prediction.
    rgb = rgb.transpose(1,2,0)
    def heat(values):
        t=np.clip(values/0.5,0,1)
        return np.stack([t, np.sqrt(t), 0.3*(1-t)*(t>0)],axis=-1)
    binary=np.zeros((*target.shape,3),dtype=np.float32)
    p,t=pred>=threshold,target>=threshold
    binary[p&t]=[0,1,0]
    binary[p&~t]=[1,0,0]
    binary[~p&t]=[0,0.4,1]
    canvas=Image.new('RGB',(1536,270),'white')
    draw=ImageDraw.Draw(canvas)
    labels=['RGB','GT (heat scale 0-0.5)','Prediction (heat scale 0-0.5)','TP green / FP red / FN blue']
    for i,(arr,label) in enumerate(zip([rgb,heat(target),heat(pred),binary],labels)):
        tile=Image.fromarray((np.clip(arr,0,1)*255).astype(np.uint8)).resize((384,216))
        canvas.paste(tile,(i*384,24))
        draw.text((i*384+4,4),label,fill='black')
    draw.text((4,247),frame_id,fill='black')
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--num-workers',type=int,default=8)
    p.add_argument('--expected-count',type=int,default=7047)
    args=p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()): raise FileExistsError(args.out_dir)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'examples').mkdir()
    ckpt=load_checkpoint(args.checkpoint)
    threshold=float(ckpt['config']['metric_threshold'])
    model,name=model_from_checkpoint(ckpt)
    model=model.to(args.device).eval()
    size=tuple(ckpt['preprocessing']['image_size'])
    dataset=OcclusionDataset(args.data_root,'test')
    assert len(dataset)==args.expected_count,(len(dataset),args.expected_count)
    manifest={r['file']:r for r in map(json.loads,(args.data_root/'manifests/test.jsonl').read_text().splitlines())}
    assert set(manifest)=={p.relative_to(args.data_root).as_posix() for p in dataset.paths}
    rng=random.Random(42)
    selected={}
    for empty,count in [(True,4),(False,8)]:
        group=[k for k,v in manifest.items() if v['empty']==empty]
        for path in rng.sample(sorted(group),min(count,len(group))): selected[path]='empty' if empty else 'nonempty'
    (args.out_dir/'example_selection.json').write_text(json.dumps(selected,indent=2))
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,
                      pin_memory=str(args.device).startswith('cuda'),persistent_workers=args.num_workers>0)
    acc={key:Accumulator() for key in ('original_resolution','training_resolution')}
    started=time.time()
    with (args.out_dir/'per_frame.csv').open('w',newline='') as handle, torch.inference_mode():
        writer=csv.DictWriter(handle,fieldnames=['file','group','pixel_accuracy','presence_correct','mae','gt_peak','pred_peak']+FIELDS)
        writer.writeheader()
        for batch in tqdm(loader,desc='test all frames',mininterval=10):
            # CPU resize matches the validation dataset preprocessing exactly.
            rgb,target=batch['pixel_values'],batch['labels']
            small_rgb=F.interpolate(rgb,size=size,mode='bilinear',align_corners=False,antialias=True).clamp_(0,1)
            small_gt=F.interpolate(target,size=size,mode='bilinear',align_corners=False,antialias=True).clamp_(0,1)
            target=target.to(args.device,non_blocking=True)
            pred=model(rgb.to(args.device,non_blocking=True)).sigmoid()
            low_pred=model(small_rgb.to(args.device,non_blocking=True)).sigmoid()
            native=frame_statistics(pred,target,threshold)
            low=frame_statistics(low_pred,small_gt.to(args.device,non_blocking=True),threshold)
            positive=native[:,FIELDS.index('risk_pixels')]>0
            acc['original_resolution'].add(native,positive)
            acc['training_resolution'].add(low,positive)
            peaks=torch.stack([target.flatten(1).amax(1),pred.flatten(1).amax(1)],1).cpu().numpy()
            for i,path in enumerate(batch['path']):
                key=Path(path).relative_to(args.data_root).as_posix()
                assert manifest[key]['empty']==(not bool(positive[i])),key
                raw=dict(zip(FIELDS,map(float,native[i])))
                writer.writerow({'file':key,'group':'nonempty' if positive[i] else 'empty',
                    'pixel_accuracy':(raw['tp']+raw['tn'])/raw['pixels'],
                    'presence_correct':int((raw['predicted_positive_pixels']>0)==positive[i]),
                    'mae':raw['absolute_error']/raw['pixels'],'gt_peak':float(peaks[i,0]),'pred_peak':float(peaks[i,1]),**raw})
                if key in selected:
                    save_example(args.out_dir/'examples'/(selected[key]+'_'+Path(key).stem+'.jpg'),
                                 rgb[i].numpy(),target[i,0].cpu().numpy(),pred[i,0].cpu().numpy(),threshold,key)
            handle.flush()
    result={'split':'test','frames':len(dataset),'checkpoint':str(args.checkpoint),
            'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'checkpoint_epoch':ckpt['epoch'],'model':name,'training_image_size':size,
            'threshold':threshold,'threshold_source':'saved training config; no test tuning',
            'group_definition':'original GT has any pixel > 0 => nonempty',
            'pixel_accuracy_definition':'prediction >= threshold equals GT >= threshold, aggregated over pixels',
            'presence_accuracy_definition':'any prediction pixel >= threshold matches any original GT pixel > 0; no minimum area filter',
            'undefined_precision_recall_f1_iou':'0 when denominator is zero',
            'seconds':time.time()-started,'torch_version':str(torch.__version__),
            **{k:v.result() for k,v in acc.items()}}
    (args.out_dir/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
