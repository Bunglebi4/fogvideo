import json,numpy as np
from proc import iou
P=lambda n: json.load(open(f'../data/profile_{n}.json'))
def q(a): a=np.array(a); return f"mean {a.mean():.1f} med {np.median(a):.1f} p95 {np.percentile(a,95):.1f}"
for n in ['S1','S2','S3']:
    r=P(n); m=[x for x in r if x['motion']]
    print(n,'motion',len(m)/len(r),'agree half',np.mean([x['motion']==x['motion_half'] for x in r]))
    print(' md',q([x['t_md'] for x in r]),'| half',q([x['t_md_half'] for x in r]))
    print(' hogroi',q([x['t_hog_roi'] for x in m]),'| nanoroi',q([x['t_nano_roi'] for x in m]))
    print(' roi frac',np.mean([x['roi_frac'] for x in m]),'roi kB',np.mean([x['roi_bytes'] for x in m])/1024,'full kB',np.mean([x['full_bytes'] for x in r])/1024)
    # ROI agreement half vs full
    ious=[iou(x['roi'],x['roi_half']) for x in m if x['roi_half']]
    print(' roi iou half/full',np.mean(ious))
r=P('S1')
print('full: s',q([x['t_s_full'] for x in r]),'nano',q([x['t_nano_full'] for x in r]),'hog',q([x['t_hog_full'] for x in r]))
def pr(key,thr=0.5,minh=0):
    tp=fp=fn=0
    for x in r:
        ref=[b for b in x['det_ref'] if b[3]-b[1]>=minh]; det=[b for b in x.get(key,[])]
        used=set()
        for d in sorted(det,key=lambda b:-b[4]):
            best=-1;bi=None
            for i,g in enumerate(ref):
                if i in used: continue
                v=iou(d,g)
                if v>best: best,bi=v,i
            if best>=thr: tp+=1; used.add(bi)
            else: fp+=1
        fn+=len(ref)-len(used)
    return tp,fp,fn, round(tp/(tp+fp+1e-9),3), round(tp/(tp+fn+1e-9),3)
print('nref',sum(len(x['det_ref']) for x in r), 'mean h',np.mean([b[3]-b[1] for x in r for b in x['det_ref']]))
for k in ['det_hog_roi','det_nano_roi','det_hog_full','det_nano_full']: print(k,pr(k))
