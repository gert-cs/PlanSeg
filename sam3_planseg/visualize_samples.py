import sys,json,time,random,csv
from pathlib import Path
import torch,numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sam3.model_builder import build_sam3_image_model
from sam3.planseg_lora import build_lora_model
from sam3.model.sam3_image_processor import Sam3Processor
root,out,base=map(Path,sys.argv[1:4])
vis=out/'qualitative'; vis.mkdir(exist_ok=True)
selection=json.loads((out/'selection.json').read_text())
classes=['background','wall','door','window','room']
colors=np.array([[255,255,255],[214,72,72],[52,110,220],[40,160,100],[190,215,240]],dtype=np.uint8)
names=json.loads((out/'splits.json').read_text())['test']
def style(n):
    return 'scanned' if n.startswith('high_quality_architectural') else 'clean' if n.startswith('high_quality') else 'colorful' if n.startswith('colorful') else 'other'
rng=random.Random(42)
chosen=[n for s in ('clean','scanned','colorful') for n in rng.sample(sorted(n for n in names if style(n)==s),3)]
# Optional: replace chosen with exact names from the test manifest.
if len(sys.argv)>4: chosen=sys.argv[4:]
assert set(chosen)<=set(names)
print('Selected:',chosen,flush=True)
kwargs=dict(device='cpu',checkpoint_path=str(base),load_from_HF=False,eval_mode=True,enable_segmentation=True,enable_inst_interactivity=False)
def load(epoch,threshold):
    if epoch:
        model=build_lora_model(rank=16,alpha=32,**kwargs)
        raw=torch.load(out/'training_runpod/checkpoints'/f'checkpoint_{epoch}.pt',map_location='cpu',weights_only=False)
        assert raw['epoch']==epoch
        model.load_state_dict({k.removeprefix('module.'):v for k,v in raw['model'].items()},strict=True)
        del raw
    else: model=build_sam3_image_model(**kwargs)
    model=model.cuda().eval()
    return model,Sam3Processor(model,resolution=1008,device='cuda',confidence_threshold=threshold)
@torch.inference_mode()
def predict(proc,im,t):
    w,h=im.size
    torch.cuda.synchronize(); start=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        state=proc.set_image(im)
        best=torch.zeros((h,w),device='cuda'); labels=torch.zeros((h,w),device='cuda',dtype=torch.long)
        for c,prompt in enumerate(classes[1:],1):
            state=proc.set_text_prompt(prompt,state)
            masks=state['masks'].reshape(-1,h,w); scores=state['scores'].float().reshape(-1)
            if scores.numel():
                score=(masks*scores[:,None,None]).amax(dim=0); keep=score>best; labels=torch.where(keep,c,labels); best=torch.maximum(best,score)
        pred=torch.where(best>=t,labels,0).cpu().numpy().astype(np.uint8)
    torch.cuda.synchronize()
    return pred,time.perf_counter()-start
preds={}; timings={}
for method in ('zero_shot','lora'):
    r=selection[method]; model,proc=load(r['epoch'],r['threshold'])
    warm=json.loads((out/'splits.json').read_text())['val'][0]
    with Image.open(root/'val/images'/f'{warm}.png') as im: predict(proc,im.convert('RGB'),r['threshold'])
    for n in chosen:
        with Image.open(root/'test/images'/f'{n}.png') as im: pred,sec=predict(proc,im.convert('RGB'),r['threshold'])
        preds[method,n]=pred; timings[method,n]=sec
    del proc,model; torch.cuda.empty_cache()
def metrics(gt,p):
    cm=np.bincount((5*gt.astype(np.int64)+p).ravel(),minlength=25).reshape(5,5)
    tp=cm.diagonal(); den=cm.sum(0)+cm.sum(1); union=den-tp
    iou=np.divide(tp,union,out=np.full(5,np.nan),where=union!=0); dice=np.divide(2*tp,den,out=np.full(5,np.nan),where=den!=0)
    return float(np.nanmean(iou[1:])),float(np.nanmean(dice[1:])),iou,dice
rows=[]
for n in chosen:
    im=np.array(Image.open(root/'test/images'/f'{n}.png').convert('RGB')); gt=np.array(Image.open(root/'test/masks'/f'{n}.png'))
    z=preds['zero_shot',n]; p=preds['lora',n]
    assert gt.shape==p.shape==z.shape and np.isin(gt,range(5)).all()
    for m,q in [('zero_shot',z),('lora',p)]:
        a,b,i,d=metrics(gt,q); rows.append(dict(name=n,style=style(n),method=m,miou=a,dice=b,seconds=timings[m,n],**{f'{c}_iou':i[j] for j,c in enumerate(classes[1:],1)},**{f'{c}_dice':d[j] for j,c in enumerate(classes[1:],1)}))
        Image.fromarray(q).save(vis/f'{n}_{m}_labels.png')
    a,b,_,_=metrics(gt,p); az,bz,_,_=metrics(gt,z)
    overlay=im.copy(); fg=p>0; overlay[fg]=(0.45*im[fg]+0.55*colors[p[fg]]).astype(np.uint8)
    err=np.full_like(im,245); err[gt!=p]=[220,35,50]
    fig,axes=plt.subplots(1,6,figsize=(18,4.1))
    for ax,x,title in zip(axes,[im,colors[gt],colors[z],colors[p],overlay,err],['Original','Ground truth',f'Zero-shot | IoU {az:.1%}',f'LoRA | IoU {a:.1%}','LoRA overlay','Error map']):
        ax.imshow(x); ax.set_title(title,fontsize=10); ax.axis('off')
    fig.suptitle(f'{n}  |  LoRA Dice {b:.1%}  |  {timings["lora",n]*1000:.0f} ms',fontsize=12)
    fig.legend(handles=[Patch(facecolor=colors[j]/255,label=c,edgecolor='#999') for j,c in enumerate(classes)],loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=[0,.08,1,.91]); fig.savefig(vis/f'{n}_comparison.png',dpi=220,bbox_inches='tight'); plt.close(fig)
    print(n, f'LoRA mIoU={a:.4f} Dice={b:.4f}',flush=True)
with open(vis/'single_image_metrics.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('Saved to',vis)
