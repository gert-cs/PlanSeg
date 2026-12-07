
import sys,json,time,torch,numpy as np
from pathlib import Path
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.planseg_lora import build_lora_model
from sam3.model.sam3_image_processor import Sam3Processor
from tqdm import tqdm
root,out,base=map(Path,sys.argv[1:4]); phase=sys.argv[4]; epoch=int(sys.argv[5]); thresholds=list(map(float,sys.argv[6:]))
assert phase in ('val','test')
kwargs=dict(device='cpu',checkpoint_path=str(base),load_from_HF=False,eval_mode=True,enable_segmentation=True,enable_inst_interactivity=False)
if epoch:
    model=build_lora_model(rank=16,alpha=32,**kwargs)
    raw=torch.load(out/'training_runpod/checkpoints'/f'checkpoint_{epoch}.pt',map_location='cpu',weights_only=False)
    assert raw['epoch']==epoch
    model.load_state_dict({k.removeprefix('module.'):v for k,v in raw['model'].items()},strict=True)
    del raw
else: model=build_sam3_image_model(**kwargs)
model=model.cuda().eval(); proc=Sam3Processor(model,resolution=1008,device='cuda',confidence_threshold=min(thresholds))
names=json.loads((out/'splits.json').read_text())[phase]; classes=['background','wall','door','window','room']; cm={t:torch.zeros(25,device='cuda',dtype=torch.int64) for t in thresholds}
# Warmup on validation image only; excluded from timing and metrics.
with Image.open(root/'val/images'/(json.loads((out/'splits.json').read_text())['val'][0]+'.png')) as im:
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        st=proc.set_image(im.convert('RGB')); proc.set_text_prompt('wall',st)
del st; torch.cuda.synchronize(); start=time.perf_counter()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for n in tqdm(names,desc=f'{phase} epoch {epoch}'):
        with Image.open(root/phase/'images'/(n+'.png')) as im: state=proc.set_image(im.convert('RGB'))
        with Image.open(root/phase/'masks'/(n+'.png')) as im: gt=np.array(im,dtype=np.int64)
        assert gt.shape==(512,512) and np.isin(gt,range(5)).all(),n
        gt=torch.as_tensor(gt,device='cuda'); best=torch.zeros((512,512),device='cuda'); labels=torch.zeros_like(gt)
        for c,prompt in enumerate(classes[1:],1):
            state=proc.set_text_prompt(prompt,state); masks=state['masks'].reshape(-1,512,512); scores=state['scores'].float().reshape(-1)
            if scores.numel():
                score=(masks*scores[:,None,None]).amax(dim=0); keep=score>best; labels=torch.where(keep,c,labels); best=torch.maximum(best,score)
        for t in thresholds:
            pred=torch.where(best>=t,labels,0); cm[t]+=torch.bincount((5*gt+pred).flatten(),minlength=25)
        del state
    torch.cuda.synchronize()
elapsed=time.perf_counter()-start
for t,m in cm.items():
    a=m.reshape(5,5).cpu().numpy(); tp=a.diagonal(); union=a.sum(0)+a.sum(1)-tp; denom=a.sum(0)+a.sum(1)
    iou=np.divide(tp,union,out=np.zeros(5,float),where=union!=0); dice=np.divide(2*tp,denom,out=np.zeros(5,float),where=denom!=0)
    result=dict(split=phase,epoch=epoch,threshold=t,n=len(names),iou=dict(zip(classes,iou.tolist())),dice=dict(zip(classes,dice.tolist())),miou=float(iou[1:].mean()),mean_dice=float(dice[1:].mean()),pixel_accuracy=float(tp.sum()/a.sum()),seconds=elapsed,fps=len(names)/elapsed,confusion_matrix=a.tolist())
    path=out/f'{phase}_epoch{epoch}_threshold{t}.json'; path.write_text(json.dumps(result,indent=2)); print(json.dumps(result))
