
import sys,json,cv2,numpy as np,shutil
from pathlib import Path
from PIL import Image
from pycocotools import mask as mu
from tqdm import tqdm
data,coco,manifest=map(Path,sys.argv[1:]); names=json.loads(manifest.read_text())['train']
dest=coco/'train'; dest.mkdir(parents=True,exist_ok=True)
classes=['background','wall','door','window','room']
r={'images':[],'annotations':[],'categories':[{'id':i,'name':classes[i],'supercategory':'architecture'} for i in range(1,5)],'info':{},'licenses':[]}
for i,n in enumerate(tqdm(names),1):
    fn=n+'.png'; ip=data/'train/images'/fn; mp=data/'train/masks'/fn
    with Image.open(ip) as im: assert im.size==(512,512)
    with Image.open(mp) as im: gt=np.asarray(im)
    assert gt.shape==(512,512) and np.isin(gt,range(5)).all(), n
    shutil.copy2(ip,dest/fn); r['images'].append(dict(id=i,file_name=fn,height=512,width=512))
    area=0
    for c in range(1,5):
        k,lab,stats,_=cv2.connectedComponentsWithStats((gt==c).astype(np.uint8),connectivity=4)
        for j in range(1,k):
            m=mu.encode(np.asfortranarray((lab==j).astype(np.uint8))); a=int(mu.area(m)); b=mu.toBbox(m).tolist(); m['counts']=m['counts'].decode('ascii'); area+=a
            r['annotations'].append(dict(id=len(r['annotations'])+1,image_id=i,category_id=c,segmentation=m,bbox=b,area=a,iscrowd=0))
    assert area==int((gt>0).sum()),n
assert len(r['images'])==500
(dest/'_annotations.coco.json').write_text(json.dumps(r))
print('COCO ready',len(r['annotations']))
