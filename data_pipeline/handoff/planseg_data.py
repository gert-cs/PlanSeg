"""Model-independent paired image/mask interface. No training or model setup."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import shutil
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

CLASSES = ('background','wall','door','window','room')
MEAN = (0.485,0.456,0.406)
STD = (0.229,0.224,0.225)
MODES = ('none','d4_random','d4_enumerated')

def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('schema_version')!=1 or tuple(manifest['classes'])!=CLASSES: raise ValueError('Wrong manifest schema or class map')
    rows=manifest['samples']
    if len(rows)!=5000 or len({r['id'] for r in rows})!=5000: raise ValueError('Manifest must identify all 5000 original plans')
    return manifest

def selected_records(manifest, split, policy=None):
    if split not in ('train','val','test'): raise ValueError('Use original train/val/test split')
    policy=policy or manifest['default_policy']
    if policy not in manifest['policies']: raise ValueError(f'Unknown policy: {policy}')
    return [r for r in manifest['samples'] if r['split']==split and not r['exclude'][policy]]

def paired_d4(image, mask, index):
    """8 distinct group operations: 4 CCW rotations × optional horizontal reflection."""
    if not 0<=index<8: raise ValueError('D4 index must be 0..7')
    k=index%4
    image=np.rot90(image,k,axes=(0,1));mask=np.rot90(mask,k,axes=(0,1))
    if index>=4: image=np.flip(image,axis=1);mask=np.flip(mask,axis=1)
    return np.ascontiguousarray(image),np.ascontiguousarray(mask)

class PlanSegDataset(Dataset):
    """Returns (CHW float32 RGB, HW int64 class IDs) by default.
    legacy_uint8_hwc preserves the old notebook's to_input(x) contract.
    get_numpy(index) gives HWC uint8 RGB, HW uint8 mask, and provenance metadata.
    """
    def __init__(self,manifest_path,data_root,split,policy=None,augmentation='none',image_format='float_chw',normalization='none'):
        self.manifest=load_manifest(manifest_path);self.root=Path(data_root);self.split=split
        self.policy=policy or self.manifest['default_policy'];self.records=selected_records(self.manifest,split,self.policy)
        if augmentation not in MODES: raise ValueError(f'Choose augmentation from {MODES}')
        if split!='train' and augmentation!='none': raise ValueError('Validation and test must stay unaugmented')
        if image_format not in ('float_chw','legacy_uint8_hwc'): raise ValueError('Unsupported image format')
        if normalization not in ('none','imagenet'): raise ValueError('Unsupported normalization')
        if image_format=='legacy_uint8_hwc' and normalization!='none': raise ValueError('Normalize once, in the old to_input function')
        self.augmentation=augmentation;self.image_format=image_format;self.normalization=normalization
        self.views_per_plan=8 if augmentation.startswith('d4_') else 1
        self.enumerated=augmentation.endswith('_enumerated')
    def __len__(self): return len(self.records)*(self.views_per_plan if self.enumerated else 1)
    def _indices(self,index):
        if not 0<=index<len(self): raise IndexError(index)
        if self.enumerated: return index//self.views_per_plan,index%self.views_per_plan
        return index,random.randrange(self.views_per_plan) if self.views_per_plan>1 else 0
    def sample_info(self,index):
        base=index//self.views_per_plan if self.enumerated else index
        if not 0<=base<len(self.records): raise IndexError(index)
        return dict(self.records[base])
    def get_numpy(self,index):
        base,view=self._indices(index);r=self.records[base]
        with Image.open(self.root/r['image']) as f: image=np.array(f.convert('RGB'),dtype=np.uint8)
        # Keep palette/grayscale class indices. Never convert a colored preview into a mask.
        with Image.open(self.root/r['mask']) as f: mask=np.array(f)
        if image.shape!=(512,512,3) or mask.shape!=(512,512): raise ValueError(f"Wrong pair shape: {r['id']}")
        if mask.dtype!=np.uint8 or not np.isin(mask,np.arange(5)).all(): raise ValueError(f"Mask must contain only uint8 IDs 0..4: {r['id']}")
        if self.augmentation.startswith('d4_'): image,mask=paired_d4(image,mask,view)
        return image,mask,{**r,'transform_index':view,'augmentation':self.augmentation}
    def __getitem__(self,index):
        image,mask,_=self.get_numpy(index)
        x=torch.from_numpy(np.ascontiguousarray(image))
        if self.image_format=='float_chw':
            x=x.permute(2,0,1).float().div_(255)
            if self.normalization=='imagenet': x=(x-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
        return x,torch.from_numpy(np.ascontiguousarray(mask)).long()

def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32;np.random.seed(seed);random.seed(seed)

def make_loaders(manifest_path,data_root,policy=None,train_augmentation='d4_random',batch_size=8,num_workers=2,seed=42,image_format='float_chw',normalization='none',pin_memory=None):
    """Independent loader generators; CPU is sufficient to build and use this interface."""
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    datasets={s:PlanSegDataset(manifest_path,data_root,s,policy,train_augmentation if s=='train' else 'none',image_format,normalization) for s in ('train','val','test')}
    loaders={}
    for j,(split,dataset) in enumerate(datasets.items()):
        generator=torch.Generator().manual_seed(seed+j)
        loaders[split]=DataLoader(dataset,batch_size=batch_size,shuffle=split=='train',num_workers=num_workers,worker_init_fn=seed_worker,generator=generator,pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,drop_last=False,persistent_workers=False)
    return datasets,loaders

def validate_files(manifest_path,data_root,policy=None,verify_hashes=False):
    manifest=load_manifest(manifest_path);root=Path(data_root);errors=[];total=0
    def check(row):
        problems=[]
        for field,hash_field in [('image','image_sha256'),('mask','mask_sha256')]:
            path=root/row[field]
            if not path.is_file(): problems.append(str(path));continue
            if verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest()!=row[hash_field]: problems.append('hash mismatch: '+str(path))
        return problems
    selected=[r for s in ('train','val','test') for r in selected_records(manifest,s,policy)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for problems in pool.map(check,selected): errors.extend(problems)
    if errors: raise ValueError(f'{len(errors)} missing/wrong files; first: {errors[:5]}')
    return {'checked_pairs':len(selected),'hashes_verified':verify_hashes}

def cache_selected(manifest_path,source_root,cache_root,policy=None):
    """Copy only original selected pairs to local SSD. Never materialize augmented copies."""
    manifest=load_manifest(manifest_path);source_root=Path(source_root);cache_root=Path(cache_root)
    if cache_root.resolve()==source_root.resolve(): raise ValueError('Use a separate cache folder')
    tasks=[(r[field],r[hash_field]) for s in ('train','val','test') for r in selected_records(manifest,s,policy) for field,hash_field in [('image','image_sha256'),('mask','mask_sha256')]]
    def copy(task):
        rel,expected=task;src=source_root/rel;dst=cache_root/rel
        if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest()!=expected:
            dst.parent.mkdir(parents=True,exist_ok=True);temp=dst.with_suffix('.copying');shutil.copyfile(src,temp)
            if hashlib.sha256(temp.read_bytes()).hexdigest()!=expected: temp.unlink();raise ValueError('Wrong source file: '+str(src))
            temp.replace(dst)
    with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(copy,tasks))
    return cache_root

def augmentation_budget(n_train,batch_size=8):
    return {mode:{'original_plans':n_train,'possible_views_per_plan':k,'possible_views':n_train*k,'samples_per_epoch':n_train*(k if mode.endswith('_enumerated') else 1),'steps_per_epoch':math.ceil(n_train*(k if mode.endswith('_enumerated') else 1)/batch_size)} for mode,k in [('none',1),('d4_random',8),('d4_enumerated',8)]}
