
import sys,yaml
from pathlib import Path
src,dst,out,coco,base,repo=map(Path,sys.argv[1:]); cfg=yaml.safe_load(src.read_text()); t=cfg['trainer']; s=cfg['scratch']
t['_target_']='sam3.planseg_lora.LoRATrainer'
t['model'].update(_target_='sam3.planseg_lora.build_lora_model',rank=16,alpha=32,device='cpu',checkpoint_path=str(base),load_from_HF=False,eval_mode=False)
cfg['paths'].update(experiment_log_dir=str(out),roboflow_vl_100_root=str(coco.parent),bpe_path=str(repo/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'))
t['data']['train']['dataset'].update(img_folder=str(coco/'train'),ann_file=str(coco/'train/_annotations.coco.json'))
t['data'].pop('val',None)
if isinstance(t.get('meters'),dict): t['meters'].pop('val',None)
t['optim'].update(optimizer={'_target_':'torch.optim.AdamW','lr':1e-4,'weight_decay':0.01},options=None,param_group_modifiers=None)
t.setdefault('distributed',{}).update(find_unused_parameters=True,static_graph=False)
t.update(mode='train_only',max_epochs=10,skip_first_val=True,val_epoch_freq=100,seed_value=42,skip_saving_ckpts=False)
# Native trainer will save rolling every epoch and named snapshots at 5,10.
t['checkpoint'].update(save_dir=str(out/'checkpoints'),save_freq=5,save_list=[5,10],resume_from=None,skip_saving_parameters=[],save_best_meters=None)
t['logging'].update(log_freq=20,log_scalar_frequency=20)
cfg['launcher'].update(num_nodes=1,gpus_per_node=1,experiment_log_dir=str(out))
cfg['submitit']['use_cluster']=False; cfg['submitit'].pop('job_array',None)
assert s['resolution']==1008 and s['train_batch_size']==1 and t['optim']['amp']['amp_dtype']=='bfloat16'
dst.write_text('# @package _global_\n'+yaml.safe_dump(cfg,sort_keys=False))
