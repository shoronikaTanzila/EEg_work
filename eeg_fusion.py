# %%
import os, random, warnings, glob, copy, json, time
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.signal import stft
from PIL import Image
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_fscore_support, roc_auc_score, roc_curve, auc)
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import joblib

SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch',torch.__version__,'device:',device)
if device.type=='cpu': warnings.warn('Enable Kaggle GPU for training.')


# Both original Kaggle inputs (attach shoronika/new-dataset-for-eeg via Add Input)
DATASET_1D_PATH = Path('/kaggle/input/datasets/shoronika/new-dataset-for-eeg/EEG_DATASET/Epileptic Seizure Recognition.csv')
DATASET_2D_PATH = Path('/kaggle/input/datasets/shoronika/new-dataset-for-eeg/EEG_DATASET/finaldata_3class')
GROUP_COLUMN = None  # Set only to a verified patient/recording identifier.
ALLOW_EXPLORATORY_ROW_SPLIT = True  # Explicitly exploratory; not patient-independent.
RUN_ORIGINAL_FOLDER_BENCHMARK = True
ORIGINAL_GROUP_MANIFEST = None  # Optional CSV: relative_path,group_id (verified provenance).
VERIFY_FOLDER_RECORDING_IDS = False  # Set True only after validating filename provenance.
BATCH=64
NUM_WORKERS=0 # Kaggle robust default
IMG_SIZE=64
BASELINE_EPOCHS=25
FUSION_HEAD_EPOCHS=12
FUSION_FINETUNE_EPOCHS=30
ORIGINAL_EPOCHS=15
PATIENCE=8
CLASS_NAMES=['Other EEG groups (y=3,4,5)', 'Seizure EEG (y=1)', 'Tumor-region EEG (y=2)']
WORK=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data/eeg_work')
WORK.mkdir(parents=True,exist_ok=True)

# %%
# Resolve both datasets before any training; support alternate Kaggle mount layouts.
root=Path('/kaggle/input') if Path('/kaggle/input').exists() else Path('/mnt/data')
def resolve_input(preferred, name, directory=False):
    valid=lambda p: p.is_dir() if directory else p.is_file()
    if valid(preferred): return preferred
    matches=sorted(p for p in root.rglob(name) if valid(p))
    if len(matches)==1: return matches[0]
    if len(matches)>1: raise ValueError(f'Multiple matches for {name}: {matches}; set exact path.')
    raise FileNotFoundError(f'{name} not found. Attach https://www.kaggle.com/datasets/shoronika/new-dataset-for-eeg via Add Input.')
csv_path=resolve_input(DATASET_1D_PATH, 'Epileptic Seizure Recognition.csv')
original_root=resolve_input(DATASET_2D_PATH, 'finaldata_3class', True)
print('1D dataset:',csv_path)
print('2D dataset:',original_root)
print('2D class folders:',sorted(p.name for p in original_root.iterdir() if p.is_dir()))
df=pd.read_csv(csv_path)
feature_cols=sorted([c for c in df if c.startswith('X') and c[1:].isdigit()], key=lambda c:int(c[1:]))
if 'y' not in df or not feature_cols: raise ValueError('Expected columns X1...Xn and y.')
X_raw=df[feature_cols].to_numpy(np.float32)
y_orig=pd.to_numeric(df.y,errors='raise').to_numpy()
if not np.isfinite(X_raw).all(): raise ValueError('NaN/Inf in EEG CSV features; clean before training.')
if not set(np.unique(y_orig)).issubset({1,2,3,4,5}): raise ValueError('Unexpected labels; inspect mapping.')
label_map={1:1,2:2,3:0,4:0,5:0}
y=np.array([label_map[int(v)] for v in y_orig],np.int64)
print('CSV:',csv_path,'Shape:',X_raw.shape)
print('Original y:',Counter(y_orig),'3-class y:',Counter(y))

# Audit exact duplicate waveforms before splitting; never silently discard conflicting labels.
import hashlib
hashes=np.array([hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X_raw])
if len(set(hashes)) != len(hashes):
    raise ValueError('Exact duplicate signals detected; audit labels and provenance and deduplicate or group before proceeding.')
# 70/15/15 split before scaler fitting, group-aware when real IDs are present
ids=np.arange(len(y))
def grouped_partition(ids, labels, groups):
    for attempt in range(200):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SEED+2*attempt).split(ids,labels,groups))
        x,z=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=SEED+2*attempt+1).split(a,labels[a],groups[a]))
        parts=(ids[a[x]],ids[a[z]],ids[b])
        if all(set(labels[np.searchsorted(ids,p)])=={0,1,2} for p in parts): return parts
    raise ValueError('No group-disjoint split with all classes found; inspect recording IDs and class coverage.')

if GROUP_COLUMN:
    if GROUP_COLUMN not in df: raise ValueError(f'Missing GROUP_COLUMN {GROUP_COLUMN}')
    if df[GROUP_COLUMN].isna().any(): raise ValueError('Missing group IDs')
    g=df[GROUP_COLUMN].astype(str).str.strip().to_numpy()
    if any(not x for x in g) or len(set(g))==len(g): raise ValueError('Invalid group IDs: use verified repeated subject/recording IDs')
    tr,va,te=grouped_partition(ids,y,g)
    assert not (set(g[tr]) & set(g[va]) or set(g[tr]) & set(g[te]) or set(g[va]) & set(g[te]))
else:
    if not ALLOW_EXPLORATORY_ROW_SPLIT: raise ValueError('Verified group IDs required; set GROUP_COLUMN or explicitly opt into exploratory row split.')
    warnings.warn('Row-level stratified split: NOT proven patient/recording-independent!')
    trval,te=train_test_split(ids,test_size=.15,random_state=SEED,stratify=y)
    tr,va=train_test_split(trval,test_size=.15/.85,random_state=SEED,stratify=y[trval])
assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
for ix in (tr,va,te):
    if set(y[ix]) != {0,1,2}: raise ValueError('Split missing a class; revise group split before training.')
    assert len(ix)>0
assert not (set(hashes[tr])&set(hashes[va]) or set(hashes[tr])&set(hashes[te]) or set(hashes[va])&set(hashes[te]))
np.savez(WORK/'split_indices.npz',train=tr,val=va,test=te)
(WORK/'split_audit.json').write_text(json.dumps({'seed':SEED,'group_column':GROUP_COLUMN,'exploratory':not bool(GROUP_COLUMN),'exact_duplicate_count':int(len(hashes)-len(set(hashes))),'sizes':[len(tr),len(va),len(te)],'csv_sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest()},indent=2))
scaler=StandardScaler()
Xtr=scaler.fit_transform(X_raw[tr]).astype(np.float32)
Xva=scaler.transform(X_raw[va]).astype(np.float32)
Xte=scaler.transform(X_raw[te]).astype(np.float32)
ytr,yva,yte=y[tr],y[va],y[te]
joblib.dump(scaler,WORK/'csv_train_only_scaler.joblib')
print('Train/Val/Test:',len(tr),len(va),len(te), 'length:',len(feature_cols))
for k,v in [('train',ytr),('val',yva),('test',yte)]:print(k,Counter(v))

# %%
def signal_to_image(sig, out_size=IMG_SIZE):
    sig=np.asarray(sig,dtype=np.float32).ravel()
    if len(sig)<2: raise ValueError('EEG signal too short for STFT')
    n=min(64,len(sig))
    _,_,z=stft(sig,fs=1.0,nperseg=n,noverlap=n//2,boundary=None)
    spec=np.log1p(np.abs(z))
    lo,hi=float(np.min(spec)),float(np.max(spec))
    norm=(spec-lo)/(hi-lo+1e-8)
    im=Image.fromarray(np.uint8(np.clip(norm*255,0,255))).resize((out_size,out_size),Image.Resampling.BILINEAR)
    return np.asarray(im,dtype=np.uint8)

fig,axes=plt.subplots(2,2,figsize=(12,8))
counts=np.bincount(ytr,minlength=3)
axes[0,0].bar(range(3),counts);axes[0,0].set_xticks(range(3),['Other','Seizure','Tumor-region']);axes[0,0].set_title('Training class distribution')
for lab in range(3):
    sample=Xtr[ytr==lab][:80].ravel()
    axes[0,1].hist(sample,bins=50,alpha=.42,label=CLASS_NAMES[lab],density=True)
axes[0,1].legend(fontsize=8);axes[0,1].set_title('Signal amplitude histogram (train only)')
for lab in range(3):
    axes[1,0].plot(Xtr[np.where(ytr==lab)[0][0]],alpha=.8,label=CLASS_NAMES[lab])
axes[1,0].legend(fontsize=8);axes[1,0].set_title('Example waveforms (train only)')
axes[1,1].imshow(signal_to_image(Xtr[0]),aspect='auto',origin='lower',cmap='magma')
axes[1,1].set_title('STFT from exactly the same CSV row')
plt.tight_layout();plt.show()

# %%
# Spectrograms are generated from corresponding standardized signal rows, cached as uint8.
# Do NOT use a random image from the original folder: that would not be a valid sample pair.
class PairedEEG(Dataset):
    def __init__(self, signals, labels, aug=False):
        self.x=np.asarray(signals,np.float32)
        self.y=np.asarray(labels,np.int64)
        self.aug=aug
        self.images=np.stack([signal_to_image(row) for row in self.x])
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        sig=self.x[i].copy()
        img=self.images[i].astype(np.float32)[None]/255.
        if self.aug:
            # Augment both modalities from the SAME augmented waveform.
            # Spectrogram cannot remain unchanged when waveform is perturbed.
            if np.random.rand() < 0.5:
                sig = sig * np.float32(np.random.uniform(0.95, 1.05))
                sig = sig + np.random.normal(0, 0.005, sig.shape).astype(np.float32)
                img = signal_to_image(sig).astype(np.float32)[None] / 255.0
        return torch.from_numpy(sig[None]),torch.from_numpy(img),torch.tensor(self.y[i],dtype=torch.long)

train_ds=PairedEEG(Xtr,ytr,True); train_eval_ds=PairedEEG(Xtr,ytr)
val_ds=PairedEEG(Xva,yva);test_ds=PairedEEG(Xte,yte)
def loader(ds,shuffle=False):return DataLoader(ds,batch_size=BATCH,shuffle=shuffle,num_workers=NUM_WORKERS,pin_memory=device.type=='cuda')
train_dl=loader(train_ds,True);train_eval_dl=loader(train_eval_ds)
val_dl=loader(val_ds);test_dl=loader(test_ds)
print('Paired loader shapes:',*[t.shape for t in train_ds[0][:2]])

# %%
class SignalEncoder(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(1,32,7,padding=3),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(2),
                                nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.GELU(),nn.MaxPool1d(2))
        self.rnn=nn.LSTM(64,d//2,batch_first=True,bidirectional=True)
        self.self_attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        tokens=self.conv(x).transpose(1,2)
        tokens,_=self.rnn(tokens)
        att,_=self.self_attn(tokens,tokens,tokens,need_weights=False)
        return self.norm(tokens+att)

class ImageEncoder(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.GELU(),nn.MaxPool2d(2),
                               nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.GELU(),nn.MaxPool2d(2),
                               nn.Conv2d(64,d,3,padding=1),nn.BatchNorm2d(d),nn.GELU(),
                               nn.AdaptiveAvgPool2d((4,4)))
    def forward(self,x):return self.cnn(x).flatten(2).transpose(1,2) # [B,16,128]

class SignalBaseline(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=SignalEncoder()
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(128,3))
    def forward(self,sig,img):return self.classifier(self.encoder(sig).mean(1))

class ImageBaseline(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=ImageEncoder()
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(128,3))
    def forward(self,sig,img):return self.classifier(self.encoder(img).mean(1))

class ResidualAdapter(nn.Module):
    def __init__(self,d=256,bottleneck=32):
        super().__init__()
        self.down=nn.Linear(d,bottleneck);self.up=nn.Linear(bottleneck,d)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,x):return x+self.up(torch.nn.functional.gelu(self.down(x)))

class FusionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.signal=SignalEncoder();self.image=ImageEncoder()
        self.cross_attention=nn.MultiheadAttention(128,4,batch_first=True)
        self.norm=nn.LayerNorm(128)
        self.adapter=ResidualAdapter(256,32)
        self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,3))
    def forward(self,sig,img,return_attention=False):
        s=self.signal(sig)
        im=self.image(img)
        cross,weights=self.cross_attention(im,s,s,need_weights=return_attention,average_attn_weights=False)
        im=self.norm(im+cross)
        features=torch.cat([s.mean(1),im.mean(1)],dim=1)
        logits=self.head(self.adapter(features))
        return (logits,weights) if return_attention else logits

print('Models defined; fusion uses 16 image tokens as queries and signal tokens as keys/values.')
class ConcatFusion(FusionNetwork):
    def __init__(self):
        super().__init__()
        del self.cross_attention, self.norm
    def forward(self,sig,img):
        s=self.signal(sig).mean(1); im=self.image(img).mean(1)
        return self.head(self.adapter(torch.cat([s,im],dim=1)))


# %%
def train_one_epoch(model,dl,opt,criterion):
    model.train();tot=correct=0;ls=0.
    # Frozen encoders must also keep BatchNorm running statistics fixed.
    for module in model.modules():
        params=list(module.parameters())
        if params and not any(p.requires_grad for p in params): module.eval()
    for sig,img,target in dl:
        sig,img,target=sig.to(device),img.to(device),target.to(device)
        opt.zero_grad(set_to_none=True)
        pred=model(sig,img);loss=criterion(pred,target)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step();tot+=len(target);ls+=loss.item()*len(target);correct+=(pred.argmax(1)==target).sum().item()
    return ls/tot,correct/tot

@torch.no_grad()
def score(model,dl,criterion=None,full=False):
    model.eval();true=[];probs=[];loss_sum=0.;tot=0
    for sig,img,target in dl:
        out=model(sig.to(device),img.to(device));p=out.softmax(1)
        true.append(target.numpy());probs.append(p.cpu().numpy())
        if criterion is not None:loss_sum+=criterion(out,target.to(device)).item()*len(target)
        tot+=len(target)
    true=np.concatenate(true);probs=np.concatenate(probs);pred=probs.argmax(1)
    acc=np.mean(pred==true)
    f1=precision_recall_fscore_support(true,pred,labels=[0,1,2],zero_division=0)[2].mean()
    result={'loss':loss_sum/tot if criterion is not None else None,'acc':acc,'f1':f1}
    if full:result.update(y=true,prob=probs,pred=pred)
    return result

def fit(model,train_dl,val_dl,epochs,lr,name,weight_decay=1e-4,patience=PATIENCE):
    model=model.to(device)
    # class weights computed from training split only; same weights for all stages.
    weights=np.bincount(ytr,minlength=3).astype(np.float32)
    weights=np.sqrt(weights.sum()/(3*np.maximum(weights,1)))
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device))
    optimizer=AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=weight_decay)
    scheduler=ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3)
    history=[]; best=float('inf');bad=0
    ckpt=WORK/f'{name}_best.pt'
    for epoch in range(1,epochs+1):
        trloss,tracc=train_one_epoch(model,train_dl,optimizer,criterion)
        vl=score(model,val_dl,criterion)
        scheduler.step(vl['loss'])
        history.append(dict(epoch=epoch,train_loss=trloss,train_acc=tracc,val_loss=vl['loss'],val_acc=vl['acc'],val_f1=vl['f1']))
        print(f'{name} [{epoch:02}/{epochs}] train_acc={tracc:.4f} val_acc={vl["acc"]:.4f} val_F1={vl["f1"]:.4f} val_loss={vl["loss"]:.4f}')
        if vl['loss']<best-1e-4:
            best=vl['loss'];bad=0
            torch.save(model.state_dict(),ckpt)
        else:
            bad+=1
            if bad>=patience:
                print('Early stop based on validation loss.');break
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    return pd.DataFrame(history)

def show_history(hist,name):
    fig,ax=plt.subplots(1,3,figsize=(14,3))
    ax[0].plot(hist.epoch,hist.train_loss,label='train');ax[0].plot(hist.epoch,hist.val_loss,label='val');ax[0].legend();ax[0].set_title(name+' loss')
    ax[1].plot(hist.epoch,hist.train_acc,label='train');ax[1].plot(hist.epoch,hist.val_acc,label='val');ax[1].legend();ax[1].set_title(name+' accuracy')
    ax[2].plot(hist.epoch,hist.val_f1);ax[2].set_title(name+' validation macro F1');plt.tight_layout();plt.show()

# %%
# Stage A: independent encoder pretraining, train/validation only
signal_model=SignalBaseline()
signal_hist=fit(signal_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'csv_signal_baseline')
show_history(signal_hist,'Signal baseline')
image_model=ImageBaseline()
image_hist=fit(image_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'csv_stft_baseline')
show_history(image_hist,'Derived STFT baseline')
print('Validation summaries (not held-out test):')
print('Signal:',score(signal_model,val_dl))
print('Image:',score(image_model,val_dl))

# %%
# Stage B: initialize BOTH encoders from their pretraining weights.
fusion=FusionNetwork().to(device)
fusion.signal.load_state_dict(signal_model.encoder.state_dict())
fusion.image.load_state_dict(image_model.encoder.state_dict())
# Train newly created fusion components first, preserving encoders
for p in fusion.signal.parameters():p.requires_grad=False
for p in fusion.image.parameters():p.requires_grad=False
head_hist=fit(fusion,train_dl,val_dl,FUSION_HEAD_EPOCHS,3e-4,'fusion_head')
# Stage C: jointly fine-tune everything with low LR
for p in fusion.parameters():p.requires_grad=True
ft_hist=fit(fusion,train_dl,val_dl,FUSION_FINETUNE_EPOCHS,7e-5,'fusion_joint_finetune')
show_history(head_hist,'Fusion head')
show_history(ft_hist,'Joint fine-tuning')
# Compare head-only vs jointly fine-tuned checkpoints using *validation* only.
# This decision never looks at the held-out test.
head_check=FusionNetwork().to(device)
head_check.load_state_dict(torch.load(WORK/'fusion_head_best.pt',map_location=device,weights_only=True))
train_freq=np.bincount(ytr,minlength=3).astype(np.float32)
weights=np.sqrt(train_freq.sum()/(3*np.maximum(train_freq,1)))
select_criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device))
val_head=score(head_check,val_dl,select_criterion)['loss']
val_ft=score(fusion,val_dl,select_criterion)['loss']
if val_head < val_ft:
    fusion.load_state_dict(head_check.state_dict()); selected='head_only'
else:selected='joint_finetune'
print('Selected fusion checkpoint by validation loss:',selected)
torch.save(fusion.state_dict(),WORK/'FINAL_CSV_FUSION_model.pt')
# Matched concatenation-only ablation; validation chooses the stage.
concat=ConcatFusion().to(device)
concat.signal.load_state_dict(signal_model.encoder.state_dict())
concat.image.load_state_dict(image_model.encoder.state_dict())
for encoder in (concat.signal,concat.image):
    for param in encoder.parameters(): param.requires_grad=False
concat_head_hist=fit(concat,train_dl,val_dl,FUSION_HEAD_EPOCHS,3e-4,'concat_head')
concat_head_loss=score(concat,val_dl,select_criterion)['loss']
for param in concat.parameters(): param.requires_grad=True
concat_ft_hist=fit(concat,train_dl,val_dl,FUSION_FINETUNE_EPOCHS,7e-5,'concat_ft')
if concat_head_loss < score(concat,val_dl,select_criterion)['loss']:
    concat.load_state_dict(torch.load(WORK/'concat_head_best.pt',map_location=device,weights_only=True))
torch.save(concat.state_dict(),WORK/'FINAL_CONCAT_model.pt')
for name,hist in [('signal',signal_hist),('image',image_hist),('fusion_head',head_hist),('fusion_ft',ft_hist),('concat_head',concat_head_hist),('concat_ft',concat_ft_hist)]: hist.to_csv(WORK/f'{name}_history.csv',index=False)


# %%
def report_result(model,dl,title):
    res=score(model,dl,full=True)
    print(f'\n{title}: accuracy={res["acc"]:.4f} macro_F1={res["f1"]:.4f}')
    print(classification_report(res['y'],res['pred'],labels=[0,1,2],target_names=CLASS_NAMES,zero_division=0))
    fig,ax=plt.subplots(1,3,figsize=(16,4))
    ConfusionMatrixDisplay.from_predictions(res['y'],res['pred'],labels=[0,1,2],display_labels=['Other','Seizure','Tumor-region'],ax=ax[0],cmap='Blues',colorbar=False)
    ax[0].set_title(title+' confusion matrix')
    pr,re,f1,_=precision_recall_fscore_support(res['y'],res['pred'],labels=[0,1,2],zero_division=0)
    pos=np.arange(3)
    for vals,offset,lab in [(pr,-.23,'Precision'),(re,0,'Recall'),(f1,.23,'F1')]:ax[1].bar(pos+offset,vals,width=.23,label=lab)
    ax[1].set_xticks(pos,['Other','Seizure','Tumor-region']);ax[1].set_ylim(0,1.05);ax[1].legend();ax[1].set_title('Class metrics')
    ax[2].hist(np.max(res['prob'],axis=1),bins=20);ax[2].set_title('Prediction confidence histogram');ax[2].set_xlabel('Max softmax probability')
    plt.tight_layout();plt.show()
    try:
        auc_macro=roc_auc_score(res['y'],res['prob'],multi_class='ovr',average='macro',labels=[0,1,2]);print('Macro OvR ROC-AUC:',round(auc_macro,4))
    except ValueError as e:print('ROC AUC not available:',e)
    return res

signal_test=report_result(signal_model,test_dl,'CSV Signal baseline')
image_test=report_result(image_model,test_dl,'CSV-derived STFT baseline')
fusion_test=report_result(fusion,test_dl,'CSV Paired Cross-Attention Fusion')
print('COMPARISON — same held-out test partition')
print(pd.DataFrame([{'model':'Signal','accuracy':signal_test['acc'],'macro_F1':signal_test['f1']},
                    {'model':'STFT','accuracy':image_test['acc'],'macro_F1':image_test['f1']},
                    {'model':'Fusion','accuracy':fusion_test['acc'],'macro_F1':fusion_test['f1']}]).to_string(index=False))
concat_test=report_result(concat,test_dl,'Concatenation-only ablation')
summary=[]
for name,res in [('signal',signal_test),('stft',image_test),('cross_attention',fusion_test),('concat_only',concat_test)]:
    try:
        macro_auc=roc_auc_score(res['y'],res['prob'],multi_class='ovr',average='macro',labels=[0,1,2])
    except ValueError:
        macro_auc=float('nan')
    summary.append({'model':name,'accuracy':res['acc'],'macro_f1':res['f1'],'macro_ovr_auc':macro_auc})
    pd.DataFrame({'row_index':te,'true':res['y'],'pred':res['pred'],**{f'p{i}':res['prob'][:,i] for i in range(3)}}).to_csv(WORK/f'{name}_predictions.csv',index=False)
pd.DataFrame(summary).to_csv(WORK/'test_metrics.csv',index=False)

print(pd.DataFrame(summary).to_string(index=False))


# %%
fusion.eval()
sig,img,label=test_ds[0]
sig=sig.unsqueeze(0).to(device).detach().requires_grad_(True)
img=img.unsqueeze(0).to(device).detach().requires_grad_(True)
fusion.zero_grad(set_to_none=True)
with torch.backends.cudnn.flags(enabled=False), torch.enable_grad():
    logits,attn=fusion(sig,img,return_attention=True)
    pred=logits.argmax(1).item()
    grad_sig,grad_img=torch.autograd.grad(logits[0,pred], (sig,img))
sal_sig=grad_sig.detach().abs().squeeze().cpu().numpy()
sal_img=grad_img.detach().abs().squeeze().cpu().numpy()
fig,ax=plt.subplots(1,3,figsize=(15,3))
ax[0].plot(sig.detach().cpu().squeeze().numpy(),label='EEG');ax[0].plot(sal_sig/(sal_sig.max()+1e-8),label='Relative saliency');ax[0].legend();ax[0].set_title('Signal gradient sensitivity')
ax[1].imshow(img.detach().cpu().squeeze().numpy(),origin='lower',cmap='magma');ax[1].set_title('STFT (same EEG row)')
ax[2].imshow(img.detach().cpu().squeeze().numpy(),origin='lower',cmap='gray')
ax[2].imshow(sal_img/(sal_img.max()+1e-8),origin='lower',cmap='inferno',alpha=.5)
ax[2].set_title('STFT gradient saliency overlay')
plt.suptitle(f'True={CLASS_NAMES[label.item()]} | Pred={CLASS_NAMES[pred]}');plt.tight_layout();plt.show()
print('Cross-attention shape [batch, heads, image tokens, signal tokens]:',tuple(attn.shape))

# %%
print('Original 2D benchmark input:', original_root)


# %%
# Independent original-folder benchmark. It intentionally does NOT feed its features to CSV fusion.
import re

def extract_rec_id(path):
    stem=path.stem
    stem=re.sub(r'(?i)(?:[_-]segment[_-]?\d+)$','',stem)
    # If segment is in filename, 'stem' after stripping segment serves as recording identifier.
    return stem if stem != path.stem else None

def load_matrix_or_signal(path):
    suffix=path.suffix.lower()
    if suffix in ('.txt','.csv'):
        delim=',' if suffix=='.csv' else None
        arr=np.loadtxt(path,delimiter=delim,dtype=np.float32)
    elif suffix=='.npy':arr=np.load(path).astype(np.float32)
    elif suffix in ('.png','.jpg','.jpeg','.bmp'):
        arr=np.asarray(Image.open(path).convert('L'),dtype=np.float32)
    else:raise ValueError(f'Unsupported: {path}')
    if not np.isfinite(arr).all() or arr.size==0:raise ValueError(f'Invalid file: {path}')
    if arr.ndim==1: raise ValueError(f'Original 2D benchmark requires 2D input, not a 1D signal: {path}')
    if arr.ndim!=2:raise ValueError(f'Expected 1D/2D: {path} shape={arr.shape}')
    lo,hi=np.min(arr),np.max(arr)
    norm=(arr-lo)/(hi-lo+1e-8)
    return np.asarray(Image.fromarray(np.uint8(np.clip(norm*255,0,255))).resize((IMG_SIZE,IMG_SIZE)),dtype=np.uint8)

if RUN_ORIGINAL_FOLDER_BENCHMARK:
    classes=['Healthy','Seizure','Tumor']
    paths=[];labels=[];groups=[]
    # A .png and a .txt with the same stem normally represent ONE segment,
    # not two independent clinical samples. Prefer the original 2D PNG.
    priority={'.png':0,'.jpg':1,'.jpeg':2,'.bmp':3,'.npy':4,'.txt':5,'.csv':6}
    for ci,cl in enumerate(classes):
        folder=next((p for p in original_root.iterdir() if p.is_dir() and p.name.casefold()==cl.casefold()), original_root/cl)
        if not folder.is_dir():raise ValueError(f'Missing original folder: {folder}')
        per_stem={}
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p.suffix.lower() in priority:
                key=str(p.relative_to(folder).with_suffix(''))
                if key not in per_stem or priority[p.suffix.lower()] < priority[per_stem[key].suffix.lower()]:
                    per_stem[key]=p
        for p in per_stem.values():
            paths.append(p);labels.append(ci);groups.append(extract_rec_id(p))
    if not paths:raise ValueError('No supported original-folder files')
    print('Original benchmark unique segment counts (paired .png/.txt de-duplicated):',Counter(labels),'File preview:',[p.name for p in paths[:5]])
    if ORIGINAL_GROUP_MANIFEST is not None:
        manifest=pd.read_csv(ORIGINAL_GROUP_MANIFEST,dtype=str)
        if not {'relative_path','group_id'}.issubset(manifest.columns):
            raise ValueError('Manifest requires relative_path and group_id')
        if manifest.relative_path.duplicated().any() or manifest.group_id.isna().any():
            raise ValueError('Manifest has duplicate paths or missing group IDs')
        mapping=manifest.set_index('relative_path').group_id.str.strip().to_dict()
        groups=[mapping.get(p.relative_to(original_root).as_posix()) for p in paths]
        if any(not g for g in groups): raise ValueError('Manifest must cover every selected file')
    if any(g is None for g in groups):
        warnings.warn('Cannot infer recording IDs from ALL file names. Skipping benchmark to avoid segment leakage. Verify IDs manually.')
        RUN_ORIGINAL_FOLDER_BENCHMARK=False
    elif len(set(groups))<10:
        warnings.warn('Too few identifiable recordings. Independent benchmark skipped.');RUN_ORIGINAL_FOLDER_BENCHMARK=False
    if RUN_ORIGINAL_FOLDER_BENCHMARK and not (VERIFY_FOLDER_RECORDING_IDS or ORIGINAL_GROUP_MANIFEST is not None):
        warnings.warn("Filename-derived recording IDs are unverified; independent benchmark skipped. Verify provenance before enabling.")
        RUN_ORIGINAL_FOLDER_BENCHMARK=False


# %%
if RUN_ORIGINAL_FOLDER_BENCHMARK:
    # Group splits ensure segments sharing a recording stem stay in one partition
    yy=np.array(labels); gg=np.array(groups)
    ix=np.arange(len(paths))
    tr2,va2,te2=grouped_partition(ix,yy,gg)
    assert not (set(gg[tr2])&set(gg[va2]) or set(gg[tr2])&set(gg[te2]) or set(gg[va2])&set(gg[te2]))
    # Audit identical processed images crossing partitions (also catches resized duplicates).
    image_hashes=np.array([hashlib.sha256(load_matrix_or_signal(p).tobytes()).hexdigest() for p in paths])
    if set(image_hashes[tr2])&set(image_hashes[va2]) or set(image_hashes[tr2])&set(image_hashes[te2]) or set(image_hashes[va2])&set(image_hashes[te2]):
        raise ValueError('Identical processed images cross partitions; audit source provenance before training.')
    for split,names in [('Train',tr2),('Validation',va2),('Test',te2)]:
        print(split,Counter(yy[names]))
        if set(yy[names])!={0,1,2}:raise ValueError('Original split missing a class; use verified stratified GROUP split / adjust group settings.')
    pd.DataFrame({'relative_path':[p.relative_to(original_root).as_posix() for p in paths],
                  'group_id':gg,'label':yy,'partition':np.select([np.isin(ix,tr2),np.isin(ix,va2)],['train','val'],default='test')}).to_csv(WORK/'original_split_manifest.csv',index=False)
    class OriginalImageDS(Dataset):
        def __init__(self,ix):self.ix=ix
        def __len__(self):return len(self.ix)
        def __getitem__(self,i):
            j=self.ix[i]
            im=load_matrix_or_signal(paths[j]).astype(np.float32)[None]/255.
            return torch.tensor([0.],dtype=torch.float32),torch.from_numpy(im),torch.tensor(yy[j],dtype=torch.long)
    # Dummy 1D signal is not used by ImageBaseline; image encoder sees only original folder
    orig_train_dl=loader(OriginalImageDS(tr2),True)
    orig_val_dl=loader(OriginalImageDS(va2))
    orig_test_dl=loader(OriginalImageDS(te2))
    orig_model=ImageBaseline()
    # Override weights inside fit via source folder labels? fit defaults to CSV weights.
    # Use dedicated routine below with weights from original *training only*.
    def fit_original(model,epochs=ORIGINAL_EPOCHS):
        model=model.to(device)
        freq=np.bincount(yy[tr2],minlength=3).astype(np.float32)
        weight=np.sqrt(freq.sum()/(3*np.maximum(freq,1)))
        crit=nn.CrossEntropyLoss(weight=torch.tensor(weight,device=device))
        opt=AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        best=np.inf;bad=0;hist=[]
        ckpt=WORK/'original_folder_independent_best.pt'
        for ep in range(1,epochs+1):
            a,b=train_one_epoch(model,orig_train_dl,opt,crit)
            v=score(model,orig_val_dl,crit)
            hist.append(dict(epoch=ep,train_loss=a,train_acc=b,val_loss=v['loss'],val_acc=v['acc'],val_f1=v['f1']))
            print(f'Original folder [{ep:02}/{epochs}]: val_acc={v["acc"]:.4f} val_F1={v["f1"]:.4f}')
            if v['loss']<best-1e-4:best=v['loss'];bad=0;torch.save(model.state_dict(),ckpt)
            else:
                bad+=1
                if bad>=PATIENCE:break
        model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
        return pd.DataFrame(hist)
    original_history=fit_original(orig_model)
    original_history.to_csv(WORK/'original_history.csv',index=False)
    show_history(original_history,'Original independent image benchmark')
    # Test only once after model selection
    orig_result=score(orig_model,orig_test_dl,full=True)
    pd.DataFrame({'relative_path':[paths[j].relative_to(original_root).as_posix() for j in te2],'true':orig_result['y'],'pred':orig_result['pred'],**{f'p{i}':orig_result['prob'][:,i] for i in range(3)}}).to_csv(WORK/'original_predictions.csv',index=False)
    print('ORIGINAL FOLDER, DISTINCT TASK/TEST SPLIT:')
    print(classification_report(orig_result['y'],orig_result['pred'],labels=[0,1,2],target_names=['Folder Healthy','Folder Seizure','Folder Tumor'],zero_division=0))
    ConfusionMatrixDisplay.from_predictions(orig_result['y'],orig_result['pred'],labels=[0,1,2],display_labels=['Healthy','Seizure','Tumor'])
    plt.title('Original-folder independent test confusion matrix');plt.show()
else:
    print('Original-folder benchmark not run. CSV paired fusion remains complete.')