# %% Cell 1
# # EEG dual-representation classification — recording-group protocol
# Recording IDs reconstructed from CSV identifiers; verify provenance before publication. Fixed recording split, repeated training seeds, training-only STFT scaling and recording-level McNemar.

# %% Cell 2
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
TRAIN_SEEDS=[42,123,2026]
SPLIT_SEED=42
SMOKE=False  # True: small real-data execution test, never report as research
MIN_BASELINE_EPOCHS=40
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch',torch.__version__,'device:',device)
if device.type=='cpu': warnings.warn('Enable Kaggle GPU for training.')


# Both original Kaggle inputs (attach yamim007/eeg-new-dataset via Add Input)
DATASET_1D_PATH = Path('/kaggle/input/datasets/yamim007/eeg-new-dataset/EEG_DATASET/Epileptic Seizure Recognition.csv')
DATASET_2D_PATH = Path('/kaggle/input/datasets/yamim007/eeg-new-dataset/EEG_DATASET/finaldata_3class')
GROUP_COLUMN = "recording_id"  # Reconstructed recording identifier; validated below.
ALLOW_EXPLORATORY_ROW_SPLIT = False  # Row-level splitting is disabled.
RUN_ORIGINAL_FOLDER_BENCHMARK = True
VERIFY_FOLDER_RECORDING_IDS = False  # Only set True with source documentation.
RUN_PROVISIONAL_FOLDER_BENCHMARK = True  # Clearly labelled filename-grouped exploratory benchmark.
PAIR_MANIFEST = Path('/kaggle/input/eeg-pairing/verified_pairs.csv')
PAIR_PROVENANCE_VERIFIED = False  # Requires real source evidence, not class matching.
CSV_PROVENANCE_VERIFIED = False
ORIGINAL_PROVENANCE_NOTE = ''
PAIR_PROVENANCE_NOTE = ''
# Explicit mapping from original folder labels to CSV task labels. Leave unset until justified.
VERIFIED_LABEL_MAP = None  # e.g. a dict only after source evidence; no default equivalence
CSV_PROVENANCE_NOTE = ''
EEG_SIM_THRESHOLD = 0.995
IMAGE_SIM_THRESHOLD = 0.9995
NEAR_DUPLICATE_AUDIT = True
BATCH=64
NUM_WORKERS=0 # Kaggle robust default
IMG_SIZE=64
BASELINE_EPOCHS=80
FUSION_HEAD_EPOCHS=12
FUSION_FINETUNE_EPOCHS=30
ORIGINAL_EPOCHS=80
PATIENCE=15
CLASS_NAMES=['Other EEG groups (y=3,4,5)', 'Seizure EEG (y=1)', 'Epileptogenic zone EEG (y=2)']
WORK=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data/eeg_work')
WORK=WORK/('smoke_final' if SMOKE else 'final_research')/time.strftime('%Y%m%d_%H%M%S')
WORK.mkdir(parents=True,exist_ok=True)
BASE_WORK=WORK
RUN_STATUS = {}
def mark(stage, status, detail=''):
    RUN_STATUS[stage] = {'status':status,'detail':detail}
    (BASE_WORK/'run_status.json').write_text(json.dumps(RUN_STATUS,indent=2))
    print(stage, status, detail)
for stage in ('csv_audit','primary_training','saliency','original_2d','original_fusion'):
    mark(stage,'PENDING')
if SMOKE:
    TRAIN_SEEDS=[42,123,2026]; BASELINE_EPOCHS=1; FUSION_HEAD_EPOCHS=1; FUSION_FINETUNE_EPOCHS=1; MIN_BASELINE_EPOCHS=1; ORIGINAL_EPOCHS=1
if device.type=='cpu': torch.set_num_threads(2)

# %% Cell 3
# Resolve both datasets before any training; support alternate Kaggle mount layouts.
root=Path('/kaggle/input') if Path('/kaggle/input').exists() else Path('/mnt/data')
def resolve_input(preferred, name, directory=False):
    valid=lambda p: p.is_dir() if directory else p.is_file()
    if valid(preferred): return preferred
    alternative=Path(str(preferred).replace('yamim007/eeg-new-dataset','shoronika/new-dataset-for-eeg'))
    if valid(alternative): return alternative
    matches=sorted(p for p in root.rglob(name) if valid(p))
    if len(matches)==1: return matches[0]
    if len(matches)>1: raise ValueError(f'Multiple matches for {name}: {matches}; set exact path.')
    raise FileNotFoundError(f'{name} not found. Attach https://www.kaggle.com/datasets/yamim007/eeg-new-dataset via Add Input.')
local_csv=Path('/mnt/data/Epileptic Seizure Recognition (1)(1).csv')
csv_path=local_csv if local_csv.is_file() else resolve_input(DATASET_1D_PATH,'Epileptic Seizure Recognition.csv')
try: original_root=resolve_input(DATASET_2D_PATH,'finaldata_3class',True)
except FileNotFoundError:
    original_root=None; RUN_ORIGINAL_FOLDER_BENCHMARK=False
    print('Original 2D folder unavailable; independent benchmark skipped.')
    mark('original_2d','BLOCKED','Original folder missing')
assert GROUP_COLUMN == 'recording_id' and not ALLOW_EXPLORATORY_ROW_SPLIT
df=pd.read_csv(csv_path)
feature_cols=[f'X{i}' for i in range(1,179)]
X_raw=df[feature_cols].to_numpy(np.float32)
y_orig=df.y.to_numpy(dtype=int)
assert np.isfinite(X_raw).all() and set(y_orig)=={1,2,3,4,5}
y=np.array([{1:1,2:2,3:0,4:0,5:0}[v] for v in y_orig])
import re, hashlib
# R-style unique names: first recording of each original class has no final dot suffix.
def parse_identifier(value):
    m=re.fullmatch(r'X(\d+)\.(V1(?:[1-4])?)(?:\.(\d+))?',str(value))
    if not m: raise ValueError(f'Unknown identifier: {value}')
    segment,base,suffix=m.groups()
    if suffix is not None and base!='V1': raise ValueError(value)
    return int(segment), ('suffix_'+suffix if suffix is not None else 'base_'+base)
parsed=[parse_identifier(v) for v in df['Unnamed']]
df['segment_id']=[v[0] for v in parsed]; df[GROUP_COLUMN]=[v[1] for v in parsed]
audit=df.groupby(GROUP_COLUMN).agg(rows=('y','size'),labels=('y','nunique'),segments=('segment_id','nunique'),original_label=('y','first'))
assert len(audit)==500 and (audit.rows==23).all() and (audit.labels==1).all() and (audit.segments==23).all()
assert df.groupby(GROUP_COLUMN).segment_id.apply(lambda s:set(s)==set(range(1,24))).all()
assert (audit.original_label.value_counts()==100).all()
print('Recording audit:',len(audit),'groups; all 23 unique segments, one original label each')
audit.to_csv(WORK/'recording_audit.csv')
g=df[GROUP_COLUMN].to_numpy(); hashes=np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in X_raw]); assert len(set(hashes))==len(hashes)
# Group correlated recordings BEFORE any split. Connected components are indivisible.
class UnionGroups:
    def __init__(self, ids): self.parent={str(x):str(x) for x in ids}
    def find(self,x):
        x=str(x)
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]; x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.parent[max(a,b)]=min(a,b)

def similarity_components(features, groups, threshold, output, absolute=True):
    features=np.asarray(features,np.float32)
    centered=features-features.mean(1,keepdims=True)
    unit=centered/np.maximum(np.linalg.norm(centered,axis=1,keepdims=True),1e-12)
    uf=UnionGroups(groups); flags=[]
    for start in range(0,len(unit),128):
        sim=unit[start:start+128]@unit.T
        if absolute: sim=np.abs(sim)
        rr,cc=np.where(sim>=threshold)
        for r,c in zip(rr,cc):
            a=start+r
            if a>=c or groups[a]==groups[c]:continue
            uf.union(groups[a],groups[c]); flags.append((a,c,groups[a],groups[c],float(sim[r,c])))
    pd.DataFrame(flags,columns=['row_a','row_b','group_a','group_b','similarity']).to_csv(output,index=False)
    print(output.name, 'cross-group flagged pairs:',len(flags))
    return uf,flags

def component_split(labels, groups, seed):
    # Fixed protocol: first class-complete candidate, no performance-based selection.
    labels=np.asarray(labels);groups=np.asarray(groups);ids=np.arange(len(labels))
    for k in range(200):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed+2*k).split(ids,labels,groups))
        u,v=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=seed+2*k+1).split(a,labels[a],groups[a]))
        parts=(a[u],a[v],b)
        if all(set(labels[t])==set(labels) for t in parts):
            assert not(set(groups[parts[0]])&set(groups[parts[1]]) or set(groups[parts[0]])&set(groups[parts[2]]) or set(groups[parts[1]])&set(groups[parts[2]]))
            return parts
    raise ValueError('No class-complete component split; inspect connected groups.')

csv_uf,csv_flags=similarity_components(X_raw,g,EEG_SIM_THRESHOLD,BASE_WORK/'eeg_similarity_flags.csv')
csv_components=np.array([csv_uf.find(k) for k in g])
# Split at recording level, keep linked recordings together, stratify by five original classes via coverage check.
rec=audit.index.to_numpy(); labs=audit.original_label.to_numpy()
rec_parts=component_split(labs,np.array([csv_uf.find(k) for k in rec]),SPLIT_SEED)
tr,va,te=[np.flatnonzero(np.isin(g,rec[z])) for z in rec_parts]
assert not(set(g[tr])&set(g[va]) or set(g[tr])&set(g[te]) or set(g[va])&set(g[te]))
assert not(set(hashes[tr])&set(hashes[va]) or set(hashes[tr])&set(hashes[te]) or set(hashes[va])&set(hashes[te]))
partition=np.full(len(g),-1)
for k,ix in enumerate((tr,va,te)):partition[ix]=k
assert all(partition[a]==partition[b] for a,b,*_ in csv_flags)
print('EEG similarity-linked components:',len(set(csv_components)),'cross-split flagged pairs: 0')
assert np.all(partition>=0)
mark('csv_audit','PASS','Structural reconstruction and configured similarity checks; provenance remains conditional')
if SMOKE:
    tr,va,te=[ix[np.isin(g[ix], [sorted(set(g[ix][y[ix]==k]))[0] for k in range(3)])] for ix in (tr,va,te)]
np.savez(WORK/'split_indices.npz',train=tr,val=va,test=te)
scaler=StandardScaler(); Xtr=scaler.fit_transform(X_raw[tr]).astype(np.float32); Xva=scaler.transform(X_raw[va]).astype(np.float32); Xte=scaler.transform(X_raw[te]).astype(np.float32)
ytr,yva,yte=y[tr],y[va],y[te]
joblib.dump(scaler,WORK/'csv_train_only_scaler.joblib')
split_report=pd.DataFrame([dict(split=k,rows=len(ix),recordings=len(set(g[ix])),**{f'original_{j}':int(sum(y_orig[ix]==j)) for j in range(1,6)}) for k,ix in [('train',tr),('validation',va),('test',te)]])
print(split_report.to_string(index=False));split_report.to_csv(WORK/'split_report.csv',index=False)
(WORK/'split_audit.json').write_text(json.dumps(dict(group_column=GROUP_COLUMN,recordings=500,group_overlap=0,exact_duplicate_count=0,similarity_threshold=EEG_SIM_THRESHOLD,similarity_flags=len(csv_flags),cross_split_similarity_flags=0,provenance_verified=bool(CSV_PROVENANCE_VERIFIED and CSV_PROVENANCE_NOTE),split_seed=SPLIT_SEED,smoke=SMOKE,csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest()),indent=2))
def grouped_partition(ids,labels,groups):
    for attempt in range(200):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SPLIT_SEED+2*attempt).split(ids,labels,groups))
        x,z=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=SPLIT_SEED+2*attempt+1).split(a,labels[a],groups[a]))
        parts=(ids[a[x]],ids[a[z]],ids[b])
        if all(set(labels[p])=={0,1,2} for p in parts):return parts
    raise ValueError('No class-complete group split')



# %% Cell 4
# ## 1. EDA on CSV — distribution, histogram, waveform, spectrogram
# 
# The STFT uses a **relative sample-frequency scale** (`fs=1`). Without a verified sampling frequency, do not label the axis in Hz.

# %% Cell 5
STFT_NPERSEG=64; STFT_NOVERLAP=60
def raw_spec(sig, overlap=STFT_NOVERLAP):
    sig=np.asarray(sig,np.float32).ravel(); n=min(STFT_NPERSEG,len(sig))
    _,_,z=stft(sig,fs=1.0,nperseg=n,noverlap=min(overlap,n-1),boundary=None,padded=False)
    return np.log1p(np.abs(z)).astype(np.float32)
# Use raw EEG for STFT, preserving relative amplitude; fit one range on training only.
train_specs=[raw_spec(row) for row in X_raw[tr]]
SPEC_MIN=float(min(v.min() for v in train_specs)); SPEC_MAX=float(max(v.max() for v in train_specs)); del train_specs
assert SPEC_MAX>SPEC_MIN
(WORK/'stft_config.json').write_text(json.dumps(dict(nperseg=64,noverlap=60,minimum=SPEC_MIN,maximum=SPEC_MAX,source='raw EEG',fit='train only'),indent=2))
def signal_to_image(sig,out_size=IMG_SIZE):
    spec=np.clip((raw_spec(sig)-SPEC_MIN)/(SPEC_MAX-SPEC_MIN),0,1)
    return np.asarray(Image.fromarray(spec.astype(np.float32)).resize((out_size,out_size),Image.Resampling.BILINEAR),dtype=np.float32)
print('Old/new STFT shapes:',raw_spec(X_raw[tr[0]],32).shape,raw_spec(X_raw[tr[0]],60).shape)
print('Training STFT min/max:',SPEC_MIN,SPEC_MAX)
for name,ix in [('train',tr),('validation',va),('test',te)]:
    below=above=total=0
    for row in X_raw[ix]:
        s=raw_spec(row); below+=int((s<SPEC_MIN).sum()); above+=int((s>SPEC_MAX).sum()); total+=s.size
    print(name,'STFT clipping fractions:',below/total,above/total)
fig,ax=plt.subplots(1,2,figsize=(10,4))
for a,ov in zip(ax,[32,60]):
    a.imshow(raw_spec(X_raw[tr[0]],ov),origin='lower',aspect='auto',vmin=SPEC_MIN,vmax=SPEC_MAX,cmap='magma');a.set_title(f'Overlap {ov}')
plt.tight_layout();plt.savefig(WORK/'stft_comparison.png');plt.show();plt.close()

# Retain the original train-only EDA plots.
fig, axes = plt.subplots(2,2,figsize=(12,8))
axes[0,0].bar(range(3),np.bincount(ytr,minlength=3))
axes[0,0].set_xticks(range(3),['Other','Seizure','Epileptogenic zone'],rotation=10)
axes[0,0].set_title('Training class distribution')
for lab in range(3):
    rows=X_raw[tr[ytr==lab]]
    axes[0,1].hist(rows[:80].ravel(),bins=50,alpha=.42,label=CLASS_NAMES[lab],density=True)
    axes[1,0].plot(rows[0],label=CLASS_NAMES[lab],alpha=.8)
axes[0,1].legend(fontsize=7); axes[0,1].set_title('Raw amplitude (train only)')
axes[1,0].legend(fontsize=7); axes[1,0].set_title('Raw EEG examples (train only)')
axes[1,1].imshow(signal_to_image(X_raw[tr[0]]),origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=1)
axes[1,1].set_title('Globally normalized STFT (train only)')
plt.tight_layout();plt.savefig(WORK/'training_eda.png');plt.show();plt.close()


# %% Cell 6
class PairedEEG(Dataset):
    def __init__(self,signals,raw,labels):
        self.x=np.asarray(signals,np.float32);self.y=np.asarray(labels,np.int64)
        self.images=np.stack([signal_to_image(row) for row in raw])
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return torch.from_numpy(self.x[i][None]),torch.from_numpy(self.images[i][None]),torch.tensor(self.y[i],dtype=torch.long)
# No augmentation: ensures exact raw/standardized correspondence across branches.
train_ds=PairedEEG(Xtr,X_raw[tr],ytr);val_ds=PairedEEG(Xva,X_raw[va],yva);test_ds=PairedEEG(Xte,X_raw[te],yte)
def loader(ds,shuffle=False):return DataLoader(ds,batch_size=BATCH,shuffle=shuffle,num_workers=NUM_WORKERS,pin_memory=device.type=='cuda')
print('Paired shapes:',*[t.shape for t in train_ds[0][:2]])


# %% Cell 7
# ## 2. Neural network: independently pretrain two encoders then fuse
# 
# Signal branch: 1D CNN → BiLSTM → multi-head self-attention. Spectrogram branch: 2D CNN → spatial image tokens. The fusion model uses **cross-attention from image tokens to signal tokens**, concatenates pooled outputs, then applies adapter + classification head. The adapter here is a trainable residual bottleneck (not evidence of PEFT on a pretrained foundation model).

# %% Cell 8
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


# %% Cell 9
# ## 3. Training utilities — validation-only model selection
# 
# The test split is **not** used for scheduling, checkpoint selection, early stopping, class weighting or tuning. Report final results after all choices are made.

# %% Cell 10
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
            if bad>=patience and epoch >= (MIN_BASELINE_EPOCHS if name in ('csv_signal_baseline','csv_stft_baseline') else 1):
                print('Early stop based on validation loss.');break
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    assert len(history)>=min(epochs, MIN_BASELINE_EPOCHS) if name in ('csv_signal_baseline','csv_stft_baseline') else len(history)>0
    return pd.DataFrame(history)

def show_history(hist,name):
    fig,ax=plt.subplots(1,3,figsize=(14,3))
    ax[0].plot(hist.epoch,hist.train_loss,label='train');ax[0].plot(hist.epoch,hist.val_loss,label='val');ax[0].legend();ax[0].set_title(name+' loss')
    ax[1].plot(hist.epoch,hist.train_acc,label='train');ax[1].plot(hist.epoch,hist.val_acc,label='val');ax[1].legend();ax[1].set_title(name+' accuracy')
    ax[2].plot(hist.epoch,hist.val_f1);ax[2].set_title(name+' validation macro F1');plt.tight_layout();plt.show()

# %% Cell 11
def train_seed(seed):
    global WORK,train_dl,val_dl,test_dl
    WORK=BASE_WORK/f'seed_{seed}';WORK.mkdir(exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    train_dl=loader(train_ds,True);val_dl=loader(val_ds);test_dl=loader(test_ds)
    # Stage A: independent encoder pretraining, train/validation only
    signal_model=SignalBaseline()
    signal_hist=fit(signal_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'csv_signal_baseline')
    image_model=ImageBaseline()
    image_hist=fit(image_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'csv_stft_baseline')
    print('Validation summaries (not held-out test):')
    print('Signal:',score(signal_model,val_dl))
    print('Image:',score(image_model,val_dl))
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
    return {'signal':signal_model,'stft':image_model,'cross_attention':fusion,'concat_only':concat}


# %% Cell 12
from scipy.stats import binomtest
all_metrics=[]; all_tests=[]; recording_predictions=[]
def mcnemar_exact(a,b):
    a=np.asarray(a,dtype=bool);b=np.asarray(b,dtype=bool)
    assert a.ndim==b.ndim==1 and a.shape==b.shape and a.size>0
    n01=int((~a&b).sum());n10=int((a&~b).sum())
    return n01,n10,float(binomtest(n01,n01+n10,.5).pvalue) if n01+n10 else 1.0
for seed in TRAIN_SEEDS:
    models=train_seed(seed)
    for name,model in models.items():
        res=score(model,test_dl,full=True); assert np.array_equal(res['y'],yte)
        frame=pd.DataFrame({'row_index':te,'recording_id':g[te],'true':res['y'],'pred':res['pred'],**{f'p{i}':res['prob'][:,i] for i in range(3)}})
        frame.to_csv(WORK/f'{name}_predictions.csv',index=False)
        pd.DataFrame(classification_report(res['y'],res['pred'],labels=[0,1,2],target_names=CLASS_NAMES,zero_division=0,output_dict=True)).T.to_csv(WORK/f'{name}_classification_report.csv')
        pd.DataFrame(confusion_matrix(res['y'],res['pred'],labels=[0,1,2]),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(WORK/f'{name}_confusion_matrix.csv')
        recpred=frame.groupby('recording_id').agg(true=('true','first'),p0=('p0','mean'),p1=('p1','mean'),p2=('p2','mean'))
        recpred['pred']=recpred[['p0','p1','p2']].to_numpy().argmax(1)
        recpred['seed']=seed;recpred['model']=name;recording_predictions.append(recpred.reset_index())
        all_metrics.append(dict(seed=seed,model=name,accuracy=res['acc'],macro_f1=res['f1'],macro_ovr_auc=roc_auc_score(res['y'],res['prob'],multi_class='ovr',average='macro',labels=[0,1,2]),recording_accuracy=float((recpred.true==recpred.pred).mean()),recording_macro_f1=float(precision_recall_fscore_support(recpred.true,recpred.pred,labels=[0,1,2],zero_division=0)[2].mean()),recording_macro_ovr_auc=roc_auc_score(recpred.true,recpred[['p0','p1','p2']].to_numpy(),multi_class='ovr',average='macro',labels=[0,1,2])))
    # Save after every seed; no silent skipping of concat.
    pd.DataFrame(all_metrics).to_csv(BASE_WORK/'per_seed_metrics.csv',index=False)
    pd.concat(recording_predictions).to_csv(BASE_WORK/'recording_predictions.csv',index=False)
    if seed==TRAIN_SEEDS[0]:
        # Primary comparison prespecified in previous notebook; secondary comparison exploratory.
        r=pd.concat(recording_predictions)
        r=r[r.seed==seed]
        f=r[r.model=='cross_attention'].set_index('recording_id').sort_index()
        for comparator in ['signal','concat_only']:
            a=r[r.model==comparator].set_index('recording_id').sort_index()
            assert a.index.equals(f.index) and a.true.equals(f.true)
            n01,n10,p=mcnemar_exact(a.pred==a.true,f.pred==f.true)
            all_tests.append(dict(seed=seed,unit='recording',comparison=comparator+' vs cross_attention',role='primary' if comparator=='signal' else 'exploratory',comparator_wrong_fusion_right=n01,comparator_right_fusion_wrong=n10,p_value=p,n_recordings=len(a),smoke=SMOKE))
        pd.DataFrame(all_tests).to_csv(BASE_WORK/'mcnemar.csv',index=False)
        fusion=models['cross_attention']
    del models
WORK=BASE_WORK


# %% Cell 13
# ## 4. Repeated-seed results and McNemar
# Fixed held-out recording split across three training seeds. Mean and sample SD measure training randomness, not split uncertainty. Exact McNemar on recording-averaged probabilities for prespecified seed 42.

# %% Cell 14
metrics=pd.DataFrame(all_metrics)
assert len(metrics)==len(TRAIN_SEEDS)*4 and metrics.groupby('seed').model.nunique().eq(4).all()
summary=metrics.groupby('model')[['accuracy','macro_f1','macro_ovr_auc','recording_accuracy','recording_macro_f1','recording_macro_ovr_auc']].agg(['mean','std'])
summary.to_csv(WORK/'mean_std_metrics.csv');print(summary.to_string());print(pd.DataFrame(all_tests).to_string(index=False))
print('SMOKE ONLY — not research results' if SMOKE else 'Full repeated-seed protocol complete')
mark('primary_training','SMOKE_PASS' if SMOKE else 'EXECUTED','Four models per seed; see mean_std_metrics.csv and mcnemar.csv')


# %% Cell 15
# ## 5. Explainable AI (input-gradient saliency)
# 
# Saliency reflects local sensitivity, **not** validated clinical causality. For stronger claims, add integrated gradients, ablation and stability tests.

# %% Cell 16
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
mark('saliency','SMOKE_PASS' if SMOKE else 'EXECUTED','Input gradients computed with cuDNN disabled')


# %% Cell 17
# ## 6. Original finaldata_3class independent benchmark
# Filename-grouped exploratory training is enabled by default; source verification is required for confirmed recording independence. Original source labels are retained.

# %% Cell 18
print('Original 2D benchmark input:', original_root)


# %% Cell 19
# Independent original-folder benchmark. It intentionally does NOT feed its features to CSV fusion.
import re

def extract_rec_id(path):
    stem=path.stem
    stem=re.sub(r'(?i)(?:[_-]segment[_-]?\d+)$','',stem)
    # If segment is in filename, 'stem' after stripping segment serves as recording identifier.
    return stem if stem != path.stem else None

def load_matrix_or_signal(path):
    path=Path(path)
    suffix=path.suffix.lower()
    if suffix in ('.txt','.csv'):
        arr=np.loadtxt(path,delimiter=',' if suffix=='.csv' else None,dtype=np.float32)
    elif suffix=='.npy':
        arr=np.load(path,allow_pickle=False)
    elif suffix in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'):
        with Image.open(path) as im:
            # Preserve native grayscale precision (including 16-bit images).
            arr=np.asarray(im if im.mode in ('L','I','F','I;16','I;16B','I;16L') else im.convert('L'),dtype=np.float32)
    else:
        raise ValueError(f'Unsupported: {path}')
    arr=np.asarray(arr,dtype=np.float32)
    if arr.ndim!=2 or min(arr.shape)<2 or not np.isfinite(arr).all():
        raise ValueError(f'Not a finite nondegenerate 2D input: {path}, shape={arr.shape}')
    return arr

def original_image(path):
    arr=load_matrix_or_signal(path)
    norm=np.clip((arr-ORIG_MIN)/(ORIG_MAX-ORIG_MIN),0,1)
    return np.asarray(Image.fromarray(norm.astype(np.float32)).resize((IMG_SIZE,IMG_SIZE),Image.Resampling.BILINEAR),dtype=np.float32)

if RUN_ORIGINAL_FOLDER_BENCHMARK:
    classes=['Healthy','Seizure','Tumor']
    paths=[];labels=[];groups=[]
    # A .png and a .txt with the same stem normally represent ONE segment,
    # not two independent clinical samples. Prefer the original 2D PNG.
    priority={'.png':0,'.jpg':1,'.jpeg':2,'.bmp':3,'.tif':4,'.tiff':5,'.npy':6,'.txt':7,'.csv':8}
    rejected=[]; alternatives=[]; candidate_count=0
    for ci,cl in enumerate(classes):
        folder=next((p for p in original_root.iterdir() if p.is_dir() and p.name.casefold()==cl.casefold()), original_root/cl)
        if not folder.is_dir():raise ValueError(f'Missing original folder: {folder}')
        per_stem={}
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p.suffix.lower() in priority:
                key=str(p.relative_to(folder).with_suffix(''))
                per_stem.setdefault(key,[]).append(p)
                candidate_count+=1
        for candidates in per_stem.values():
            chosen=None
            for p in sorted(candidates,key=lambda q:priority[q.suffix.lower()]):
                if chosen is not None:
                    alternatives.append(dict(path=str(p),selected=str(chosen),source_label=cl))
                    continue
                try:
                    load_matrix_or_signal(p)
                    if extract_rec_id(p) is None:raise ValueError('Unparsed recording filename')
                except (ValueError,OSError,EOFError,TypeError) as exc:
                    rejected.append(dict(path=str(p),source_label=cl,reason=str(exc)))
                    continue
                chosen=p
                paths.append(p);labels.append(ci);groups.append(extract_rec_id(p))
    pd.DataFrame(rejected,columns=['path','source_label','reason']).to_csv(BASE_WORK/'invalid_2d_files.csv',index=False)
    pd.DataFrame(alternatives,columns=['path','selected','source_label']).to_csv(BASE_WORK/'original_alternate_files.csv',index=False)
    print(f'Original candidates: {candidate_count}; valid selected: {len(paths)}; rejected: {len(rejected)}; alternate files not used: {len(alternatives)}',flush=True)
    if not paths:raise ValueError('No valid original 2D inputs; see invalid_2d_files.csv')
    for ci,cl in enumerate(classes):
        count=len({g for g,y in zip(groups,labels) if y==ci})
        print(f'{cl}: {labels.count(ci)} valid segments, {count} candidate recordings')
        if count<3:raise ValueError(f'{cl}: fewer than three valid recording groups; inspect invalid_2d_files.csv')
    yy=np.asarray(labels); gg=np.asarray(groups)
    folder_index=pd.DataFrame({'path':[str(p.relative_to(original_root)) for p in paths],'source_label':[classes[i] for i in yy],'candidate_recording_id':gg,'segment_id':[int(re.search(r'(?i)[_-]segment[_-]?(\d+)$',p.stem).group(1)) for p in paths]})
    assert folder_index.groupby('candidate_recording_id').source_label.nunique().eq(1).all(), 'Conflicting source labels for filename group'
    assert not folder_index.duplicated(['candidate_recording_id','segment_id']).any(), 'Repeated segment IDs in filename group'
    folder_index.to_csv(BASE_WORK/'original_recording_candidates.csv',index=False)
    print(folder_index.groupby('source_label').agg(segments=('path','size'),recordings=('candidate_recording_id','nunique')))
    folder_verified=bool(VERIFY_FOLDER_RECORDING_IDS and ORIGINAL_PROVENANCE_NOTE.strip())
    print('Original folder provenance:', 'user-documented' if folder_verified else 'UNVERIFIED: filename-grouped exploratory only')
    RUN_ORIGINAL_FOLDER_BENCHMARK=folder_verified or RUN_PROVISIONAL_FOLDER_BENCHMARK


# %% Cell 20
if RUN_ORIGINAL_FOLDER_BENCHMARK:
    # Load original images independently; no CSV scaler or encoder weights reused.
    raw_images=[]; lowres=[]; raw_hashes=[]
    print(f"Preparing {len(paths)} validated original 2D inputs",flush=True)
    for idx,p in enumerate(paths):
        if idx % 500 == 0: print(f"Loading original 2D: {idx}/{len(paths)}",flush=True)
        a=load_matrix_or_signal(p)
        raw_hashes.append(hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest())
        im=Image.fromarray(a.astype(np.float32))
        raw_images.append(np.asarray(im.resize((IMG_SIZE,IMG_SIZE),Image.Resampling.BILINEAR),np.float32))
        lowres.append(np.asarray(im.resize((16,16),Image.Resampling.BILINEAR),np.float32).ravel())
    raw_images=np.stack(raw_images)
    orig_uf,orig_flags=similarity_components(lowres,gg,IMAGE_SIM_THRESHOLD,BASE_WORK/'original_similarity_flags.csv',absolute=False)
    # Exact original and resized duplicates are also linked before splitting.
    seen={}
    for i,a in enumerate(raw_images):
        for h in ('raw:'+raw_hashes[i],'resized:'+hashlib.sha256(a.tobytes()).hexdigest()):
            if h in seen:orig_uf.union(gg[i],gg[seen[h]])
            else:seen[h]=i
    orig_components=np.array([orig_uf.find(k) for k in gg])
    tr2,va2,te2=component_split(yy,orig_components,SPLIT_SEED)
    if SMOKE:
        tr2,va2,te2=[np.array([j for j in ix if gg[j] in {gg[ix[yy[ix]==k][0]] for k in range(3)}]) for ix in (tr2,va2,te2)]
    # Fit normalization from native training intensity only.
    extrema=[(float(a.min()),float(a.max())) for a in (load_matrix_or_signal(paths[j]) for j in tr2)]
    ORIG_MIN=min(a for a,b in extrema); ORIG_MAX=max(b for a,b in extrema); assert ORIG_MAX>ORIG_MIN
    orig_images=np.clip((raw_images-ORIG_MIN)/(ORIG_MAX-ORIG_MIN),0,1).astype(np.float32)
    def assert_disjoint(values,parts):
        sets=[set(np.asarray(values)[ix]) for ix in parts]
        assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    for values in (gg,orig_components,raw_hashes,[hashlib.sha256(a.tobytes()).hexdigest() for a in orig_images]):assert_disjoint(values,(tr2,va2,te2))
    (BASE_WORK/'original_normalization.json').write_text(json.dumps({'min':ORIG_MIN,'max':ORIG_MAX,'fit':'original train only','filename_provenance_verified':folder_verified}))
    folder_index['component']=orig_components
    folder_index['split']='excluded_smoke'
    for name,ix in zip(['train','validation','test'],(tr2,va2,te2)):folder_index.loc[ix,'split']=name
    folder_index.to_csv(BASE_WORK/'original_split_audit.csv',index=False)
    class ArrayPairDS(Dataset):
        def __init__(self,x,im,y):self.x=np.asarray(x,np.float32);self.im=np.asarray(im,np.float32);self.y=np.asarray(y,np.int64)
        def __len__(self):return len(self.y)
        def __getitem__(self,i):return torch.from_numpy(self.x[i][None]),torch.from_numpy(self.im[i][None]),torch.tensor(self.y[i],dtype=torch.long)
    def seed_all(seed):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    def metrics_for(res,group_ids):
        f=pd.DataFrame({'group':group_ids,'true':res['y'],**{f'p{k}':res['prob'][:,k] for k in range(3)}})
        assert f.groupby('group').true.nunique().eq(1).all()
        r=f.groupby('group').agg(true=('true','first'),p0=('p0','mean'),p1=('p1','mean'),p2=('p2','mean'))
        pr=r[['p0','p1','p2']].to_numpy(); pred=pr.argmax(1)
        return dict(accuracy=res['acc'],macro_f1=res['f1'],auc=roc_auc_score(res['y'],res['prob'],multi_class='ovr',average='macro',labels=[0,1,2]),recording_accuracy=float((pred==r.true).mean()),recording_macro_f1=float(precision_recall_fscore_support(r.true,pred,labels=[0,1,2],zero_division=0)[2].mean()),recording_auc=roc_auc_score(r.true,pr,multi_class='ovr',average='macro',labels=[0,1,2])),r.assign(pred=pred)
    # Reuse fit with task-specific training labels and isolated checkpoint directories.
    from contextlib import contextmanager
    @contextmanager
    def task_context(labels_train,directory):
        global ytr,WORK
        prev_y,prev_work=ytr,WORK
        ytr=np.asarray(labels_train);WORK=directory;WORK.mkdir(parents=True,exist_ok=True)
        try:yield
        finally:ytr,WORK=prev_y,prev_work
    print(f"Original split sizes: {len(tr2)}, {len(va2)}, {len(te2)}",flush=True)
    orig_metrics=[]
    ds2=[ArrayPairDS(np.zeros((len(ix),178),np.float32),orig_images[ix],yy[ix]) for ix in (tr2,va2,te2)]
    for seed in TRAIN_SEEDS:
        print(f'Original 2D training seed {seed}',flush=True)
        seed_all(seed)
        with task_context(yy[tr2],BASE_WORK/'original_folder'/str(seed)):
            orig_model=ImageBaseline()
            hist=fit(orig_model,loader(ds2[0],True),loader(ds2[1]),ORIGINAL_EPOCHS,3e-4,'csv_stft_baseline')
            hist.to_csv(WORK/'history.csv',index=False)
            res=score(orig_model,loader(ds2[2]),full=True)
            met,recpred=metrics_for(res,gg[te2]);recpred.to_csv(WORK/'recording_predictions.csv')
            orig_metrics.append(dict(seed=seed,**met))
    orig_metrics=pd.DataFrame(orig_metrics);orig_metrics.to_csv(BASE_WORK/'original_per_seed_metrics.csv',index=False)
    orig_summary=orig_metrics.drop(columns='seed').agg(['mean','std'])
    orig_summary.to_csv(BASE_WORK/'original_mean_std.csv')
    print(orig_summary.to_string())
    mark('original_2d','SMOKE_PASS' if SMOKE else ('EXECUTED' if folder_verified else 'EXPLORATORY_EXECUTED'),'Independent three-seed benchmark; filename identity requires provenance')
    print('ORIGINAL BENCHMARK:', 'documented filename groups' if folder_verified else 'EXPLORATORY filename groups; provenance not verified')
else:
    print('Original folder unavailable or provisional benchmark disabled.')
    mark('original_2d','BLOCKED','Missing folder or disabled benchmark')


# %% Cell 21
# ## 7. Verified original two-dataset fusion (conditional)
# The original image folder and CSV are not assumed to describe identical observations. A verified manifest is required. No random pairing, class-based pairing, or transfer of weights from separate splits. The new split is constructed jointly from both sources' recording and duplicate components. Original image labels and CSV labels must have documented compatible meanings; the default manifest excludes any assumed equivalence. Previous held-out data have already been inspected, so revised results are retrospective, not a fresh confirmatory study. Independent external validation remains necessary.

# %% Cell 22
# Manifest contract: csv_identifier,image_path (relative to finaldata_3class).
# One-to-one matched observation only, with documented label compatibility and source provenance.
if PAIR_MANIFEST.is_file() and PAIR_PROVENANCE_VERIFIED and PAIR_PROVENANCE_NOTE.strip() and RUN_ORIGINAL_FOLDER_BENCHMARK and folder_verified and CSV_PROVENANCE_VERIFIED and CSV_PROVENANCE_NOTE.strip() and VERIFIED_LABEL_MAP is not None:
    pairs=pd.read_csv(PAIR_MANIFEST,dtype=str)
    assert {'csv_identifier','image_path'}<=set(pairs.columns) and not pairs[['csv_identifier','image_path']].isna().any().any()
    assert not pairs.csv_identifier.duplicated().any() and not pairs.image_path.duplicated().any()
    ci=df.reset_index().set_index('Unnamed')['index']; ii=folder_index.reset_index().set_index('path')['index']
    missing_csv=set(pairs.csv_identifier)-set(ci.index)
    missing_img=set(pairs.image_path)-set(ii.index)
    if missing_csv or missing_img:
        raise ValueError(f'Pair manifest references unavailable or rejected inputs: CSV={len(missing_csv)}, images={len(missing_img)}. Inspect invalid_2d_files.csv and original_alternate_files.csv; do not invent pairs.')
    a=ci.loc[pairs.csv_identifier].to_numpy(); b=ii.loc[pairs.image_path].to_numpy()
    assert set(VERIFIED_LABEL_MAP)==set(classes) and set(VERIFIED_LABEL_MAP.values())=={0,1,2}, 'Document a bijective common-task label map'
    paired_image_labels=np.array([VERIFIED_LABEL_MAP[classes[k]] for k in yy[b]])
    assert len(a)>0 and np.array_equal(y[a],paired_image_labels), 'Label mismatch; do not assume Tumor equals epileptogenic zone'
    assert len(set(a))==len(a) and len(set(b))==len(b)
    # Mapping must reflect the same observation; no class-only matching.
    mapping_audit=pd.DataFrame({'csv_recording':g[a],'image_recording':gg[b]})
    mapping_audit.to_csv(BASE_WORK/'paired_recording_correspondence.csv',index=False)
    # Link both source components using verified matched observations.
    ca=np.array(['csv:'+k for k in csv_components[a]]); cb=np.array(['img:'+k for k in orig_components[b]])
    joint=UnionGroups(list(ca)+list(cb))
    for x,z in zip(ca,cb):joint.union(x,z)
    jgroups=np.array([joint.find(x) for x in ca]); pt,pv,pe=component_split(y[a],jgroups,SPLIT_SEED)
    if SMOKE:
        pt,pv,pe=[ix[np.isin(jgroups[ix],[jgroups[ix[y[a[ix]]==k][0]] for k in range(3)])] for ix in (pt,pv,pe)]
    for values in (ca,cb,jgroups,g[a],gg[b]):assert_disjoint(values,(pt,pv,pe))
    # Fit both transforms on paired TRAIN ONLY; no independent benchmark weights reused.
    pair_scaler=StandardScaler().fit(X_raw[a[pt]])
    extrema=[(float(im.min()),float(im.max())) for im in (load_matrix_or_signal(paths[j]) for j in b[pt])]
    mn=min(v[0] for v in extrema);mx=max(v[1] for v in extrema);assert mx>mn
    pim=np.clip((raw_images[b]-mn)/(mx-mn),0,1).astype(np.float32)
    assert_disjoint([hashlib.sha256(im.tobytes()).hexdigest() for im in pim],(pt,pv,pe))
    joblib.dump(pair_scaler,BASE_WORK/'paired_train_scaler.joblib')
    (BASE_WORK/'paired_normalization.json').write_text(json.dumps({'min':mn,'max':mx,'fit':'paired train only','label_map':VERIFIED_LABEL_MAP}))
    px=pair_scaler.transform(X_raw[a]).astype(np.float32); py=y[a]
    pds=[ArrayPairDS(px[ix],pim[ix],py[ix]) for ix in (pt,pv,pe)]
    pd.DataFrame({'csv_identifier':pairs.csv_identifier,'image_path':pairs.image_path,'component':jgroups,'split':np.select([np.isin(np.arange(len(a)),ix) for ix in (pt,pv,pe)],['train','validation','test'],default='excluded_smoke')}).to_csv(BASE_WORK/'paired_split_audit.csv',index=False)
    pair_metrics=[]; pair_recordings=[]
    for seed in TRAIN_SEEDS:
        seed_all(seed)
        with task_context(py[pt],BASE_WORK/'verified_original_fusion'/str(seed)):
            dl,dv,dt=loader(pds[0],True),loader(pds[1]),loader(pds[2])
            sig_model=SignalBaseline(); im_model=ImageBaseline()
            fit(sig_model,dl,dv,BASELINE_EPOCHS,3e-4,'csv_signal_baseline');fit(im_model,dl,dv,BASELINE_EPOCHS,3e-4,'csv_stft_baseline')
            for name,model in [('signal',sig_model),('image',im_model),('cross_attention',FusionNetwork().to(device)),('concat_only',ConcatFusion().to(device))]:
                if name in ('cross_attention','concat_only'):
                    model.signal.load_state_dict(sig_model.encoder.state_dict());model.image.load_state_dict(im_model.encoder.state_dict())
                    for enc in (model.signal,model.image):
                        for param in enc.parameters():param.requires_grad=False
                    fit(model,dl,dv,FUSION_HEAD_EPOCHS,3e-4,name+'_head')
                    freq=np.bincount(py[pt],minlength=3).astype(np.float32)
                    criterion=nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(freq.sum()/(3*np.maximum(freq,1))),device=device))
                    head_loss=score(model,dv,criterion)['loss']
                    for param in model.parameters():param.requires_grad=True
                    fit(model,dl,dv,FUSION_FINETUNE_EPOCHS,7e-5,name+'_ft')
                    if head_loss < score(model,dv,criterion)['loss']:
                        model.load_state_dict(torch.load(WORK/(name+'_head_best.pt'),map_location=device,weights_only=True))
                    torch.save(model.state_dict(),WORK/(name+'_selected.pt'))
                res=score(model,dt,full=True);met,r=metrics_for(res,g[a[pe]])
                r.to_csv(WORK/(name+'_recording_predictions.csv'));pair_metrics.append(dict(seed=seed,model=name,**met));pair_recordings.append(r.reset_index().assign(seed=seed,model=name))
    pair_metrics=pd.DataFrame(pair_metrics);pair_metrics.to_csv(BASE_WORK/'verified_pair_metrics.csv',index=False)
    pair_summary=pair_metrics.drop(columns='seed').groupby('model').agg(['mean','std'])
    pair_summary.to_csv(BASE_WORK/'verified_pair_mean_std.csv')
    print(pair_summary.to_string())
    pr=pd.concat(pair_recordings);pr.to_csv(BASE_WORK/'verified_pair_recording_predictions.csv',index=False)
    primary=pr[pr.seed==TRAIN_SEEDS[0]]
    f=primary[primary.model=='cross_attention'].set_index('group').sort_index()
    tests=[]
    for comparator in ('signal','concat_only'):
        q=primary[primary.model==comparator].set_index('group').sort_index()
        assert q.index.equals(f.index) and q.true.equals(f.true)
        wins,losses,pvalue=mcnemar_exact(q.pred==q.true,f.pred==f.true)
        tests.append(dict(comparison=comparator+' vs cross_attention',fusion_wins=wins,fusion_losses=losses,p_value=pvalue,seed=TRAIN_SEEDS[0]))
    pd.DataFrame(tests).to_csv(BASE_WORK/'verified_pair_mcnemar.csv',index=False)
    mark('original_fusion','SMOKE_PASS' if SMOKE else 'EXECUTED','Verified-metadata gated paired experiment')
else:
    print('VERIFIED ORIGINAL FUSION BLOCKED: need true one-to-one manifest, explicit label map and documented CSV/image/pair provenance. No fabricated pairs.')
    mark('original_fusion','BLOCKED','Missing verified pairing, label map, source documentation or original 2D data')


# %% Cell 23
# ## 8. Final execution checklist
# A successful code path does not establish complete absence of leakage or statistical superiority. Results from different tasks are not pooled.

# %% Cell 24
print(pd.DataFrame(RUN_STATUS).T.to_string())
print('Output directory:',BASE_WORK)
print('Recording provenance:',bool(CSV_PROVENANCE_VERIFIED and CSV_PROVENANCE_NOTE.strip()))
print('Patient overlap, shifted/near duplicates beyond the configured screening, and cross-source provenance require independent evidence.')
print('Do not report smoke-test metrics as research results.')