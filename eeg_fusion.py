# %% Cell 1
# # EEG dual-representation classification — twin-grouped cross-validation protocol
# Recording IDs reconstructed from CSV identifiers; verify provenance before publication.
# Different recordings that are near-copies of each other ("twins", e.g. neighbouring electrodes recorded at the same time) are grouped before splitting.
# Evaluation is grouped 5-fold cross-validation: every recording is tested exactly once, twins never cross train/validation/test, and all transforms are fitted on each fold's training data only. Pooled out-of-fold McNemar tests compare fusion with every baseline.
# The 2D folder (finaldata_3class) holds the same 500 Bonn recordings as the CSV. Each 2D recording is matched to its CSV recording by signal correlation, so the 1D + 2D fusion uses the SAME twin groups and the SAME folds (Sections 6-7).

# %% Cell 2
import os, random, warnings, glob, copy, json, time
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.signal import stft
from PIL import Image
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
TRAIN_SEEDS=[42]  # training seeds per fold; e.g. [42,123,2026] adds seed variability (run time x3)
SPLIT_SEED=42
N_FOLDS=5  # grouped cross-validation: each recording is tested exactly once
INNER_VAL_SPLITS=5  # validation = 1/5 of each fold's development recordings (~16% of all data)
TWIN_XCORR_THRESHOLD=0.7  # recordings whose max |cross-correlation| over all lags >= this are kept together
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
RUN_2D_FUSION = True  # Sections 6-7: 2D folder check, 2D->CSV recording map and paired 1D + 2D fusion
MAP_MIN_CORR = 0.8  # each 2D recording must match its CSV recording with mean Pearson r >= this
MAP_TIE_MARGIN = 0.05  # any other CSV recording scoring within this margin must be a twin of the match
CSV_PROVENANCE_VERIFIED = False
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
for stage in ('csv_audit','primary_training','saliency','data_2d','paired_fusion'):
    mark(stage,'PENDING')
if SMOKE:
    TRAIN_SEEDS=[42,123,2026]; BASELINE_EPOCHS=1; FUSION_HEAD_EPOCHS=1; FUSION_FINETUNE_EPOCHS=1; MIN_BASELINE_EPOCHS=1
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
    original_root=None; RUN_2D_FUSION=False
    print('2D folder unavailable; Sections 6-7 skipped.')
    mark('data_2d','BLOCKED','2D folder missing'); mark('paired_fusion','BLOCKED','2D folder missing')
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

def assert_disjoint(values,parts):
    sets=[set(np.asarray(values)[ix]) for ix in parts]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]), 'Value shared between partitions'

# --- Twin screening -----------------------------------------------------------
# (1) Row level: near-identical 178-sample segments from different recordings (previous protocol, kept).
csv_uf,csv_flags=similarity_components(X_raw,g,EEG_SIM_THRESHOLD,BASE_WORK/'eeg_similarity_flags.csv')
rec=audit.index.to_numpy(); labs=audit.original_label.to_numpy()
# (2) Recording level: rebuild each 23-segment recording (segments are consecutive) and compute the
#     maximum |normalised cross-correlation| over all time lags for every pair of recordings.
#     Near-copies of the same EEG (e.g. neighbouring electrodes recorded simultaneously) score high
#     even when no single segment pair is almost identical.
def recording_xcorr(X, groups, segments, recordings):
    sig=np.stack([X[groups==r][np.argsort(segments[groups==r])].ravel() for r in recordings]).astype(np.float64)
    sig=(sig-sig.mean(1,keepdims=True))/np.maximum(sig.std(1,keepdims=True),1e-12)
    n=sig.shape[1]; F=np.fft.rfft(sig,2*n); m=len(recordings)
    best=np.zeros((m,m)); lag=np.zeros((m,m),dtype=int)
    for i in range(m):
        cc=np.abs(np.fft.irfft(F[i]*np.conj(F),2*n))/n
        k=cc.argmax(1); best[i]=cc[np.arange(m),k]; lag[i]=np.where(k<n,k,k-2*n)
    np.fill_diagonal(best,0)
    return best,lag
rec_xcorr,rec_lag=recording_xcorr(X_raw,g,df['segment_id'].to_numpy(),rec)
twins=UnionGroups(rec)
for a,b,*_ in csv_flags: twins.union(g[a],g[b])
I,J=np.where(np.triu(rec_xcorr>=TWIN_XCORR_THRESHOLD,1))
for i,j in zip(I,J): twins.union(rec[i],rec[j])
pd.DataFrame({'recording_a':rec[I],'recording_b':rec[J],'max_abs_xcorr':rec_xcorr[I,J],'lag_samples':rec_lag[I,J],'original_label_a':labs[I],'original_label_b':labs[J]}).sort_values('max_abs_xcorr',ascending=False).to_csv(BASE_WORK/'recording_twin_pairs.csv',index=False)
rec_group=np.array([twins.find(r) for r in rec])
csv_components=np.array([twins.find(k) for k in g])  # twin group of every CSV row
group_sizes=pd.Series(rec_group).value_counts()
mixed_groups=int(pd.DataFrame({'gr':rec_group,'lab':labs}).groupby('gr').lab.nunique().gt(1).sum())
pd.DataFrame({'recording_id':rec,'twin_group':rec_group,'original_label':labs}).to_csv(BASE_WORK/'recording_groups.csv',index=False)
print(f'Twin screening: {len(I)} recording pairs with max |xcorr| >= {TWIN_XCORR_THRESHOLD}, {len(csv_flags)} near-identical segment pairs')
print(f'Twin groups: {len(group_sizes)} (largest {group_sizes.max()} recordings; {int((group_sizes>1).sum())} groups contain twins; {mixed_groups} contain more than one original label)')

# --- Grouped cross-validation folds (recording level) ----------------------------
from sklearn.model_selection import StratifiedGroupKFold
def grouped_cv_folds(labels, groups, n_folds, inner_splits, seed):
    # Fixed protocol: first class-complete candidate, no performance-based selection.
    labels=np.asarray(labels); groups=np.asarray(groups); idx=np.arange(len(labels)); classes=set(labels)
    for attempt in range(100):
        s=seed+attempt; folds=[]
        outer=StratifiedGroupKFold(n_splits=n_folds,shuffle=True,random_state=s)
        for k,(dev,test) in enumerate(outer.split(idx,labels,groups)):
            inner=StratifiedGroupKFold(n_splits=inner_splits,shuffle=True,random_state=s+1000+k)
            a,b=next(inner.split(dev,labels[dev],groups[dev]))
            folds.append((dev[a],dev[b],test))
        if all(set(labels[p])==classes for f in folds for p in f):
            return folds,s
    raise ValueError('No class-complete grouped cross-validation found; inspect twin groups.')
cv_folds,cv_seed=grouped_cv_folds(labs,rec_group,N_FOLDS,INNER_VAL_SPLITS,SPLIT_SEED)
tested=np.concatenate([f[2] for f in cv_folds])
assert len(tested)==len(rec) and len(set(tested))==len(rec), 'Every recording must be tested exactly once'
fold_table=[]
for k,(a,b,c) in enumerate(cv_folds):
    assert len(set(a)|set(b)|set(c))==len(rec) and len(a)+len(b)+len(c)==len(rec)
    assert_disjoint(rec_group,(a,b,c))
    for name,p in zip(('train','validation','test'),(a,b,c)):
        fold_table+= [dict(fold=k,recording_id=rec[r],twin_group=rec_group[r],original_label=labs[r],partition=name) for r in p]
fold_table=pd.DataFrame(fold_table); fold_table.to_csv(BASE_WORK/'cv_folds.csv',index=False)
FOLD_ROWS=[tuple(np.flatnonzero(np.isin(g,rec[p])) for p in f) for f in cv_folds]
assert all(csv_components[a]==csv_components[b] for a,b,*_ in csv_flags)
for tr,va,te in FOLD_ROWS:
    for values in (g,csv_components,hashes): assert_disjoint(values,(tr,va,te))
fold_report=fold_table.groupby(['fold','partition']).agg(recordings=('recording_id','size'),twin_groups=('twin_group','nunique'),**{f'original_{j}':('original_label',lambda s,j=j:int((s==j).sum())) for j in range(1,6)})
print(fold_report.to_string()); fold_report.to_csv(BASE_WORK/'cv_fold_report.csv')
mark('csv_audit','PASS','Structural reconstruction, twin screening and grouped folds checked; provenance remains conditional')
(BASE_WORK/'split_audit.json').write_text(json.dumps(dict(group_column=GROUP_COLUMN,recordings=int(len(rec)),exact_duplicate_count=0,
    row_similarity_threshold=EEG_SIM_THRESHOLD,row_similarity_flags=len(csv_flags),twin_xcorr_threshold=TWIN_XCORR_THRESHOLD,twin_pairs=int(len(I)),
    twin_groups=int(len(group_sizes)),largest_twin_group=int(group_sizes.max()),n_folds=N_FOLDS,inner_val_splits=INNER_VAL_SPLITS,cv_seed=int(cv_seed),
    provenance_verified=bool(CSV_PROVENANCE_VERIFIED and CSV_PROVENANCE_NOTE),smoke=SMOKE,
    csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest()),indent=2))



# %% Cell 4
# ## 1. EDA on CSV — distribution, histogram, waveform, spectrogram
# 
# The STFT uses a **relative sample-frequency scale** (`fs=1`). Without a verified sampling frequency, do not label the axis in Hz.
# EDA uses fold 0's training rows only. In the cross-validation every fold refits the scaler and the spectrogram range on its own training rows.

# %% Cell 5
STFT_NPERSEG=64; STFT_NOVERLAP=60
def raw_spec(sig, overlap=STFT_NOVERLAP):
    sig=np.asarray(sig,np.float32).ravel(); n=min(STFT_NPERSEG,len(sig))
    _,_,z=stft(sig,fs=1.0,nperseg=n,noverlap=min(overlap,n-1),boundary=None,padded=False)
    return np.log1p(np.abs(z)).astype(np.float32)
# Use raw EEG for STFT, preserving relative amplitude; one global range fitted on TRAINING rows only.
def spec_range(raw_rows):
    lo,hi=np.inf,-np.inf
    for row in raw_rows:
        s=raw_spec(row); lo=min(lo,float(s.min())); hi=max(hi,float(s.max()))
    assert hi>lo
    return lo,hi
def signal_to_image(sig,lo,hi,out_size=IMG_SIZE):
    spec=np.clip((raw_spec(sig)-lo)/(hi-lo),0,1)
    return np.asarray(Image.fromarray(spec.astype(np.float32)).resize((out_size,out_size),Image.Resampling.BILINEAR),dtype=np.float32)
tr0=FOLD_ROWS[0][0]; ytr0=y[tr0]; lo0,hi0=spec_range(X_raw[tr0])
print('Old/new STFT shapes:',raw_spec(X_raw[tr0[0]],32).shape,raw_spec(X_raw[tr0[0]],60).shape)
print('Fold 0 training STFT min/max:',lo0,hi0)
fig,ax=plt.subplots(1,2,figsize=(10,4))
for a,ov in zip(ax,[32,60]):
    a.imshow(raw_spec(X_raw[tr0[0]],ov),origin='lower',aspect='auto',vmin=lo0,vmax=hi0,cmap='magma');a.set_title(f'Overlap {ov}')
plt.tight_layout();plt.savefig(BASE_WORK/'stft_comparison.png');plt.show();plt.close()

# Train-only EDA plots (fold 0 training rows).
fig, axes = plt.subplots(2,2,figsize=(12,8))
axes[0,0].bar(range(3),np.bincount(ytr0,minlength=3))
axes[0,0].set_xticks(range(3),['Other','Seizure','Epileptogenic zone'],rotation=10)
axes[0,0].set_title('Training class distribution (fold 0)')
for lab in range(3):
    rows=X_raw[tr0[ytr0==lab]]
    axes[0,1].hist(rows[:80].ravel(),bins=50,alpha=.42,label=CLASS_NAMES[lab],density=True)
    axes[1,0].plot(rows[0],label=CLASS_NAMES[lab],alpha=.8)
axes[0,1].legend(fontsize=7); axes[0,1].set_title('Raw amplitude (train only)')
axes[1,0].legend(fontsize=7); axes[1,0].set_title('Raw EEG examples (train only)')
axes[1,1].imshow(signal_to_image(X_raw[tr0[0]],lo0,hi0),origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=1)
axes[1,1].set_title('Globally normalized STFT (train only)')
plt.tight_layout();plt.savefig(BASE_WORK/'training_eda.png');plt.show();plt.close()


# %% Cell 6
class PairedEEG(Dataset):
    def __init__(self,signals,raw,labels,spec_lo,spec_hi):
        self.x=np.asarray(signals,np.float32);self.y=np.asarray(labels,np.int64)
        self.images=np.stack([signal_to_image(row,spec_lo,spec_hi) for row in raw])
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return torch.from_numpy(self.x[i][None]),torch.from_numpy(self.images[i][None]),torch.tensor(self.y[i],dtype=torch.long)
# No augmentation: ensures exact raw/standardized correspondence across branches.
def loader(ds,shuffle=False):return DataLoader(ds,batch_size=BATCH,shuffle=shuffle,num_workers=NUM_WORKERS,pin_memory=device.type=='cuda')
def prepare_fold(fold,tr,va,te,out_dir):
    # Fit every data transform on this fold's TRAINING rows only, then build matched signal/STFT datasets.
    out_dir.mkdir(parents=True,exist_ok=True)
    scaler=StandardScaler().fit(X_raw[tr]); joblib.dump(scaler,out_dir/'csv_train_only_scaler.joblib')
    lo,hi=spec_range(X_raw[tr])
    (out_dir/'stft_config.json').write_text(json.dumps(dict(nperseg=STFT_NPERSEG,noverlap=STFT_NOVERLAP,minimum=lo,maximum=hi,source='raw EEG',fit=f'fold {fold} train only'),indent=2))
    clipped={name:float(np.mean([((s<lo)|(s>hi)).mean() for s in map(raw_spec,X_raw[ix])])) for name,ix in (('validation',va),('test',te))}
    np.savez(out_dir/'split_indices.npz',train=tr,val=va,test=te)
    print(f'Fold {fold}: rows train/val/test = {len(tr)}/{len(va)}/{len(te)}; STFT range {lo:.3f}-{hi:.3f} (train); clipped fraction val={clipped["validation"]:.5f} test={clipped["test"]:.5f}',flush=True)
    sets={name:PairedEEG(scaler.transform(X_raw[ix]).astype(np.float32),X_raw[ix],y[ix],lo,hi) for name,ix in (('train',tr),('validation',va),('test',te))}
    return dict(fold=fold,test_rows=te,train_labels=y[tr],**sets)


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
# Inside every fold the test recordings are **not** used for scheduling, checkpoint selection, early stopping, class weighting or tuning; those use the fold's own training/validation recordings. Report final results after all choices are made.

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
    f1=precision_recall_fscore_support(true,pred,labels=[0,1,2],average=None,zero_division=0)[2].mean()
    result={'loss':loss_sum/tot if criterion is not None else None,'acc':acc,'f1':f1}
    if full:result.update(y=true,prob=probs,pred=pred)
    return result

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def weighted_criterion(train_labels):
    # Class weights from TRAINING labels only.
    freq=np.bincount(np.asarray(train_labels),minlength=3).astype(np.float32)
    weights=np.sqrt(freq.sum()/(3*np.maximum(freq,1)))
    return nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device))

BASELINE_NAMES=('signal_baseline','image_baseline')  # single-branch models: at least MIN_BASELINE_EPOCHS
def fit(model,train_dl,val_dl,epochs,lr,name,*,train_labels,out_dir,weight_decay=1e-4,patience=PATIENCE):
    # train_labels: TRAINING labels of this task (class weights); out_dir: where this task's checkpoints go.
    model=model.to(device)
    criterion=weighted_criterion(train_labels)
    optimizer=AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=weight_decay)
    scheduler=ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3)
    history=[]; best=float('inf');bad=0
    ckpt=out_dir/f'{name}_best.pt'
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
            if bad>=patience and epoch >= (MIN_BASELINE_EPOCHS if name in BASELINE_NAMES else 1):
                print('Early stop based on validation loss.');break
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    assert len(history)>=min(epochs, MIN_BASELINE_EPOCHS) if name in BASELINE_NAMES else len(history)>0
    return pd.DataFrame(history)

def show_history(hist,name):
    fig,ax=plt.subplots(1,3,figsize=(14,3))
    ax[0].plot(hist.epoch,hist.train_loss,label='train');ax[0].plot(hist.epoch,hist.val_loss,label='val');ax[0].legend();ax[0].set_title(name+' loss')
    ax[1].plot(hist.epoch,hist.train_acc,label='train');ax[1].plot(hist.epoch,hist.val_acc,label='val');ax[1].legend();ax[1].set_title(name+' accuracy')
    ax[2].plot(hist.epoch,hist.val_f1);ax[2].set_title(name+' validation macro F1');plt.tight_layout();plt.show()

# %% Cell 11
def train_seed(seed,data,out_dir):
    # Trains all four models for one fold and one seed, using only that fold's train/validation recordings.
    # The image branch is the CSV STFT in Section 3 and the original CWT PNG in Section 7 (same protocol).
    out_dir.mkdir(parents=True,exist_ok=True)
    seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    train_dl=loader(data['train'],True);val_dl=loader(data['validation'])
    kw=dict(train_labels=data['train_labels'],out_dir=out_dir)
    # Stage A: independent encoder pretraining, train/validation only
    signal_model=SignalBaseline()
    signal_hist=fit(signal_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'signal_baseline',**kw)
    image_model=ImageBaseline()
    image_hist=fit(image_model,train_dl,val_dl,BASELINE_EPOCHS,3e-4,'image_baseline',**kw)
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
    head_hist=fit(fusion,train_dl,val_dl,FUSION_HEAD_EPOCHS,3e-4,'fusion_head',**kw)
    # Stage C: jointly fine-tune everything with low LR
    for p in fusion.parameters():p.requires_grad=True
    ft_hist=fit(fusion,train_dl,val_dl,FUSION_FINETUNE_EPOCHS,7e-5,'fusion_joint_finetune',**kw)
    # Compare head-only vs jointly fine-tuned checkpoints using *validation* only.
    # This decision never looks at the held-out test.
    head_check=FusionNetwork().to(device)
    head_check.load_state_dict(torch.load(out_dir/'fusion_head_best.pt',map_location=device,weights_only=True))
    select_criterion=weighted_criterion(data['train_labels'])
    val_head=score(head_check,val_dl,select_criterion)['loss']
    val_ft=score(fusion,val_dl,select_criterion)['loss']
    if val_head < val_ft:
        fusion.load_state_dict(head_check.state_dict()); selected='head_only'
    else:selected='joint_finetune'
    print('Selected fusion checkpoint by validation loss:',selected)
    torch.save(fusion.state_dict(),out_dir/'FINAL_FUSION_model.pt')
    # Matched concatenation-only ablation; validation chooses the stage.
    concat=ConcatFusion().to(device)
    concat.signal.load_state_dict(signal_model.encoder.state_dict())
    concat.image.load_state_dict(image_model.encoder.state_dict())
    for encoder in (concat.signal,concat.image):
        for param in encoder.parameters(): param.requires_grad=False
    concat_head_hist=fit(concat,train_dl,val_dl,FUSION_HEAD_EPOCHS,3e-4,'concat_head',**kw)
    concat_head_loss=score(concat,val_dl,select_criterion)['loss']
    for param in concat.parameters(): param.requires_grad=True
    concat_ft_hist=fit(concat,train_dl,val_dl,FUSION_FINETUNE_EPOCHS,7e-5,'concat_ft',**kw)
    if concat_head_loss < score(concat,val_dl,select_criterion)['loss']:
        concat.load_state_dict(torch.load(out_dir/'concat_head_best.pt',map_location=device,weights_only=True))
    torch.save(concat.state_dict(),out_dir/'FINAL_CONCAT_model.pt')
    for name,hist in [('signal',signal_hist),('image',image_hist),('fusion_head',head_hist),('fusion_ft',ft_hist),('concat_head',concat_head_hist),('concat_ft',concat_ft_hist)]: hist.to_csv(out_dir/f'{name}_history.csv',index=False)
    return {'signal':signal_model,'stft':image_model,'cross_attention':fusion,'concat_only':concat}


# %% Cell 12
from scipy.stats import binomtest
MODEL_NAMES=['signal','stft','cross_attention','concat_only']
METRIC_COLS=['accuracy','macro_f1','macro_ovr_auc','recording_accuracy','recording_macro_f1','recording_macro_ovr_auc']
def mcnemar_exact(a,b):
    a=np.asarray(a,dtype=bool);b=np.asarray(b,dtype=bool)
    assert a.ndim==b.ndim==1 and a.shape==b.shape and a.size>0
    n01=int((~a&b).sum());n10=int((a&~b).sum())
    return n01,n10,float(binomtest(n01,n01+n10,.5).pvalue) if n01+n10 else 1.0
def recording_table(frame):
    # One prediction per recording: mean of its segment probabilities.
    r=frame.groupby('recording_id').agg(fold=('fold','first'),seed=('seed','first'),model=('model','first'),twin_group=('twin_group','first'),
        true=('true','first'),p0=('p0','mean'),p1=('p1','mean'),p2=('p2','mean')).reset_index()
    r['pred']=r[['p0','p1','p2']].to_numpy().argmax(1)
    return r
def metric_dict(seg,rec_tab):
    f1=lambda t,p: float(precision_recall_fscore_support(t,p,labels=[0,1,2],average=None,zero_division=0)[2].mean())
    auc_=lambda t,P: float(roc_auc_score(t,P,multi_class='ovr',average='macro',labels=[0,1,2]))
    P=seg[['p0','p1','p2']].to_numpy(); t=seg['true'].to_numpy(); RP=rec_tab[['p0','p1','p2']].to_numpy(); rt=rec_tab['true'].to_numpy()
    return dict(accuracy=float((P.argmax(1)==t).mean()),macro_f1=f1(t,P.argmax(1)),macro_ovr_auc=auc_(t,P),
                recording_accuracy=float((RP.argmax(1)==rt).mean()),recording_macro_f1=f1(rt,RP.argmax(1)),recording_macro_ovr_auc=auc_(rt,RP))

all_metrics=[]; oof_segments=[]; oof_recordings=[]; saliency_model=saliency_data=None
for fold,(tr,va,te) in enumerate(FOLD_ROWS):
    fold_dir=BASE_WORK/f'fold_{fold}'
    data=prepare_fold(fold,tr,va,te,fold_dir)
    test_dl=loader(data['test'])
    for seed in TRAIN_SEEDS:
        print(f'===== Fold {fold+1}/{len(FOLD_ROWS)}, seed {seed} =====',flush=True)
        seed_dir=fold_dir/f'seed_{seed}'
        models=train_seed(seed,data,seed_dir)
        assert list(models)==MODEL_NAMES
        for name,model in models.items():
            res=score(model,test_dl,full=True); assert np.array_equal(res['y'],y[te])
            frame=pd.DataFrame({'fold':fold,'seed':seed,'model':name,'row_index':te,'recording_id':g[te],'twin_group':csv_components[te],
                                'true':res['y'],'pred':res['pred'],**{f'p{i}':res['prob'][:,i] for i in range(3)}})
            frame.to_csv(seed_dir/f'{name}_predictions.csv',index=False)
            pd.DataFrame(classification_report(res['y'],res['pred'],labels=[0,1,2],target_names=CLASS_NAMES,zero_division=0,output_dict=True)).T.to_csv(seed_dir/f'{name}_classification_report.csv')
            pd.DataFrame(confusion_matrix(res['y'],res['pred'],labels=[0,1,2]),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(seed_dir/f'{name}_confusion_matrix.csv')
            recpred=recording_table(frame)
            oof_segments.append(frame); oof_recordings.append(recpred)
            all_metrics.append(dict(fold=fold,seed=seed,model=name,**metric_dict(frame,recpred)))
        if saliency_model is None: saliency_model,saliency_data=models['cross_attention'],data['test']
        del models
    # Save after every fold so a crash never loses finished folds.
    pd.DataFrame(all_metrics).to_csv(BASE_WORK/'per_fold_metrics.csv',index=False)
    pd.concat(oof_recordings).to_csv(BASE_WORK/'out_of_fold_recording_predictions.csv',index=False)
    pd.concat(oof_segments).to_csv(BASE_WORK/'out_of_fold_segment_predictions.csv',index=False)
    del data
WORK=BASE_WORK


# %% Cell 13
# ## 4. Cross-validated results and McNemar
# Grouped 5-fold cross-validation: every recording is tested once by models that never saw it or its twins.
# (a) Mean and sample SD over folds (seeds averaged within a fold first): reflects which recordings land in the test set.
# (b) Pooled out-of-fold metrics: all recordings at once, one value per seed.
# (c) Exact McNemar on pooled out-of-fold recording predictions (first seed): fusion vs each baseline, Holm-adjusted for three comparisons. Twins are correlated, so treat p-values as approximate.

# %% Cell 14
metrics=pd.DataFrame(all_metrics)
assert len(metrics)==len(FOLD_ROWS)*len(TRAIN_SEEDS)*len(MODEL_NAMES) and metrics.groupby(['fold','seed']).model.nunique().eq(len(MODEL_NAMES)).all()
fold_level=metrics.groupby(['model','fold'])[METRIC_COLS].mean()
cv_summary=fold_level.groupby('model').agg(['mean','std']).reindex(MODEL_NAMES)
cv_summary.to_csv(BASE_WORK/'cv_mean_std_metrics.csv')
print('Mean ± SD over folds:'); print(cv_summary.to_string())
rec_oof=pd.concat(oof_recordings,ignore_index=True); seg_oof=pd.concat(oof_segments,ignore_index=True)
assert not rec_oof.duplicated(['model','seed','recording_id']).any(), 'A recording was tested more than once'
pooled=pd.DataFrame([dict(model=m,seed=s,n_recordings=len(r),**metric_dict(seg_oof[(seg_oof.model==m)&(seg_oof.seed==s)],r))
                     for (m,s),r in rec_oof.groupby(['model','seed'])])
pooled.to_csv(BASE_WORK/'pooled_out_of_fold_metrics.csv',index=False)
print('\nPooled out-of-fold metrics:'); print(pooled.to_string(index=False))
first=rec_oof[rec_oof.seed==TRAIN_SEEDS[0]]
f=first[first.model=='cross_attention'].set_index('recording_id').sort_index()
all_tests=[]
for comparator in ['stft','signal','concat_only']:
    a=first[first.model==comparator].set_index('recording_id').sort_index()
    assert a.index.equals(f.index) and a.true.equals(f.true)
    n01,n10,p=mcnemar_exact(a.pred==a.true,f.pred==f.true)
    all_tests.append(dict(seed=TRAIN_SEEDS[0],unit='recording (pooled out-of-fold)',comparison=comparator+' vs cross_attention',
                          comparator_wrong_fusion_right=n01,comparator_right_fusion_wrong=n10,p_value=p,n_recordings=len(a),smoke=SMOKE))
all_tests=pd.DataFrame(all_tests)
order=np.argsort(all_tests.p_value.to_numpy()); holm=np.empty(len(order)); running=0.
for rank,i in enumerate(order):
    running=max(running,min(1.,(len(order)-rank)*all_tests.p_value.iloc[i])); holm[i]=running
all_tests['p_holm']=holm
all_tests.to_csv(BASE_WORK/'mcnemar.csv',index=False)
print('\nMcNemar (pooled out-of-fold, recording level):'); print(all_tests.to_string(index=False))
fig,ax=plt.subplots(figsize=(7,3.5))
for k,m in enumerate(MODEL_NAMES):
    vals=fold_level.loc[m,'recording_accuracy'].to_numpy()
    ax.scatter(np.full(len(vals),k),vals,alpha=.7); ax.hlines(vals.mean(),k-.25,k+.25,color='k')
ax.set_xticks(range(len(MODEL_NAMES)),MODEL_NAMES); ax.set_ylabel('Recording accuracy'); ax.set_title('Per-fold recording accuracy (line = mean)')
plt.tight_layout();plt.savefig(BASE_WORK/'cv_fold_accuracy.png');plt.show();plt.close()
print('SMOKE ONLY — not research results' if SMOKE else 'Full grouped cross-validation complete')
mark('primary_training','SMOKE_PASS' if SMOKE else 'EXECUTED',f'{len(FOLD_ROWS)} grouped folds x {len(TRAIN_SEEDS)} seed(s) x 4 models; see cv_mean_std_metrics.csv, pooled_out_of_fold_metrics.csv, mcnemar.csv')


# %% Cell 15
# ## 5. Explainable AI (input-gradient saliency)
# 
# Saliency reflects local sensitivity, **not** validated clinical causality. For stronger claims, add integrated gradients, ablation and stability tests.

# %% Cell 16
# Fold 0, first seed: cross-attention model and one of its own held-out test segments.
fusion=saliency_model; fusion.eval()
sig,img,label=saliency_data[0]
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
# ## 6. Original 2D folder (finaldata_3class): checks and 2D -> CSV recording map
# The folder holds the same 500 Bonn recordings as the CSV: Healthy = sets Z, O, N; Seizure = S; Tumor = F (F is the epileptogenic zone, not a tumour). Each recording is cut into 512-sample segments with 50% overlap (segment k starts at sample 256·(k-1)); each segment has a CWT image (PNG), its filtered signal (TXT), or both.
# The TXT signals are matched to the CSV recordings (mean Pearson r at the known sample offset, one-to-one assignment). A match is verified when it is strong (r >= MAP_MIN_CORR) and any near-tie is a twin; verified matches must agree with the CSV labels. Recordings with images but no TXT, or without a verified match, are excluded (unverified_2d_recordings.csv; the run stops if more than 5% of matches fail). Unreadable files are listed in invalid_2d_files.csv. Each 2D recording then inherits the twin group and the cross-validation folds of its CSV recording, so both channels use ONE shared split.
# Pairing for fusion: each PNG is paired with the CSV row (178 samples, ~1 s) at the centre of the image's 512-sample window: the same EEG at the same moment.

# %% Cell 18
print('2D folder:', original_root)


# %% Cell 19
from scipy.optimize import linear_sum_assignment
FOLDER_SETS={'Healthy':('Z','O','N'),'Seizure':('S',),'Tumor':('F',)}  # Bonn set letters allowed in each folder
FOLDER_LABEL={'Healthy':0,'Seizure':1,'Tumor':2}  # task labels; verified against the paired CSV labels below
SET_TO_CSV_LABEL={'S':1,'F':2,'N':3,'O':4,'Z':5}  # original CSV label (y) of each Bonn set
SEG_LEN,SEG_HOP=512,256  # 2D segment length and step in samples (checked below)
ROW_LEN=len(feature_cols)  # 178 samples per CSV row
FILE_RE=re.compile(r'([ZONFS])_filtered_CWT_filtered_\1(\d{3})_segment_(\d+)\.(png|txt)')

def load_image(path):
    with Image.open(path) as im:
        # Preserve native grayscale precision (including 16-bit images); colour images become luminance.
        arr=np.asarray(im if im.mode in ('L','I','F','I;16','I;16B','I;16L') else im.convert('L'),dtype=np.float32)
    if arr.ndim!=2 or min(arr.shape)<2 or not np.isfinite(arr).all():
        raise ValueError(f'Not a valid 2D image: {path}, shape={arr.shape}')
    return arr

def unit_rows(a):
    a=np.asarray(a,np.float64); a=a-a.mean(-1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

if RUN_2D_FUSION:
    # (a) Strict file index: PNG/TXT names must follow the Bonn pattern and sit in the right folder.
    files=[]; invalid=[]  # invalid: files that cannot be used, with the reason (saved to invalid_2d_files.csv)
    for folder_name,sets in FOLDER_SETS.items():
        folder=next((p for p in original_root.iterdir() if p.is_dir() and p.name.casefold()==folder_name.casefold()),None)
        if folder is None: raise ValueError(f'Missing 2D folder {folder_name} in {original_root}')
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ('.png','.txt'): continue
            m=FILE_RE.fullmatch(p.name)
            if m is None: invalid.append((str(p.relative_to(original_root)),'unexpected file name')); continue
            if m.group(1) not in sets: raise ValueError(f'{p.name}: Bonn set {m.group(1)} does not belong in {folder_name}')
            files.append(dict(path=p,rel_path=str(p.relative_to(original_root)),folder=folder_name,recording_2d=m.group(1)+m.group(2),segment=int(m.group(3)),kind=m.group(4)))
    files=pd.DataFrame(files)
    assert len(files) and not files.duplicated(['recording_2d','segment','kind']).any(), 'Repeated 2D segment file'
    n_csv_samples=int(audit.rows.iloc[0])*ROW_LEN  # samples per CSV recording (23 x 178 = 4094)
    assert files.segment.ge(1).all() and ((files.segment-1)*SEG_HOP+SEG_LEN//2+ROW_LEN//2<=n_csv_samples).all(), 'Segment index outside the recording'

    # (b) TXT signals: 512 finite values each; consecutive segments must share 256 identical samples.
    txt=files[files.kind=='txt'].reset_index(drop=True)
    txt_sig=[]; keep=[]
    for i,p in enumerate(txt.path):
        try: s=np.loadtxt(p,dtype=np.float64)
        except ValueError: s=np.empty(0)
        if s.shape!=(SEG_LEN,) or not np.isfinite(s).all(): invalid.append((txt.rel_path[i],f'TXT is not {SEG_LEN} finite values')); continue
        txt_sig.append(s); keep.append(i)
    txt=txt.iloc[keep].reset_index(drop=True); txt_sig=np.stack(txt_sig)
    at={(r,k):i for i,(r,k) in enumerate(zip(txt.recording_2d,txt.segment))}
    overlap_ok=[np.allclose(txt_sig[i][SEG_HOP:],txt_sig[at[(r,k+1)]][:SEG_LEN-SEG_HOP]) for (r,k),i in at.items() if (r,k+1) in at]
    print(f'2D files: {int((files.kind=="png").sum())} PNG, {len(txt)} TXT, {files.recording_2d.nunique()} recordings; '
          f'consecutive TXT pairs sharing {SEG_LEN-SEG_HOP} samples: {sum(overlap_ok)}/{len(overlap_ok)}')
    assert overlap_ok and np.mean(overlap_ok)>0.99, 'Unexpected 2D segment layout (expected 512-sample segments with step 256)'

    # (c) Match every 2D recording to one CSV recording: mean Pearson r between its TXT segments and the CSV
    #     signal at the same sample offset, then a one-to-one assignment (Hungarian algorithm).
    seg_ids=df['segment_id'].to_numpy()
    full=np.stack([X_raw[g==r][np.argsort(seg_ids[g==r])].ravel() for r in rec]).astype(np.float64)  # one row per recording, order = rec
    assert full.shape==(len(rec),n_csv_samples)
    rec2d=np.array(sorted(txt.recording_2d.unique())); pos2d={r:i for i,r in enumerate(rec2d)}  # 2D recordings with a TXT signal
    if len(rec2d)>len(rec): raise ValueError(f'{len(rec2d)} 2D recordings but only {len(rec)} CSV recordings')
    corr_sum=np.zeros((len(rec2d),len(rec))); n_seg=np.zeros(len(rec2d))
    for k in sorted(txt.segment.unique()):
        idx=np.flatnonzero(txt.segment.to_numpy()==k)
        start=(k-1)*SEG_HOP; stop=min(start+SEG_LEN,n_csv_samples)  # the last segment runs past the CSV's 4094 samples
        r=unit_rows(txt_sig[idx,:stop-start])@unit_rows(full[:,start:stop]).T
        rows=np.array([pos2d[v] for v in txt.recording_2d.iloc[idx]])
        np.add.at(corr_sum,rows,r); np.add.at(n_seg,rows,1)
    match_score=corr_sum/n_seg[:,None]
    row_i,col_j=linear_sum_assignment(-match_score); assert np.array_equal(row_i,np.arange(len(rec2d)))  # each 2D recording -> a different CSV recording
    matched=match_score[row_i,col_j]
    label_ok=labs[col_j]==np.array([SET_TO_CSV_LABEL[r[0]] for r in rec2d])
    competitors=[[j for j in np.flatnonzero(match_score[i]>=matched[i]-MAP_TIE_MARGIN) if j!=col_j[i]] for i in row_i]
    tie_ok=np.array([all(rec_group[j]==rec_group[col_j[i]] for j in c) for i,c in zip(row_i,competitors)])
    rec_map=pd.DataFrame({'recording_2d':rec2d,'folder':files.groupby('recording_2d').folder.first().reindex(rec2d).to_numpy(),
        'recording_id':rec[col_j],'twin_group':rec_group[col_j],'original_label':labs[col_j],'n_txt_segments':n_seg.astype(int),
        'mean_r':matched,'next_best_r':[np.delete(match_score[i],col_j[i]).max() for i in row_i],
        'near_ties':[len(c) for c in competitors],'label_ok':label_ok,'near_ties_are_twins':tie_ok})
    verified=(matched>=MAP_MIN_CORR)&tie_ok  # strong match, and any near-tie is a twin of the match
    rec_map['verified']=verified; rec_map.to_csv(BASE_WORK/'recording_map_2d_to_csv.csv',index=False)
    print(f'2D->CSV map ({len(rec2d)} recordings with TXT): mean r median {np.median(matched):.4f}, min {matched.min():.4f}; '
          f'verified {int(verified.sum())}/{len(rec2d)}; labels agree {int(label_ok.sum())}/{len(rec2d)}; {int((rec_map.near_ties>0).sum())} recordings with near-ties')
    if not label_ok[verified].all(): raise ValueError('2D set letters disagree with the CSV labels of verified matches; see recording_map_2d_to_csv.csv')
    if (~verified).mean()>0.05: raise ValueError(f'{int((~verified).sum())} of {len(rec2d)} 2D recordings have a weak or ambiguous CSV match; check the 2D folder (recording_map_2d_to_csv.csv)')

    # (d) PNG images, loaded as the models see them (grayscale), with raw hashes and low-resolution copies for the duplicate audit.
    png=files[files.kind=='png'].reset_index(drop=True)
    # Recordings whose CSV match cannot be verified (no TXT, or a weak/ambiguous match) are excluded and listed.
    unverified=pd.DataFrame([(r,'no TXT signal') for r in sorted(set(png.recording_2d)-set(rec2d))]+
                            [(r,'weak or ambiguous CSV match') for r in rec2d[~verified] if r in set(png.recording_2d)],columns=['recording_2d','reason'])
    unverified.to_csv(BASE_WORK/'unverified_2d_recordings.csv',index=False)
    if len(unverified): print(f'WARNING: {len(unverified)} 2D recordings with images are excluded because their CSV recording cannot be verified (unverified_2d_recordings.csv):', unverified.reason.value_counts().to_dict())
    png=png[png.recording_2d.isin(set(rec2d[verified]))].reset_index(drop=True)
    if not len(png): raise ValueError('No 2D images with a verified CSV recording')
    img_raw=[]; img_min=[]; img_max=[]; img_hash=[]; img_low=[]; keep=[]
    for i,p in enumerate(png.path):
        if i%500==0: print(f'Loading 2D images: {i}/{len(png)}',flush=True)
        try: a=load_image(p)
        except (ValueError,OSError) as exc: invalid.append((png.rel_path[i],f'unreadable image: {exc}')); continue
        keep.append(i)
        img_hash.append(hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest())
        img_min.append(float(a.min())); img_max.append(float(a.max()))
        im=Image.fromarray(a)
        img_raw.append(np.asarray(im.resize((IMG_SIZE,IMG_SIZE),Image.Resampling.BILINEAR),np.float32))
        img_low.append(np.asarray(im.resize((16,16),Image.Resampling.BILINEAR),np.float32).ravel())
    png=png.iloc[keep].reset_index(drop=True)
    img_raw=np.stack(img_raw); img_min=np.array(img_min); img_max=np.array(img_max); img_hash=np.array(img_hash)
    pd.DataFrame(invalid,columns=['file','reason']).to_csv(BASE_WORK/'invalid_2d_files.csv',index=False)
    if invalid: print(f'WARNING: {len(invalid)} 2D files skipped (invalid_2d_files.csv)')

    # (e) Pair every PNG with the CSV row at the centre of its window (same recording, same moment).
    png_rec=col_j[[pos2d[r] for r in png.recording_2d]]  # index into rec (the CSV recording of each image)
    start=(png.segment.to_numpy()-1)*SEG_HOP
    row_seg=np.rint((start+SEG_LEN/2-ROW_LEN/2)/ROW_LEN).astype(int)+1  # CSV segment_id whose centre is nearest the window centre
    assert ((row_seg-1)*ROW_LEN>=start).all() and (row_seg*ROW_LEN<=start+SEG_LEN).all() and (row_seg*ROW_LEN<=n_csv_samples).all(), 'Paired CSV row must lie inside the image window'
    row_at={(r,s):i for i,(r,s) in enumerate(zip(g,seg_ids))}
    pair_row=np.array([row_at[(rec[j],s)] for j,s in zip(png_rec,row_seg)])
    pair_y=y[pair_row]
    if not np.array_equal(pair_y,png.folder.map(FOLDER_LABEL).to_numpy()): raise ValueError('Folder labels disagree with the paired CSV labels')
    assert len(set(pair_row))==len(pair_row) and png.rel_path.is_unique, 'Pairing must be one-to-one'
    pairs=pd.DataFrame({'csv_identifier':df['Unnamed'].to_numpy()[pair_row],'csv_row':pair_row,'image_path':png.rel_path,
        'recording_2d':png.recording_2d,'image_segment':png.segment,'image_start_sample':start,'csv_segment':row_seg,
        'recording_id':rec[png_rec],'twin_group':rec_group[png_rec],'label':pair_y})
    pairs.to_csv(BASE_WORK/'pair_manifest.csv',index=False)

    # (f) Image duplicate audit: identical or near-identical images must never come from different twin groups.
    _,img_flags=similarity_components(img_low,png.recording_2d.to_numpy(),IMAGE_SIM_THRESHOLD,BASE_WORK/'image_similarity_flags.csv',absolute=False)
    links=[(a,b) for a,b,*_ in img_flags]; first_seen={}
    for i,h in enumerate(img_hash):
        if h in first_seen: links.append((first_seen[h],i))
        else: first_seen[h]=i
    pair_group=pairs.twin_group.to_numpy()
    crossing=[(a,b) for a,b in links if pair_group[a]!=pair_group[b]]
    if crossing: raise ValueError(f'{len(crossing)} identical/near-identical image pairs span different twin groups; link them in the twin screening (Cell 3) before splitting')
    print(pairs.groupby(png.folder.to_numpy()).agg(pairs=('csv_row','size'),recordings=('recording_id','nunique')).to_string())
    print(f'Pairs: {len(pairs)} PNG/CSV pairs; exact duplicate images: {len(img_hash)-len(first_seen)}; image duplicate links: {len(links)} (all inside twin groups)')
    mark('data_2d','PASS',f'{len(pairs)} one-to-one PNG/CSV pairs from {pairs.recording_id.nunique()} recordings; map min r={matched.min():.3f}; labels and near-ties verified; {len(unverified)} unverified recordings and {len(invalid)} invalid files excluded')
elif RUN_STATUS['data_2d']['status']=='PENDING':
    mark('data_2d','SKIPPED','RUN_2D_FUSION=False')


# %% Cell 20
# Shared folds: in every fold a pair takes the partition of its CSV recording from Cell 3 (same twin groups, same folds).
class ArrayPairDS(Dataset):
    def __init__(self,x,im,y):self.x=np.asarray(x,np.float32);self.im=np.asarray(im,np.float32);self.y=np.asarray(y,np.int64)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return torch.from_numpy(self.x[i][None]),torch.from_numpy(self.im[i][None]),torch.tensor(self.y[i],dtype=torch.long)

def prepare_pair_fold(fold,tr,va,te,out_dir):
    # Fit the CSV scaler and the image intensity range on this fold's TRAINING pairs only.
    out_dir.mkdir(parents=True,exist_ok=True)
    scaler=StandardScaler().fit(X_raw[pair_row[tr]]); joblib.dump(scaler,out_dir/'csv_train_only_scaler.joblib')
    lo,hi=float(img_min[tr].min()),float(img_max[tr].max()); assert hi>lo
    (out_dir/'image_normalization.json').write_text(json.dumps(dict(minimum=lo,maximum=hi,fit=f'fold {fold} train only'),indent=2))
    np.savez(out_dir/'split_indices.npz',train=tr,val=va,test=te)
    print(f'Paired fold {fold}: pairs train/val/test = {len(tr)}/{len(va)}/{len(te)}',flush=True)
    make=lambda ix: ArrayPairDS(scaler.transform(X_raw[pair_row[ix]]),np.clip((img_raw[ix]-lo)/(hi-lo),0,1),pair_y[ix])
    return dict(fold=fold,train=make(tr),validation=make(va),test=make(te),train_labels=pair_y[tr])

if RUN_2D_FUSION:
    PAIR_FOLDS=[]
    for k,f in enumerate(cv_folds):
        parts=tuple(np.flatnonzero(np.isin(png_rec,p)) for p in f)  # png_rec and cv_folds both index `rec`
        assert sum(map(len,parts))==len(pairs)
        for values in (png_rec,pairs.recording_2d.to_numpy(),pair_group,img_hash,hashes[pair_row]): assert_disjoint(values,parts)
        for rows,p in zip(FOLD_ROWS[k],parts): assert np.isin(pair_row[p],rows).all(), 'Paired split differs from the CSV split'
        assert all(set(pair_y[p])=={0,1,2} for p in parts), f'Fold {k}: a partition lacks a class'
        PAIR_FOLDS.append(parts)
    assert np.array_equal(np.sort(np.concatenate([p[2] for p in PAIR_FOLDS])),np.arange(len(pairs))), 'Every pair must be tested exactly once'
    pair_report=pd.DataFrame([dict(fold=k,partition=n,pairs=len(p),recordings=len(set(png_rec[p])),
        **{c:int((pair_y[p]==i).sum()) for i,c in enumerate(('other','seizure','epileptogenic_zone'))})
        for k,parts in enumerate(PAIR_FOLDS) for n,p in zip(('train','validation','test'),parts)])
    pair_report.to_csv(BASE_WORK/'paired_fold_report.csv',index=False); print(pair_report.to_string(index=False))


# %% Cell 21
# ## 7. Paired 1D + 2D fusion on the shared folds
# Each sample has two inputs from the same recording at the same moment: the CSV row (raw EEG, standardised with the fold's training scaler) and the CWT PNG whose window has that row at its centre (intensity range fitted on the fold's training images).
# Same training protocol as Section 3 (`train_seed`): signal and image baselines, then cross-attention fusion and the concat-only ablation (frozen-encoder head, then joint fine-tune; validation loss picks the stage). Same folds and twin groups as Section 3, so no recording or twin is ever on both sides of a split, in either channel.
# Reported: mean ± SD over folds, pooled out-of-fold metrics, and exact McNemar at recording level (fusion vs image, signal and concat-only; Holm-adjusted). Results describe new recordings, not new patients.

# %% Cell 22
PAIR_MODEL_NAMES=['signal','image','cross_attention','concat_only']
def holm(p):
    p=np.asarray(p,float); out=np.empty(len(p)); running=0.
    for rank,i in enumerate(np.argsort(p)):
        running=max(running,min(1.,(len(p)-rank)*p[i])); out[i]=running
    return out

if RUN_2D_FUSION:
    pair_metrics=[]; pair_seg=[]; pair_rec=[]
    for fold,(tr,va,te) in enumerate(PAIR_FOLDS):
        fold_dir=BASE_WORK/'paired_1d_2d'/f'fold_{fold}'
        data=prepare_pair_fold(fold,tr,va,te,fold_dir); test_dl=loader(data['test'])
        for seed in TRAIN_SEEDS:
            print(f'===== Paired 1D+2D fold {fold+1}/{len(PAIR_FOLDS)}, seed {seed} =====',flush=True)
            seed_dir=fold_dir/f'seed_{seed}'
            trained=train_seed(seed,data,seed_dir)
            # train_seed names its image model 'stft'; here that model is trained on the CWT PNGs.
            models=dict(zip(PAIR_MODEL_NAMES,(trained['signal'],trained['stft'],trained['cross_attention'],trained['concat_only'])))
            for name,model in models.items():
                res=score(model,test_dl,full=True); assert np.array_equal(res['y'],pair_y[te])
                frame=pd.DataFrame({'fold':fold,'seed':seed,'model':name,'pair_index':te,'image_path':pairs.image_path.to_numpy()[te],
                    'csv_identifier':pairs.csv_identifier.to_numpy()[te],'recording_id':pairs.recording_id.to_numpy()[te],'twin_group':pair_group[te],
                    'true':res['y'],'pred':res['pred'],**{f'p{i}':res['prob'][:,i] for i in range(3)}})
                frame.to_csv(seed_dir/f'{name}_predictions.csv',index=False)
                pd.DataFrame(confusion_matrix(res['y'],res['pred'],labels=[0,1,2]),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(seed_dir/f'{name}_confusion_matrix.csv')
                recpred=recording_table(frame); pair_seg.append(frame); pair_rec.append(recpred)
                pair_metrics.append(dict(fold=fold,seed=seed,model=name,**metric_dict(frame,recpred)))
            del trained,models
        # Save after every fold so a crash never loses finished folds.
        pd.DataFrame(pair_metrics).to_csv(BASE_WORK/'paired_per_fold_metrics.csv',index=False)
        pd.concat(pair_rec).to_csv(BASE_WORK/'paired_out_of_fold_recording_predictions.csv',index=False)
        pd.concat(pair_seg).to_csv(BASE_WORK/'paired_out_of_fold_segment_predictions.csv',index=False)
        del data
    pm=pd.DataFrame(pair_metrics)
    assert len(pm)==len(PAIR_FOLDS)*len(TRAIN_SEEDS)*len(PAIR_MODEL_NAMES)
    pair_fold_level=pm.groupby(['model','fold'])[METRIC_COLS].mean()
    pair_summary=pair_fold_level.groupby('model').agg(['mean','std']).reindex(PAIR_MODEL_NAMES)
    pair_summary.to_csv(BASE_WORK/'paired_cv_mean_std_metrics.csv')
    print('Paired 1D+2D, mean ± SD over folds:'); print(pair_summary.to_string())
    prec_oof=pd.concat(pair_rec,ignore_index=True); pseg_oof=pd.concat(pair_seg,ignore_index=True)
    assert not prec_oof.duplicated(['model','seed','recording_id']).any(), 'A recording was tested more than once'
    pair_pooled=pd.DataFrame([dict(model=m,seed=s,n_recordings=len(r),**metric_dict(pseg_oof[(pseg_oof.model==m)&(pseg_oof.seed==s)],r))
                              for (m,s),r in prec_oof.groupby(['model','seed'])])
    pair_pooled.to_csv(BASE_WORK/'paired_pooled_out_of_fold_metrics.csv',index=False)
    print('\nPaired pooled out-of-fold metrics:'); print(pair_pooled.to_string(index=False))
    first=prec_oof[prec_oof.seed==TRAIN_SEEDS[0]]
    fused=first[first.model=='cross_attention'].set_index('recording_id').sort_index()
    pair_tests=[]
    for comparator in ('image','signal','concat_only'):
        q=first[first.model==comparator].set_index('recording_id').sort_index()
        assert q.index.equals(fused.index) and q.true.equals(fused.true)
        n01,n10,p=mcnemar_exact(q.pred==q.true,fused.pred==fused.true)
        pair_tests.append(dict(seed=TRAIN_SEEDS[0],unit='recording (pooled out-of-fold)',comparison=comparator+' vs cross_attention',
                               comparator_wrong_fusion_right=n01,comparator_right_fusion_wrong=n10,p_value=p,n_recordings=len(q),smoke=SMOKE))
    pair_tests=pd.DataFrame(pair_tests); pair_tests['p_holm']=holm(pair_tests.p_value)
    pair_tests.to_csv(BASE_WORK/'paired_mcnemar.csv',index=False)
    print('\nPaired McNemar (pooled out-of-fold, recording level):'); print(pair_tests.to_string(index=False))
    mark('paired_fusion','SMOKE_PASS' if SMOKE else 'EXECUTED',f'{len(PAIR_FOLDS)} shared folds x {len(TRAIN_SEEDS)} seed(s) x 4 models; see paired_cv_mean_std_metrics.csv, paired_mcnemar.csv')
else:
    print('Paired 1D+2D fusion skipped (2D folder unavailable or RUN_2D_FUSION=False).')
    if RUN_STATUS['paired_fusion']['status']=='PENDING': mark('paired_fusion','SKIPPED','RUN_2D_FUSION=False')


# %% Cell 23
# ## 8. Final execution checklist
# A successful code path does not establish complete absence of leakage or statistical superiority. Results from different tasks are not pooled.

# %% Cell 24
print(pd.DataFrame(RUN_STATUS).T.to_string())
print('Output directory:',BASE_WORK)
print('Recording provenance:',bool(CSV_PROVENANCE_VERIFIED and CSV_PROVENANCE_NOTE.strip()))
print('No patient IDs exist, so patient overlap cannot be checked: report results as tested on new recordings, not new patients.')
print('Do not report smoke-test metrics as research results.')