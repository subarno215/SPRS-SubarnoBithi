# SPRS RERUN V2  (Colab T4).  One script for Experiments 1-4 of the "manuscript_marked" form.
#   EXP 1  restore the 28 omitted Control recordings (test/Control Group) -> rebuild folds -> rerun Tables 1-2, Figs 1-4
#   EXP 2  age+sex vs AST / MFCC / ResNet-18, per recording AND per child (+ difference and fusion, bootstrap over children)
#   EXP 3  nearest neighbour WITHOUT same-child neighbours (observed vs chance), ResNet (mean of folds), AST, MFCC
#   EXP 4  ResNet-18 under random recording-level splitting (set RUN_RANDOM=1, default on)
# Cause of the omission (confirmed in SPRS_NOVEL.py): L1_MAP has the key 'Control_Group' but the test folder is 'Control Group'
# (space), so .map() gave NaN and those 28 rows were dropped.  Here folder names are normalised before mapping.
# Run:  Colab T4, mount Drive, then  exec(open('/content/drive/MyDrive/.../sprs_rerun_v2.py').read())
# Time: ~2 h (ResNet grouped ~40 min, ResNet random ~40 min, features ~10 min, inflation ~25 min).  Everything is cached,
# so after a disconnect just run it again.   Outputs -> ROOT/results_v2/ (all CSV, 3 decimals in the printed tables).
import os, re, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, GroupKFold
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score

SMOKE = bool(os.environ.get("SPRS_SMOKE"))
ROOT = "/content/drive/MyDrive/SPRS/SPRS" if not SMOKE else "/tmp/sprs_v2_smoke"
OUT = f"{ROOT}/results_v2"; os.makedirs(OUT, exist_ok=True)
RUN_RANDOM = os.environ.get("RUN_RANDOM", "1") == "1"
NBOOT = 40 if SMOKE else 1000; R_PART = 3 if SMOKE else 10; NPC = 16 if SMOKE else 128; C_FIX = 0.01; CS = [1e-3, 1e-2, 1e-1]
SR_F, MAX_SEC = 16000, 9; SEEDS = [0] if SMOKE else [0, 1, 2]; EPOCHS = 1 if SMOKE else 12

# ===================================================== 0. BUILD THE FULL TABLE (all 2,624 wav files) =====================================================
L1_MAP = {'Pneumonia (non-severe)': 0, 'Pneumonia (severe)': 0, 'Asthma': 1, 'Other respiratory diseases': 1, 'Bronchitis': 1, 'Control_Group': 2}
def build_df():
    rows = []
    for sp in ('train', 'test'):
        for d in sorted(os.listdir(f"{ROOT}/{sp}")):
            diag = 'Control_Group' if d.replace(' ', '_') == 'Control_Group' else d          # <-- the fix
            for p in sorted(glob.glob(f"{ROOT}/{sp}/{d}/*.wav")):
                tk = os.path.splitext(os.path.basename(p))[0].split('_')
                rows.append(dict(audio_path=p, orig_split=sp, folder=d, diagnosis=diag, patient_id=tk[0], age=float(tk[1]), sex=int(tk[2]), site=tk[3]))
    return pd.DataFrame(rows)
if SMOKE:
    r0 = np.random.default_rng(0); n0 = 600; pi = r0.integers(0, 80, n0); lab = r0.choice([0, 1, 2], n0, p=[.74, .2, .06])
    dg = np.where(lab == 0, np.where(r0.random(n0) < .1, 'Pneumonia (severe)', 'Pneumonia (non-severe)'), np.where(lab == 1, 'Asthma', 'Control_Group'))
    pdiag = {p: dg[np.where(pi == p)[0][0]] for p in np.unique(pi)}; dg = np.array([pdiag[p] for p in pi])
    df = pd.DataFrame(dict(audio_path=[f"{pi[i]}_{3+(pi[i]%9)}.0_{pi[i]%2}_p{1+i%4}_{i}.wav" for i in range(n0)], orig_split='train', folder=dg, diagnosis=dg,
                           patient_id=pi.astype(str), age=[3.0 + (q % 9) for q in pi], sex=pi % 2, site=[f"p{1+i%4}" for i in range(n0)]))
else:
    df = build_df()
df['label'] = df.diagnosis.map(L1_MAP); assert df.label.notna().all(), df[df.label.isna()].diagnosis.unique()
df['label'] = df.label.astype(int); df['patient_id'] = df.patient_id.astype(str); df = df.reset_index(drop=True)
n = len(df); y1 = df.label.values; pid = np.asarray(df.patient_id.tolist(), dtype=str); age = df.age.values; sex = df.sex.values.astype(float); site = np.asarray(df.site.tolist(), dtype=str)
y2 = np.where(df.diagnosis == 'Pneumonia (severe)', 1, np.where(df.diagnosis == 'Pneumonia (non-severe)', 0, -1)); strata = np.where(y2 == 1, 3, y1)
codes, uniq = pd.factorize(pid); G = len(uniq); child_idx = [np.where(codes == g)[0] for g in range(G)]
ch_y1 = np.array([y1[i[0]] for i in child_idx]); ch_sev = np.array([int((y2[i] == 1).any()) for i in child_idx]); ch_pn = np.array([int((y2[i] >= 0).any()) for i in child_idx])
print(f"recordings {n} | children {G} | Control {int((y1==2).sum())} recordings / {len(set(pid[y1==2]))} children | severe {int((y2==1).sum())} rec / {len(set(pid[y2==1]))} children")
print("EXPECTED: 2,624 / 284 / Control 161 / 20" )
mixed = [uniq[g] for g in range(G) if len(set(y2[child_idx[g]][y2[child_idx[g]] >= 0])) > 1]; multi = [uniq[g] for g in range(G) if len(set(df.diagnosis.values[child_idx[g]])) > 1]
print("F4: children with BOTH severe and non-severe recordings:", len(mixed), mixed[:10], "| children with >1 diagnosis folder:", len(multi), multi[:10])
tab1 = df.groupby('diagnosis').agg(recordings=('audio_path', 'size'), children=('patient_id', 'nunique')); tab1.to_csv(f"{OUT}/table1_counts.csv"); print(tab1.to_string())
df.drop(columns=['audio_path']).assign(file=[os.path.basename(p) for p in df.audio_path]).to_csv(f"{OUT}/all_recordings_v2.csv", index=False)
M = np.c_[age, age ** 2, sex]

def auc(yb, s): return roc_auc_score(yb, s) if 0 < yb.sum() < len(yb) else np.nan
def macro(y, p): return f1_score(y, p, average='macro', labels=[0, 1, 2], zero_division=0)
TASKS = {'pneumonia_vs_rest': ((y1 == 0).astype(int), np.ones(n, bool)), 'control_vs_pneumonia': ((y1 == 2).astype(int), y1 != 1), 'severity': ((y2 == 1).astype(int), y2 >= 0)}
CH_TASK = {'pneumonia_vs_rest': ((ch_y1 == 0).astype(int), np.ones(G, bool)), 'control_vs_pneumonia': ((ch_y1 == 2).astype(int), ch_y1 != 1), 'severity': (ch_sev, ch_pn == 1)}
def to_child(s, mask=None):                       # mean of a recording score over each child's recordings
    return np.array([s[i].mean() for i in child_idx])

# ---- folds (saved) ----
def grouped_folds(seed): return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, strata, pid))
def random_folds(seed): return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(df, strata))
FOLDS_G = {s: grouped_folds(s) for s in range(R_PART)}; FOLDS_R = {s: random_folds(s) for s in range(R_PART)}
fa = df[['patient_id']].assign(file=[os.path.basename(p) for p in df.audio_path])
for nm, FD in (('grouped', FOLDS_G), ('random', FOLDS_R)):
    for s, fl in FD.items():
        c = np.zeros(n, int)
        for k, (_, te) in enumerate(fl, 1): c[te] = k
        fa[f'{nm}_partition{s}_fold'] = c
fa.to_csv(f"{OUT}/fold_assignments.csv", index=False)

# ===================================================== 1. FEATURES (AST, MFCC, mel) =====================================================
def wavs():
    import librosa; o = []
    for p in df.audio_path:
        y, _ = librosa.load(p, sr=SR_F); y = y[-SR_F * MAX_SEC:]; o.append(np.pad(y, (0, max(0, SR_F * 2 - len(y)))).astype(np.float32))
    return o
def f_mfcc(W):
    import librosa; F = []
    for y in W:
        m = librosa.feature.mfcc(y=y, sr=SR_F, n_mfcc=40); d = librosa.feature.delta(m); F.append(np.concatenate([m.mean(1), m.std(1), d.std(1)]))
    return np.array(F)
def f_ast(W):
    import torch; from transformers import ASTFeatureExtractor, ASTModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"; nm = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = ASTFeatureExtractor.from_pretrained(nm); m = ASTModel.from_pretrained(nm).to(dev).eval(); F = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
        for i in range(0, len(W), 16):
            x = fe(W[i:i + 16], sampling_rate=SR_F, return_tensors='pt')['input_values'].to(dev); o = m(input_values=x, output_hidden_states=True); h = o.hidden_states
            F.append(torch.cat([o.pooler_output, h[-1][:, 2:].mean(1), h[6][:, 2:].mean(1)], 1).float().cpu().numpy())
    return np.concatenate(F)
FE = {}
if SMOKE:
    FE['AST'] = np.random.default_rng(1).normal(size=(n, 64)) + 0.3 * y1[:, None] * (np.arange(64) < 5) + 0.2 * age[:, None] * (np.arange(64) > 60)
    FE['MFCC'] = np.random.default_rng(2).normal(size=(n, 24)) + 0.3 * y1[:, None] * (np.arange(24) < 5)
else:
    W = None
    for k, fn in (('MFCC', f_mfcc), ('AST', f_ast)):
        cp = f"{OUT}/feat_v2_{k}.npy"
        if os.path.exists(cp) and len(np.load(cp)) == n: FE[k] = np.load(cp)
        else:
            if W is None: print("loading audio ..."); W = wavs()
            FE[k] = fn(W); np.save(cp, FE[k])
        print(k, FE[k].shape)

# ===================================================== 2. RESNET-18 (grouped and random) =====================================================
def run_resnet(folds, tag):
    cp = f"{OUT}/resnet_{tag}.npz"
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=True)
        if len(z['PP'][0]) == n: print("ResNet", tag, "loaded from cache"); return z['P3'], z['PP'], z['PC'], z['PS'], list(z['EMB']) if 'EMB' in z.files else None
    try: import torch, torch.nn as nn, torch.nn.functional as F, torchvision.models as models
    except Exception: torch = None
    if torch is None:                                           # smoke test only (no torch in the test box)
        rng = np.random.default_rng(5); S = len(SEEDS)
        P3 = rng.dirichlet(np.ones(3), (S, n)); PP = rng.random((S, n)); PC = rng.random((S, n)); PS = rng.random((S, n)); emb = []
        for tei in [f[1] for f in folds]: emb.append((tei, rng.normal(size=(len(tei), 16))))
        return P3, PP, PC, PS, emb
    SR, N_MELS, HOP, TW = 22050, 128, 512, 256; BS, LR, WD = 32, 3e-5, 1e-2; dev = "cuda" if torch.cuda.is_available() else "cpu"; AMP = dev == "cuda"; SZ = 64 if SMOKE else 224
    mc = f"{OUT}/mel_v2.npz"
    if SMOKE: X = np.random.rand(n, N_MELS, TW).astype(np.float16)
    elif os.path.exists(mc) and len(np.load(mc)['X']) == n: X = np.load(mc)['X']
    else:
        import librosa
        def mel(p):
            y, _ = librosa.load(p, sr=SR); y = y[-SR * MAX_SEC:]; y = np.pad(y, (0, max(0, SR * 2 - len(y))))
            m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, hop_length=HOP), ref=np.max); m = (m - m.min()) / (m.max() - m.min() + 1e-8)
            return F.interpolate(torch.from_numpy(m)[None, None].float(), size=(N_MELS, TW), mode='bilinear', align_corners=False)[0, 0].numpy()
        X = np.stack([mel(p) for p in df.audio_path]).astype(np.float16); np.savez(mc, X=X)
    Xg = torch.from_numpy(X).to(dev); MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    def prep(xb, aug):
        x = xb.float().unsqueeze(1).repeat(1, 3, 1, 1); x = F.interpolate(x, size=(SZ, SZ), mode='bilinear', align_corners=False)
        if aug:
            fm, tm = int(15 * SZ / 224), int(35 * SZ / 224)
            for i in range(len(x)):
                f = np.random.randint(0, fm + 1); f0 = np.random.randint(0, SZ - f); x[i, :, f0:f0 + f, :] = 0
                t = np.random.randint(0, tm + 1); t0 = np.random.randint(0, SZ - t); x[i, :, :, t0:t0 + t] = 0
        return (x - MEAN) / STD
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); b = models.resnet18(weights=None if SMOKE else models.ResNet18_Weights.IMAGENET1K_V1); b.fc = nn.Identity(); s.b = b
            for mod in (b.conv1, b.bn1, b.layer1):
                for p in mod.parameters(): p.requires_grad = False
            s.d = nn.Dropout(0.3); s.h3 = nn.Linear(512, 3); s.hP = nn.Linear(512, 1); s.hC = nn.Linear(512, 1); s.h2 = nn.Linear(512, 2)
        def forward(s, x):
            f = s.b(x); g = s.d(f); return (s.h3(g), s.hP(g).squeeze(1), s.hC(g).squeeze(1), s.h2(g)), f
    @torch.no_grad()
    def predict(m, idx):
        m.eval(); A = [[], [], [], [], []]
        for i in range(0, len(idx), 64):
            with torch.autocast(dev, dtype=torch.float16, enabled=AMP): o, f = m(prep(Xg[idx[i:i + 64]], False))
            a, b, c, d = [t.float() for t in o]
            for L, v in zip(A, (torch.softmax(a, 1), torch.sigmoid(b), torch.sigmoid(c), torch.softmax(d, 1)[:, 1], f.float())): L.append(v.cpu().numpy())
        return [np.concatenate(L) for L in A]
    def bpos(t): t = np.asarray(t); pos = int(t.sum()); return torch.tensor((len(t) - pos) / pos if pos > 0 else 1.0, dtype=torch.float32, device=dev)
    S = len(SEEDS); P3 = np.zeros((S, n, 3)); PP = np.zeros((S, n)); PC = np.zeros((S, n)); PS = np.zeros((S, n)); EMB = []
    for si, seed in enumerate(SEEDS):
        for k, (tri, tei) in enumerate(folds, 1):
            torch.manual_seed(seed * 100 + k); np.random.seed(seed * 100 + k)
            cnt = np.bincount(y1[tri], minlength=3); w3 = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
            s2 = y2[tri][y2[tri] >= 0]; w2 = torch.tensor([1.0, max(1.0, (s2 == 0).sum() / max(1, (s2 == 1).sum()))], dtype=torch.float32, device=dev)
            wP = bpos(y1[tri] == 0); wC = bpos(y1[tri] == 2); m = Net().to(dev)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=WD); sc = torch.amp.GradScaler(enabled=AMP)
            c3 = nn.CrossEntropyLoss(weight=w3, label_smoothing=0.1); c2 = nn.CrossEntropyLoss(weight=w2, label_smoothing=0.1); bP = nn.BCEWithLogitsLoss(pos_weight=wP); bC = nn.BCEWithLogitsLoss(pos_weight=wC)
            for ep in range(EPOCHS):
                m.train(); perm = np.random.permutation(tri)
                for i in range(0, len(perm), BS):
                    b = perm[i:i + BS]
                    if len(b) < 2: continue
                    t1 = torch.from_numpy(y1[b]).to(dev); t2 = torch.from_numpy(y2[b]).to(dev); opt.zero_grad()
                    with torch.autocast(dev, dtype=torch.float16, enabled=AMP):
                        o, _ = m(prep(Xg[b], True)); a, p_, c_, d_ = [t.float() for t in o]
                        l = c3(a, t1) + bP(p_, (t1 == 0).float()) + bC(c_, (t1 == 2).float()); mk = t2 >= 0
                        if mk.any(): l = l + 0.5 * c2(d_[mk], t2[mk])
                    sc.scale(l).backward(); sc.step(opt); sc.update()
            a, b_, c_, d_, f = predict(m, tei); P3[si, tei] = a; PP[si, tei] = b_; PC[si, tei] = c_; PS[si, tei] = d_
            if si == 0: EMB.append((tei, f))
            print(f"ResNet {tag} seed{seed} fold{k}: recording macro-F1 {macro(y1[tei], a.argmax(1)):.3f}", flush=True)
            del m, opt
            if dev == "cuda": torch.cuda.empty_cache()
    EO = np.empty(len(EMB), dtype=object)
    for i_, e_ in enumerate(EMB): EO[i_] = e_
    np.savez(cp, P3=P3, PP=PP, PC=PC, PS=PS, EMB=EO); return P3, PP, PC, PS, EMB

# ===================================================== 3. BOOTSTRAP OVER CHILDREN =====================================================
rng = np.random.default_rng(0); DRAWS = rng.integers(0, G, (NBOOT, G))
REC_IDX = [np.concatenate([child_idx[g] for g in d]) for d in DRAWS]
def auc_task(score_rec, task, level, draw=None):
    """AUROC of a recording-level score for a task, at recording or child level; draw=None -> full data, else bootstrap draw index."""
    if level == 'recording':
        y, mk = TASKS[task]; idx = np.arange(n) if draw is None else REC_IDX[draw]; idx = idx[mk[idx]]; return auc(y[idx], score_rec[idx])
    y, mk = CH_TASK[task]; s = to_child(score_rec); idx = np.arange(G) if draw is None else DRAWS[draw]; idx = idx[mk[idx]]; return auc(y[idx], s[idx])
def ci(vals): v = np.array(vals); v = v[~np.isnan(v)]; return np.percentile(v, 2.5), np.percentile(v, 97.5)
def auc_table(S, tag):
    """S: dict model -> dict task -> recording-level score.  Returns tidy DataFrame with estimate and 95% CI (children resampled)."""
    rows = []
    for level in ('recording', 'child'):
        for task in TASKS:
            for mname, sd in S.items():
                est = auc_task(sd[task], task, level); lo, hi = ci([auc_task(sd[task], task, level, b) for b in range(NBOOT)])
                rows.append(dict(set=tag, level=level, task=task, model=mname, auroc=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)
def diff_table(S, pairs, tag):
    rows = []
    for level in ('recording', 'child'):
        for task in TASKS:
            for a, b in pairs:
                if a not in S or b not in S: continue
                est = auc_task(S[a][task], task, level) - auc_task(S[b][task], task, level)
                lo, hi = ci([auc_task(S[a][task], task, level, k) - auc_task(S[b][task], task, level, k) for k in range(NBOOT)])
                rows.append(dict(set=tag, level=level, task=task, comparison=f"{a} minus {b}", diff=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)
def p3_macro(p3, level, draw=None):
    if level == 'recording': idx = np.arange(n) if draw is None else REC_IDX[draw]; return macro(y1[idx], p3[idx].argmax(1))
    pc = np.array([p3[i].mean(0) for i in child_idx]); idx = np.arange(G) if draw is None else DRAWS[draw]; return macro(ch_y1[idx], pc[idx].argmax(1))
def f1_table(P3d, tag):
    rows = []
    for level in ('recording', 'child'):
        fl = macro(y1, np.zeros(n, int)) if level == 'recording' else macro(ch_y1, np.zeros(G, int))
        for mname, p3 in P3d.items():
            est = p3_macro(p3, level); lo, hi = ci([p3_macro(p3, level, b) for b in range(NBOOT)]); rows.append(dict(set=tag, level=level, model=mname, macroF1=est, lo=lo, hi=hi, floor_all_pneumonia=fl))
    return pd.DataFrame(rows)

# ---- heads ----
def lr_fixed(): return LogisticRegression(C=C_FIX, class_weight='balanced', max_iter=300)
def fixed_scores(X, tr, te):                                   # PCA-128 + C=0.01 (repeated partitions, age comparison)
    sc = StandardScaler().fit(X[tr]); A = sc.transform(X[tr]); B = sc.transform(X[te])
    if A.shape[1] > NPC: p = PCA(NPC, random_state=0).fit(A); A = p.transform(A); B = p.transform(B)
    out = {}
    for t, (y, mk) in TASKS.items():
        trm = np.zeros(n, bool); trm[tr] = True; trm &= mk; pos = np.isin(tr, np.where(trm)[0]); out[t] = lr_fixed().fit(A[pos], y[tr][pos]).decision_function(B)
    m3 = lr_fixed().fit(A, y1[tr]); p3 = np.zeros((len(te), 3)); p3[:, m3.classes_] = m3.predict_proba(B); out['p3'] = p3; return out
def tuned_scores(X, tr, te, grouped=True):                     # Table 2 head: penalty chosen by inner CV, no PCA
    sc = StandardScaler().fit(X[tr]); A = sc.transform(X[tr]); B = sc.transform(X[te])
    def lr(y, rows, scoring):
        a = A[rows]; yy = y[rows]; g = pid[tr][rows]
        try:
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(a, yy, g)) if grouped else list(StratifiedKFold(3, shuffle=True, random_state=0).split(a, yy))
            return LogisticRegressionCV(Cs=CS, cv=inner, scoring=scoring, class_weight='balanced', max_iter=300, n_jobs=2).fit(a, yy)
        except Exception: return lr_fixed().fit(a, yy)
    allr = np.arange(len(tr)); m3 = lr(y1[tr], allr, 'f1_macro'); p3 = np.zeros((len(te), 3)); p3[:, m3.classes_] = m3.predict_proba(B)
    pP = lr((y1[tr] == 0).astype(int), allr, 'roc_auc').predict_proba(B)[:, 1]; pC = lr((y1[tr] == 2).astype(int), allr, 'roc_auc').predict_proba(B)[:, 1]
    rs = np.where(y2[tr] >= 0)[0]; pS = lr(y2[tr], rs, 'roc_auc').predict_proba(B)[:, 1]
    return dict(pneumonia_vs_rest=pP, control_vs_pneumonia=pC, severity=pS, p3=p3)
def run_scores(X, folds, fn):
    O = {t: np.zeros(n) for t in TASKS}; P3 = np.zeros((n, 3))
    for tr, te in folds:
        r = fn(X, tr, te)
        for t in TASKS: O[t][te] = r[t]
        P3[te] = r['p3']
    return O, P3
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def save_oof(name, O, P3, folds, seed_label='ensemble', extra=None):
    fold = np.zeros(n, int)
    for k, (_, te) in enumerate(folds, 1): fold[te] = k
    d = pd.DataFrame(dict(recording=[os.path.basename(p) for p in df.audio_path], child_id=pid, age=age, sex=sex, diagnosis=df.diagnosis.values, severity=y2, fold=fold, seed=seed_label,
                          p_pneumonia_class=P3[:, 0], p_nonpneumonic_class=P3[:, 1], p_control_class=P3[:, 2], score_pneumonia_vs_rest=O['pneumonia_vs_rest'], score_control_vs_pneumonia=O['control_vs_pneumonia'], score_severity=O['severity']))
    d.to_csv(f"{OUT}/oof_{name}.csv", index=False)

# ===================================================== EXP 1 : Table 2 (patient-grouped, partition 0) =====================================================
print("\n================ EXP 1: Table 2 (children kept together, partition 0) ================", flush=True)
F0 = FOLDS_G[0]
P3r, PPr, PCr, PSr, EMBr = run_resnet(F0, 'grouped')
RES = {'pneumonia_vs_rest': PPr.mean(0), 'control_vs_pneumonia': PCr.mean(0), 'severity': PSr.mean(0)}; RES_P3 = P3r.mean(0)
save_oof('resnet18_grouped', RES, RES_P3, F0)
pd.DataFrame([dict(seed=s, recording=os.path.basename(df.audio_path[i]), child_id=pid[i], p_pneumonia=PPr[s, i], p_control=PCr[s, i], p_severe=PSr[s, i]) for s in range(len(SEEDS)) for i in range(n)]).to_csv(f"{OUT}/oof_resnet18_grouped_per_seed.csv", index=False)
SC = {'ResNet-18': RES}; P3D = {'ResNet-18': RES_P3}
for k, X in FE.items():
    O, P3 = run_scores(X, F0, tuned_scores); SC[f'{k} features'] = O; P3D[f'{k} features'] = P3; save_oof(f'{k}_grouped_tunedhead', O, P3, F0)
T2 = auc_table(SC, 'table2'); T2f = f1_table(P3D, 'table2'); T2.to_csv(f"{OUT}/table2_auroc.csv", index=False); T2f.to_csv(f"{OUT}/table2_macroF1.csv", index=False)
print(T2f.round(3).to_string(index=False)); print(T2.round(3).to_string(index=False))

# ===================================================== EXP 1 (cont.) : repeated partitions -> inflation (Fig 2) =====================================================
print("\n================ inflation over", R_PART, "partitions (fixed head) ================", flush=True)
infl = []; GRP = {}
for tag, X in FE.items():
    for r in range(R_PART):
        og, pg = run_scores(X, FOLDS_G[r], fixed_scores); orr, pr_ = run_scores(X, FOLDS_R[r], fixed_scores); GRP[(tag, r)] = og
        for task in TASKS: infl.append(dict(features=tag, partition=r, metric=task, grouped=auc_task(og[task], task, 'recording'), random=auc_task(orr[task], task, 'recording')))
        infl.append(dict(features=tag, partition=r, metric='macroF1', grouped=macro(y1, pg.argmax(1)), random=macro(y1, pr_.argmax(1))))
        print(f"  {tag} partition {r} done", flush=True)
D = pd.DataFrame(infl); D['delta'] = D.random - D.grouped; D.to_csv(f"{OUT}/inflation_per_partition.csv", index=False); S = []
for (tag, m), g in D.groupby(['features', 'metric']):
    d = g.delta.values; Rn = len(d); mu = d.mean(); sd = d.std(ddof=1); t = stats.t.ppf(.975, Rn - 1); nb = t * sd * np.sqrt(1 / Rn + 0.25)
    S.append(dict(features=tag, metric=m, grouped_mean=g.grouped.mean(), random_mean=g.random.mean(), inflation=mu, NB_lo=mu - nb, NB_hi=mu + nb, partitions_positive=int((d > 0).sum()), R=Rn))
S = pd.DataFrame(S); S.to_csv(f"{OUT}/inflation_summary_NB.csv", index=False); print(S.round(3).to_string(index=False))

# ===================================================== EXP 2 : age+sex vs three audio models =====================================================
print("\n================ EXP 2: age+sex vs audio, recording and child level ================", flush=True)
def lr_ms(): return LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)
def agesex_scores(tr, te):
    out = {}
    for t, (y, mk) in TASKS.items():
        trm = np.zeros(n, bool); trm[tr] = True; trm &= mk; s = StandardScaler().fit(M[trm]); out[t] = lr_ms().fit(s.transform(M[trm]), y[trm]).decision_function(s.transform(M[te]))
    return out
def audio_fit_predict(A, B, y, tr_mask):
    if len(np.unique(y[tr_mask])) < 2: return np.zeros(len(B))
    sc = StandardScaler().fit(A[tr_mask]); a = sc.transform(A[tr_mask]); b = sc.transform(B)
    if a.shape[1] > NPC: p = PCA(NPC, random_state=0).fit(a); a = p.transform(a); b = p.transform(b)
    return lr_fixed().fit(a, y[tr_mask]).decision_function(b)
NP_AGE = 3 if SMOKE else 5
AGE = {t: np.zeros((NP_AGE, n)) for t in TASKS}; AUD = {k: {t: np.zeros((NP_AGE, n)) for t in TASKS} for k in FE}; FUS = {k: {t: np.zeros((NP_AGE, n)) for t in TASKS} for k in FE}
for pi_ in range(NP_AGE):
    for tr, te in FOLDS_G[pi_]:
        a = agesex_scores(tr, te)
        for t in TASKS: AGE[t][pi_, te] = a[t]
        for k, X in FE.items():
            for t, (y, mk) in TASKS.items():
                trm = np.zeros(n, bool); trm[tr] = True; trm &= mk; AUD[k][t][pi_, te] = audio_fit_predict(X, X[te], y, trm)
                idx = np.where(trm)[0]; inner = np.zeros(len(idx))
                for a_, b_ in GroupKFold(3).split(idx, groups=pid[idx]):
                    m2 = np.zeros(n, bool); m2[idx[a_]] = True; inner[b_] = audio_fit_predict(X, X[idx[b_]], y, m2)
                Fm = np.c_[inner, M[idx]]; sF = StandardScaler().fit(Fm); fm = lr_ms().fit(sF.transform(Fm), y[idx])
                FUS[k][t][pi_, te] = fm.decision_function(sF.transform(np.c_[AUD[k][t][pi_, te], M[te]]))
    print("  age-comparison partition", pi_, "done", flush=True)
S2 = {'Age and sex': {t: AGE[t].mean(0) for t in TASKS}}
for k in FE: S2[f'{k} features'] = {t: AUD[k][t].mean(0) for t in TASKS}; S2[f'{k} + age and sex'] = {t: FUS[k][t].mean(0) for t in TASKS}
# ResNet-18 (partition 0 only; the network was trained on that partition).  Fusion = second-level logistic regression on the out-of-fold network score + age, age^2, sex
S2r = {'Age and sex (partition 0)': {t: AGE[t][0] for t in TASKS}, 'ResNet-18': RES}; fr = {}
for t, (y, mk) in TASKS.items():
    s = logit(RES[t]); Fm = np.c_[s, M]; o = np.zeros(n); idx = np.where(mk)[0]
    for a_, b_ in GroupKFold(5).split(idx, groups=pid[idx]):
        sF = StandardScaler().fit(Fm[idx[a_]]); o[idx[b_]] = lr_ms().fit(sF.transform(Fm[idx[a_]]), y[idx[a_]]).decision_function(sF.transform(Fm[idx[b_]]))
    fr[t] = o
S2r['ResNet-18 + age and sex'] = fr
A1 = auc_table(S2, 'age_control_AST_MFCC(partitions0-4 averaged)'); A2 = auc_table(S2r, 'age_control_ResNet(partition0)'); A = pd.concat([A1, A2]); A.to_csv(f"{OUT}/exp2_auroc.csv", index=False)
pairs = []
for k in FE: pairs += [(f'{k} features', 'Age and sex'), (f'{k} + age and sex', 'Age and sex'), (f'{k} + age and sex', f'{k} features')]
Dd = diff_table(S2, pairs, 'age_control_AST_MFCC'); Dd2 = diff_table(S2r, [('ResNet-18', 'Age and sex (partition 0)'), ('ResNet-18 + age and sex', 'Age and sex (partition 0)'), ('ResNet-18 + age and sex', 'ResNet-18')], 'age_control_ResNet')
Dd = pd.concat([Dd, Dd2]); Dd.to_csv(f"{OUT}/exp2_differences.csv", index=False); print(A.round(3).to_string(index=False)); print(Dd.round(3).to_string(index=False))
print("NOTE: AST/MFCC = fixed head (PCA-128, C=0.01), partitions 0-4 averaged (as Figure 3).  ResNet = 3-seed ensemble, partition 0 only; its age+sex reference is also partition 0.")

# ===================================================== EXP 3 : nearest neighbour WITHOUT same-child neighbours =====================================================
print("\n================ EXP 3: nearest neighbour, same-child neighbours forbidden ================", flush=True)
def nn_rows(tag, Z, groups_of_rows):
    """Z: embeddings; groups_of_rows: list of index arrays (each fold for ResNet; one array of all recordings for AST/MFCC)."""
    obs = []; cha = []; same_child_obs = []; same_child_cha = []
    for idx in groups_of_rows:
        z = Z[idx]; z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8); sim = z @ z.T; np.fill_diagonal(sim, -9); p = pid[idx]; yl = y1[idx]
        same_child_nn = sim.argmax(1); same_child_obs.append((p[same_child_nn] == p).mean())
        same_child_cha.append(np.mean([((p == q).sum() - 1) / (len(idx) - 1) for q in p]))
        sim2 = sim.copy(); sim2[p[:, None] == p[None, :]] = -9; nn2 = sim2.argmax(1)
        obs.append((yl[nn2] == yl).mean())
        cha.append(np.mean([((yl[p != p[i]] == yl[i]).mean()) for i in range(len(idx))]))
    return dict(features=tag, same_diagnosis_observed_pct=100 * np.mean(obs), same_diagnosis_chance_pct=100 * np.mean(cha), same_child_NN_pct=100 * np.mean(same_child_obs), same_child_chance_pct=100 * np.mean(same_child_cha), n_folds_or_sets=len(obs))
E3 = []
Zr = np.zeros((n, EMBr[0][1].shape[1])); [Zr.__setitem__(tei, f) for tei, f in EMBr]
E3.append(nn_rows('ResNet-18, mean of folds', Zr, [tei for tei, _ in EMBr]))
for k, X in FE.items():
    Z = StandardScaler().fit_transform(X); Z = PCA(min(NPC, Z.shape[1]), random_state=0).fit_transform(Z) if Z.shape[1] > NPC else Z
    E3.append(nn_rows(f'{k}, all recordings', Z, [np.arange(n)]))
E3 = pd.DataFrame(E3); E3.to_csv(f"{OUT}/exp3_nn_without_same_child.csv", index=False); print(E3.round(3).to_string(index=False))
# same-site vs different-site (AST/MFCC), the part of Figure 4 text
rows = []
for k, X in FE.items():
    Z = StandardScaler().fit_transform(X); Z = PCA(min(NPC, Z.shape[1]), random_state=0).fit_transform(Z) if Z.shape[1] > NPC else Z; Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); Sm = Zn @ Zn.T; np.fill_diagonal(Sm, -9); nn = Sm.argmax(1)
    for nm, f in (('same_child', lambda a, b: pid[a] == pid[b]), ('same_child_different_site', lambda a, b: (pid[a] == pid[b]) & (site[a] != site[b])), ('same_site_any_child', lambda a, b: site[a] == site[b]), ('same_diagnosis', lambda a, b: y1[a] == y1[b])):
        idx = np.arange(n); hit = f(idx, nn).mean(); ch = np.mean([f(np.full(n, i), idx)[idx != i].mean() for i in range(0, n, max(1, n // 300))]); rows.append(dict(features=k, relation=nm, nn_pct=100 * hit, chance_pct=100 * ch, ratio=hit / ch))
pd.DataFrame(rows).to_csv(f"{OUT}/exp3_identity_decomposition_pooled.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
# ResNet per-fold Figure 4 numbers (same-child rate and same-diagnosis, same-child neighbours allowed)
r4 = []
for k_, (tei, f) in enumerate(EMBr, 1):
    z = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8); sim = z @ z.T; np.fill_diagonal(sim, -9); nn_ = sim.argmax(1); p = pid[tei]; yl = y1[tei]
    r4.append(dict(fold=k_, nn_same_child_pct=100 * (p[nn_] == p).mean(), same_child_chance_pct=100 * np.mean([((p == q).sum() - 1) / (len(tei) - 1) for q in p]), nn_same_diag_pct=100 * (yl[nn_] == yl).mean(), same_diag_chance_pct=100 * np.mean([((yl == c).sum() - 1) / (len(tei) - 1) for c in yl])))
pd.DataFrame(r4).to_csv(f"{OUT}/exp3_resnet_fig4_per_fold.csv", index=False); print(pd.DataFrame(r4).round(3).to_string(index=False))
# chest site alone as predictor of pneumonia (grouped partition 0)
oh = pd.get_dummies(df.site).values.astype(float); so = np.zeros(n)
for tr, te in F0: so[te] = LogisticRegression(class_weight='balanced', max_iter=300).fit(oh[tr], (y1[tr] == 0).astype(int)).decision_function(oh[te])
print("site alone, pneumonia vs rest, AUROC (recording): %.3f" % auc_task(so, 'pneumonia_vs_rest', 'recording'))

# ===================================================== EXP 4 : ResNet-18 under random splitting =====================================================
if RUN_RANDOM:
    print("\n================ EXP 4: ResNet-18, children kept together vs recordings split at random ================", flush=True)
    FR_ = random_folds(0); P3x, PPx, PCx, PSx, _ = run_resnet(FR_, 'random')
    RESR = {'pneumonia_vs_rest': PPx.mean(0), 'control_vs_pneumonia': PCx.mean(0), 'severity': PSx.mean(0)}; save_oof('resnet18_random', RESR, P3x.mean(0), FR_)
    E4 = pd.concat([auc_table({'ResNet-18, children together': RES, 'ResNet-18, random recordings': RESR}, 'exp4'), ]); E4.to_csv(f"{OUT}/exp4_auroc.csv", index=False)
    E4f = f1_table({'ResNet-18, children together': RES_P3, 'ResNet-18, random recordings': P3x.mean(0)}, 'exp4'); E4f.to_csv(f"{OUT}/exp4_macroF1.csv", index=False)
    E4d = diff_table({'g': RES, 'r': RESR}, [('r', 'g')], 'exp4'); E4d.to_csv(f"{OUT}/exp4_inflation.csv", index=False)
    print(E4f.round(3).to_string(index=False)); print(E4.round(3).to_string(index=False)); print("INFLATION (random minus grouped):"); print(E4d.round(3).to_string(index=False))
    print("NOTE: one fold partition only (random_state 0); the interval resamples children, it does not capture partition-to-partition variation.")
print("\nALL DONE ->", OUT, "\nSend back: results_v2/*.csv (tables), oof_*.csv, fold_assignments.csv, this script, and 2-3 .wav files.")
