import glob, json, os, numpy as np
from dmodule import audio_io, speaker
root=r"C:\Users\Lenovo\Desktop\临时工作\_work\repo\-2--main\a_module\examples\clinic\audio"
cases={c["id"]:c for c in json.load(open(os.path.join(root,"..","cases.json"),encoding="utf-8"))}
files=sorted(glob.glob(os.path.join(root,"*.wav")))
by_voice={}
for p in files:
    cid=os.path.basename(p).split("-")[0].replace(".wav","")
    # dev_01-01 -> dev_01 ; test_01-01 -> test_01
    parts=os.path.basename(p).split("-")
    cid=parts[0]
    c=cases.get(cid)
    if not c: continue
    by_voice.setdefault(c["voice"],[]).append(p)
be=speaker.CamppBackend(r"models\campplus.onnx")
def emb(p):
    s,r=audio_io.read_wav(p); s,r=audio_io.resample(s,r)
    st=audio_io.voiced_stats(s,r); seg=st["segments"]
    if seg: s=s[int(seg[0][0]*16):int(seg[-1][1]*16)]
    return be.embed(s,r)
voices=list(by_voice)
print({v:len(by_voice[v]) for v in voices})
E={}; T={}
for v in voices:
    fs=sorted(by_voice[v]); k=max(2,min(5,len(fs)//2))
    for p in fs[:k]: E.setdefault(v,[]).append(emb(p))
    for p in fs[k:]: T.setdefault(v,[]).append(emb(p))
cent={v:np.mean(np.stack(E[v]),axis=0) for v in E}
for v in cent: cent[v]/=np.linalg.norm(cent[v])
print("test counts", {v:len(T[v]) for v in T})
same=[];diff=[]
for v in voices:
    for e in T.get(v,[]):
        for u in voices:
            sc=float(np.dot(e,cent[u]))
            (same if u==v else diff).append(sc)
print("same mean %.3f min %.3f" % (float(np.mean(same)), float(np.min(same))))
print("diff mean %.3f max %.3f" % (float(np.mean(diff)), float(np.max(diff))))
scores=np.array(same+diff); labels=np.array([1]*len(same)+[0]*len(diff))
eer,th=speaker.compute_eer(scores,labels); print("EER",eer,"th",th)
