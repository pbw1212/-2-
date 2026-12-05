import os, numpy as np
from dmodule import audio_io, speaker
root=r"C:\Users\Lenovo\Desktop\临时工作\_work\repo\-2--main\a_module\examples"
dirs=[os.path.join(root,"clinic","audio"), os.path.join(root,"smoke")]
def find(name):
    for d in dirs:
        p=os.path.join(d,name)
        if os.path.exists(p): return p
    raise FileNotFoundError(name)
be=speaker.CamppBackend(r"models\campplus.onnx")
def emb(name, trim):
    s,r=audio_io.read_wav(find(name)); s,r=audio_io.resample(s,r)
    if trim:
        st=audio_io.voiced_stats(s,r); seg=st["segments"]
        if seg: s=s[int(seg[0][0]*16):int(seg[-1][1]*16)]
    return be.embed(s,r)
files=["dev_01-01.wav","dev_05-01.wav","test_01-01.wav","test_13-01.wav","test_02-01.wav","test_09-01.wav","speaker1_a_cn_16k.wav","speaker1_b_cn_16k.wav","speaker2_a_cn_16k.wav"]
for trim in (False,True):
    E={f:emb(f,trim) for f in files}
    print("trim" if trim else "raw")
    names=list(E)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            sc=float(np.dot(E[a],E[b]))
            print("  %-24s %-24s %.3f" % (a,b,sc))
