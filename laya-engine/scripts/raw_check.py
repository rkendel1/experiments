"""Raw logits of the engine against ONNX Runtime on the pinned graph, with the action head's pre-softmax output exposed."""
import onnx, onnxruntime as ort, numpy as np, json, os, sys
src='/home/user/models/laya'; d='/home/user/lab/act'; os.makedirs(d, exist_ok=True)
if not os.path.exists(d+'/laya.onnx.data'): os.link(src+'/laya.onnx.data', d+'/laya.onnx.data')
m=onnx.load(src+'/laya.onnx', load_external_data=False); m.graph.output.append(onnx.helper.make_tensor_value_info('linear_123',1,['batch',2])); onnx.save(m, d+'/laya.onnx')
s=ort.InferenceSession(d+'/laya.onnx'); ml=ma=0; lo=[]; n=0
for l in open(sys.argv[1]):
    ids,mk,q,lg,a=json.loads(l)
    if len(mk)<2: continue
    r=s.run(['logits','linear_123'],{'input_ids':np.array([ids],np.int64),'attention_mask':np.ones((1,len(ids)),np.int64),'marker_pos':np.array([mk],np.int64),'marker_mask':np.ones((1,len(mk)),bool),'qtype':np.array([q],np.int64)})
    ml=max(ml,np.abs(r[0][0]-lg).max()); ma=max(ma,np.abs(r[1][0]-a).max()); lo.append(r[1][0]); n+=1
lo=np.array(lo); print(n,'questions; max |d option logit|',ml,'; max |d action logit|',ma,'; oracle action logits: act',lo[:,0].min(),lo[:,0].max(),' other',lo[:,1].min(),lo[:,1].max(), 'min gap',(lo[:,0]-lo[:,1]).min())
