"""Port of the research V0.1 M1/M2 gate to explicitly supplied prepared inputs.

Published SM12 uses M2. The Development matching gate terminates this entry.
"""
import hashlib

import numpy as np

SEED = 2026121401

def generator(*keys):
 return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(str((SEED,keys)).encode()).digest()[:16],'big')))

def compute_s(target,operators,w):
 L=np.mean(operators,axis=0)
 fitted=np.linalg.solve(L,target.ravel()).reshape(8,8)
 fitted=(fitted+fitted.T)/2
 ev,v=np.linalg.eigh(fitted)
 if ev[0]<-1e-10*np.max(abs(ev)):raise ValueError('M2_FITTED_COVARIANCE_INDEFINITE')
 return (v*np.maximum(ev,0))@v.T,ev

def geodesic_projection(x,g,z=None,chi=None):
 # x and g are shifted latent Q and its ambient innovation. z is the
 # complement component parallel to w; chi is remaining squared noise.
 dot=np.sum(x*g,axis=-1)
 norm2=np.sum(g*g,axis=-1)
 if z is not None:
  dot+=np.sqrt(np.maximum(0,64-np.sum(x*x,axis=-1)))*z
  norm2+=z*z+chi
 tangent=g-dot[...,None]*x/64
 theta=np.sqrt(np.maximum(0,norm2-dot*dot/64))/8
 return np.cos(theta)[...,None]*x+np.sinc(theta/np.pi)[...,None]*tangent

def synthesized():
 g=generator('synthetic');b=np.linalg.qr(g.normal(size=(63,8)))[0];w=g.normal(size=(30,63));w*=8/np.linalg.norm(w,axis=1,keepdims=True)
 ambient=g.normal(size=(30,8))*.03; x=w@b
 proj=geodesic_projection(x,ambient)
 u=ambient@b.T; u-=np.sum(u*w,axis=1,keepdims=True)*w/64
 th=np.linalg.norm(u,axis=1)/8
 direct=np.cos(th)[:,None]*w+np.sinc(th/np.pi)[:,None]*u
 assert np.max(abs(proj-direct@b))<1e-12 and np.max(abs(np.linalg.norm(direct,axis=1)-8))<1e-12
 full=g.normal(size=(30,63))*.04; orth=(w-x@b.T)
 ortho_noise=full-(full@b)@b.T
 z=np.sum(orth*ortho_noise,axis=1)/np.linalg.norm(orth,axis=1)
 chi=np.sum(ortho_noise**2,axis=1)-z*z
 u=full-np.sum(full*w,axis=1,keepdims=True)*w/64
 th=np.linalg.norm(u,axis=1)/8
 direct=np.cos(th)[:,None]*w+np.sinc(th/np.pi)[:,None]*u
 assert np.max(abs(geodesic_projection(x,full@b,z,chi)-direct@b))<1e-12
 assert np.array_equal(geodesic_projection(x,np.zeros_like(x)),x)
 print('Synthetic explicit sphere / projected step parity passed.',flush=True)


def calibrate(prepared, basis, center, W):
 # Archive binding is performed by the caller. Keep the frozen patient order.
 prepared = list(prepared)
 if len(prepared) != 400:
  raise ValueError("M1/M2 require the frozen Development 400 patient order")
 ev,V=np.linalg.eigh(W);U=(V*np.sqrt(ev))@V.T
 cov=[];op=[]; mean_a=[]; raw=[]; corr=[]
 for t,q,r in prepared:
  idx=np.flatnonzero(np.diff(t)==1)
  d=q[idx+1]-q[idx]; n=r[idx]+r[idx+1]
  raw.append(np.sqrt(np.einsum('ni,ij,nj->n',d,W,d).mean()))
  C=d.T@d/len(d)-n.mean(0);cov.append(C);corr.append(np.trace(W@C))
  xx=q[idx]+center@basis
  A=np.eye(8)-np.einsum('ni,nj->nij',xx,xx)/64
  op.append(np.einsum('nik,njl->ijkl',A,A).reshape(64,64)/len(A));mean_a.append(A.mean(0))
 target=np.mean(cov,axis=0)
 trace=float(np.mean(corr))
 if trace<=0:raise ValueError('NONPOSITIVE_DEVELOPMENT_TRACE')
 S,eig=compute_s(target,op,W)
 var=trace/np.trace(W@np.mean(mean_a,axis=0))
 root_e,root_v=np.linalg.eigh(S); L=root_v*np.sqrt(np.maximum(root_e,0))
 target_white=U@target@U
 def spectrum(a):
  e=np.linalg.eigvalsh(a)
  return e/e.sum()
 diagnostics=[]
 for model in ('M1','M2'):
  maps=[];rrms=[];invalid=np.zeros(8,dtype=int);trials=np.zeros(8,dtype=int)
  for i,(t,q,r) in enumerate(prepared):
   idx=np.flatnonzero(np.diff(t)==1)
   start=q[idx]+center@basis
   R0=np.linalg.cholesky(r[idx]);R1=np.linalg.cholesky(r[idx+1])
   rows=[];rp=[]
   for k in range(8):
    rng=generator('dev_matching',model,i,k)
    shape=(8,len(idx),8)
    def noise(R):return np.einsum('bni,nji->bnj',rng.normal(size=shape),R)
    state=start-noise(R0)
    bad=np.sum(state*state,axis=-1)>64
    invalid[k]+=int(bad.sum());trials[k]+=bad.size
    for _ in range(32):
     if not bad.any():break
     proposal=start-noise(R0)
     state[bad]=proposal[bad]
     bad=np.sum(state*state,axis=-1)>64
    if bad.any():raise ValueError('INITIAL_CONDITIONAL_SAMPLER_FAILED')
    g=rng.normal(size=shape)
    if model=='M1':
     z=rng.normal(size=shape[:-1])*np.sqrt(var)
     chi=rng.chisquare(54,size=shape[:-1])*var
     end=geodesic_projection(state,g*np.sqrt(var),z,chi)
    else:end=geodesic_projection(state,g@L.T)
    d=(end-start+noise(R1)).reshape(-1,8)
    moment=d.T@d/len(d)
    rp.append(np.sqrt(np.trace(W@moment)))
    rows.append(moment-(r[idx]+r[idx+1]).mean(0))
   maps.append(rows);rrms.append(rp)
  cv=np.mean(maps,axis=0)
  med=np.median(rrms,axis=0)
  # Batch summaries are used to estimate Monte Carlo variability; full
  # mean-moment estimates use all draws inside the patient weights.
  overall=np.mean(cv,axis=0)
  white=U@overall@U
  one=np.trace(W@cv,axis1=1,axis2=2)
  frobs=[np.linalg.norm(U@c@U-target_white)/np.linalg.norm(target_white) for c in cv]
  spectral=[np.linalg.norm(spectrum(U@c@U)-spectrum(target_white))/np.linalg.norm(spectrum(target_white)) for c in cv]
  records=[
    ('projected_ball_initial_rejection',0.,invalid.sum()/trials.sum(),.01,invalid/trials,.002),
    ('median_patient_weighted_RMS_relative_error',0.,abs(float(np.mean(med))/np.median(raw)-1),.10,med/np.median(raw)-1,.02),
    ('corrected_MSD_relative_error',0.,abs(float(np.trace(W@overall))/trace-1),.10,one/trace-1,.02),
    ('weighted_covariance_relative_Frobenius',0.,np.linalg.norm(white-target_white)/np.linalg.norm(target_white),.25,frobs,.05),
    ('normalized_eigenspectrum_relative_L2',0.,np.linalg.norm(spectrum(white)-spectrum(target_white))/np.linalg.norm(spectrum(target_white)),.25,spectral,.05)]
  for name,ref,estimate,tol,batches,mtol in records:
   se=float(np.std(batches,ddof=1)/np.sqrt(len(batches)))
   diagnostics.append([model,name,float(estimate),tol,se,mtol,'PASS' if estimate<=tol and se<=mtol else 'FAIL'])
  print('Development matching finished',model,flush=True)
  if model=='M2':m2={'observed_RMS':float(np.median(raw)),'simulated_RMS':float(np.mean(med)),'observed_corrected_MSD':trace,'simulated_corrected_MSD':float(np.trace(W@overall)),'simulated_covariance':overall.tolist()}

 status = 'PASS' if all(row[-1] == 'PASS' for row in diagnostics if row[0] == 'M2') else 'FAIL'
 return {'development_matching_gate': status, 'M2_diagnostics': m2,
         'columns': ['model', 'criterion', 'estimate', 'maximum_allowed', 'mc_se', 'maximum_mc_se', 'status'],
         'diagnostics': diagnostics}
