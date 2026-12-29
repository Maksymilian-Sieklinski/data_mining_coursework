from results import *
J=np.load(OUT/'final_joined_quick.npy'); N=np.load(OUT/'networks.npy'); t=np.array(json.load(open(OUT/'facts_training.json')))
print('joined by fold',losses(J).round(4), 'minus logistic training', (losses(J)-t).round(4)); d=losses((2*J+N)/3)-losses(J); print('with networks as third', d.mean().round(5), d.round(5).tolist())
for n in ('nb','kernels'):
    pass
g=np.load(OUT/'nb_pairs_groups.npy'); 
a=data['discharge']; home=(a=='1').to_numpy(); w,_=decide(J); print('<30 total',(y==2).sum(),'answered',(w==2).sum(),'found',((w==2)&(y==2)).sum())
