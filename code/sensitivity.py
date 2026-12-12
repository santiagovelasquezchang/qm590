import sim, numpy as np, json
S, T, d = 40, 5000, 0.5
rows = {}
for name, pol, kw in [("ETC tau=1","etc",dict(tau=1.0)),("ETC tau=2","etc",dict(tau=2.0)),("ETC tau=4","etc",dict(tau=4.0)),
                      ("Adaptive c=0","adaptive",dict(c_explore=0.0)),("Adaptive c=0.5","adaptive",dict(c_explore=0.5)),
                      ("Adaptive c=1","adaptive",dict(c_explore=1.0)),("Adaptive c=2","adaptive",dict(c_explore=2.0))]:
    R=[];G=[];V=[]
    for s in range(S):
        r,g,rv,_=sim.run(T,d,pol,s,**kw); c=np.cumsum(r); R.append([c[999],c[2499],c[-1]]); G.append(g.max()); V.append(rv.sum())
    R=np.array(R); rows[name]=dict(mean=R.mean(0).tolist(), se=(R.std(0,ddof=1)/np.sqrt(S)).tolist(), maxgap=float(max(G)), revenue=float(np.mean(V)))
    print(name, np.round(R.mean(0),0), np.round(R.std(0,ddof=1)/np.sqrt(S),0), round(max(G),3), round(np.mean(V),0))
# paired difference adaptive c=1 vs ETC tau=2 at T
a=[np.cumsum(sim.run(T,d,'adaptive',s,c_explore=1.0)[0])[-1] for s in range(S)]
e=[np.cumsum(sim.run(T,d,'etc',s,tau=2.0)[0])[-1] for s in range(S)]
diff=np.array(e)-np.array(a); print("paired diff ETC2 - Adaptive1:", diff.mean().round(1), (diff.std(ddof=1)/np.sqrt(S)).round(1), "adaptive better in", int((diff>0).sum()), "of", S)
rows["paired"]=dict(mean=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(S)),wins=int((diff>0).sum()))
json.dump(rows,open("sensitivity.json","w"),indent=1)
