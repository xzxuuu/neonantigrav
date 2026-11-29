import json,math,networkx as nx
def bottleneck(A,B):
    diag=lambda p:(p[1]-p[0])/2; inf=lambda p,q:max(abs(p[0]-q[0]),abs(p[1]-q[1]))
    cands=sorted({0.0}|{inf(a,b) for a in A for b in B}|{diag(p) for p in A+B})
    for t in cands:
        G=nx.Graph(); L=[('a',i) for i in range(len(A))]+[('db',j) for j in range(len(B))]; R=[('b',j) for j in range(len(B))]+[('da',i) for i in range(len(A))]
        G.add_nodes_from(L+R)
        for i,a in enumerate(A):
            for j,b in enumerate(B):
                if inf(a,b)<=t+1e-12: G.add_edge(('a',i),('b',j))
            if diag(a)<=t+1e-12: G.add_edge(('a',i),('da',i))
        for j,b in enumerate(B):
            if diag(b)<=t+1e-12: G.add_edge(('db',j),('b',j))
            for i in range(len(A)): G.add_edge(('db',j),('da',i))
        if len(nx.bipartite.hopcroft_karp_matching(G,top_nodes=L))//2==len(L): return t
c=json.load(open('out/b97.json')); wrong=0; worst=0; viol=0; exceeded=0
for x in c:
    true=bottleneck(x['clean'],x['h1']); diff=x['shown']-true
    wrong+=abs(diff)>1e-9; worst=max(worst,diff); viol+=true>2*x['dH']+1e-9; exceeded+=x['shown']>2*x['dH']+1e-9
print(f"  {len(c)} perturbations: shown d_B differs from the true bottleneck distance in {wrong} (largest excess {worst:.3f}); page would show EXCEEDED in {exceeded}; true theorem violations {viol}")
