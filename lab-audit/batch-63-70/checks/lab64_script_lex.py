# Lab 64: the script's 29,286 with and without its non-word fragments. run from project root.
import ast
t=ast.parse(open('proofs/script_compression_lab.py').read())
lex=next(ast.literal_eval(n.value) for f in t.body if isinstance(f,ast.FunctionDef) and f.name=='verify_scriptio_continua_and_case' for n in f.body if isinstance(n,ast.Assign) and n.targets[0].id=='lex')
def count(L,s='tobeornottobethatisthequestion'):
    w=[1]
    for i in range(1,len(s)+1): w.append(sum(w[i-k] for k in range(1,i+1) if s[i-k:i] in L))
    return w[-1]
frag={'t','o','n','s','h','e','r','st','isth','equest','ornot','tobe','tis','est'}
print('script lexicon:',count(lex),'| single letters other than a,i removed:',count({k for k in lex if len(k)>1 or k in 'ai'}),'| all non-words removed:',count(set(lex)-frag))
