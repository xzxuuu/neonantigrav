# Lab 64: the vowel-drop "retained %" is set by which words were typed in. run from project root.
import ast, math, collections, sys
src=open('proofs/script_compression_lab.py').read(); t=ast.parse(src)
fn=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='verify_abjad_vowel_entropy'][0]
L={n.targets[0].id:ast.literal_eval(n.value) for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.List)}
sk=lambda w:''.join(c for c in w if c not in 'aeiouy') or '_'
def ret(ws):
    H=lambda c:-sum(v/len(ws)*math.log2(v/len(ws)) for v in c.values())
    return 100*H(collections.Counter(map(sk,ws)))/H(collections.Counter(ws))
for k,v in L.items(): print(f'{k:15s} n={len(v)} distinct={len(set(v))} retained={ret(v):.1f}%')
# control: an ordinary English sentence list instead of a hand-built minimal-pair list
ctl=("the of and to in that was his he it with is for as had you not be her on at by which have or from this him but all she they were my are me one their so an said them we who would been will no when there if more out up into do any your what has man could other than our some very time upon about may its only now like little then can made should did us such a great before must two these see know over much down after first mr good men own never most old shall day where those came come himself way work life without go make well through being long say might how am too even def again many back here think every people went same last thought away under take found hand eyes still place while just also young yet though against things get ever give god years off face nothing right once another left part saw house world head three took new love always mrs put night each king between tell mind heart few because thing whom far seemed looked called whole de set both got find done heard look name days told let lady question").split()
print(f'control: {len(set(ctl))} common English words: retained={ret(sorted(set(ctl))):.1f}%')
