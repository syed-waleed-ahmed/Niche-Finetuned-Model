"""Which library names does each training answer need that its question does not say?"""
import ast,json,re,sys,collections,hashlib
from pathlib import Path
from fastapi_assistant import apicheck as A
from fastapi_assistant.evaluation import extract_code_blocks
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
def used(blocks):
    trees=[]
    for b in blocks:
        try: trees.append(ast.parse(b))
        except Exception: pass
    c=A._Checker(trees)
    for n in c.nodes: c._bind(n)
    out=set()
    for n in c.nodes:
        if isinstance(n,ast.ImportFrom) and n.module and n.module.split('.')[0] in A.CHECKED:
            if '.' in n.module: out.add(n.module)
            out|={a.name for a in n.names if a.name!='*'}
        elif isinstance(n,ast.Attribute):
            o=c._resolve(n.value)
            if isinstance(o,(A._Known,A._Instance)): out.add(n.attr)
        if isinstance(n,ast.Call):
            f=c._resolve(n.func)
            if isinstance(f,(A._Known,A._Method)): out|={k.arg for k in n.keywords if k.arg}
    return out
def load(root):
    rows=[json.loads(l) for l in open(root/'data/fastapi_qa_train.jsonl',encoding='utf-8')]
    U=[used(extract_code_blocks(r['output'])) for r in rows]
    df=collections.Counter(x for u in U for x in u)
    items=[]
    for i,(r,u) in enumerate(zip(rows,U)):
        said=r['instruction']+'\n'+r.get('input','')
        need={x for x in u if df[x]<=len(rows)*0.05 and not re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)',said)}
        items.append(dict(i=i,q=r['instruction'],input=r.get('input',''),need=need,half=int(hashlib.sha256(r['instruction'].encode()).hexdigest(),16)%2))
    return items,df
if __name__=='__main__':
    it,df=load(ROOT); w=[x for x in it if x['need']]
    print(len(it),'rows',len(w),'with needs',sum(len(x['need']) for x in w),'names; halves',collections.Counter(x['half'] for x in w))
    print('too common, left out:',[(k,v) for k,v in df.most_common(40) if v>len(it)*0.05])
    print(collections.Counter(n for x in w for n in x['need']).most_common(60))
    for x in w[5:300:40]: print(x['q'][:100],'->',sorted(x['need']))
