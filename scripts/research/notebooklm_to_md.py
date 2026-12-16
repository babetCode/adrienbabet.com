#!/usr/bin/env python3
"""Convert a NotebookLM chat panel, saved as HTML, to Markdown.

Usage: notebooklm_to_md.py INPUT OUTPUT

Get INPUT by copying the chat panel's outer HTML from the browser inspector.
Citations collapsed behind the "..." button appear as [...], so expand them
before copying. The quoted passage in each citation popup is not in the HTML.
"""
import re
import sys
from html.parser import HTMLParser

if len(sys.argv)!=3: sys.exit(__doc__)
src,dst=sys.argv[1:]
VOID={'br','hr','img','input','meta','link','source','wbr'}
class N:
    def __init__(s,t,a,p=None): s.t,s.a,s.k,s.p=t,dict(a),[],p
    @property
    def c(s): return (s.a.get('class') or '').split()
    def find(s,f):
        for x in s.k:
            if isinstance(x,N):
                if f(x): yield x
                else: yield from x.find(f)
class P(HTMLParser):
    def __init__(s): super().__init__(); s.root=s.cur=N('root',[])
    def handle_starttag(s,t,a):
        n=N(t,a,s.cur); s.cur.k.append(n)
        if t not in VOID: s.cur=n
    def handle_startendtag(s,t,a): s.cur.k.append(N(t,a,s.cur))
    def handle_endtag(s,t):
        n=s.cur
        while n.p and n.t!=t: n=n.p
        if n.p: s.cur=n.p
    def handle_data(s,d): s.cur.k.append(d)
p=P(); p.feed(open(src,encoding='utf-8').read())
SKIP={'thinking-chain-view','mat-icon','chat-actions','follow-up','mat-card-actions'}
def wrap(m,x):
    b=x.strip()
    return x.replace(b,m+b+m,1) if b else x
def md(n,cites):
    if isinstance(n,str): return n.replace('\xa0',' ')
    if 'data-math' in n.a: return '$'+n.a['data-math']+'$'
    if n.t=='button' and 'citation-marker' in n.c:
        lab=[x.a['aria-label'] for x in n.find(lambda x:'aria-label' in x.a)]
        if lab and (m:=re.match(r'(\d+): (.*)',lab[0])):
            cites[int(m[1])]=m[2]; return f'[{m[1]}]'
        cites['more']=cites.get('more',0)+1; return '[…]'
    if n.t in SKIP or n.t=='button': return ''
    kids=lambda:''.join(md(x,cites) for x in n.k)
    if n.t in('ul','ol'):
        out=[];i=0
        for li in n.find(lambda x:x.t=='li'):
            i+=1; mark=f'{i}. ' if n.t=='ol' or 'ordered-list-item' in li.c else '- '
            out.append(mark+md(li,cites).strip().replace('\n','\n   '))
        return '\n\n'+'\n'.join(out)+'\n\n'
    if n.t=='table':
        rows=[[md(c,cites).strip().replace('\n',' ').replace('|','\\|') for c in r.find(lambda x:x.t in('td','th'))] for r in n.find(lambda x:x.t=='tr')]
        rows.insert(1,['---']*len(rows[0]))
        return '\n\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows)+'\n\n'
    x=kids()
    if n.t in('b','strong'): return wrap('**',x)
    if n.t in('i','em'): return wrap('*',x)
    if n.t=='code': return wrap('`',x)
    if n.t=='br': return '\n'
    if n.t=='hr': return '\n\n---\n\n'
    if n.t=='blockquote': return '\n\n'+'\n'.join('> '+l for l in x.strip().split('\n'))+'\n\n'
    for c in n.c:
        if c.startswith('heading'): return '\n\n'+'#'*min(int(c[7:])+1,6)+' '+x.strip()+'\n\n'
    if n.t=='p' or (n.t=='div' and 'paragraph' in n.c and 'table-paragraph' not in n.c): return '\n\n'+x.strip()+'\n\n'
    return x
out=['# NotebookLM conversation'];turn=0;total=more=0
for m in p.root.find(lambda x:x.t=='chat-message'):
    user=next(m.find(lambda x:'from-user-container' in x.c),None) is not None
    body=next(m.find(lambda x:'message-text-content' in x.c))
    cites={}
    text=re.sub(r'\n(?:[ \t]*\n)+','\n\n',md(body,cites)).strip()
    turn+=user
    out.append(f'## {turn}. {"User" if user else "NotebookLM"}\n\n{text}')
    more+=cites.pop('more',0)
    if cites:
        out.append('**Citations**\n\n'+'\n'.join(f'- [{k}] {v}' for k,v in sorted(cites.items())))
        total+=len(cites)
if not turn: sys.exit(f'No NotebookLM messages found in {src}')
open(dst,'w',encoding='utf-8').write('\n\n'.join(out)+'\n')
print(f'{dst}: {turn} exchanges, {total} citations listed, {more} collapsed')
