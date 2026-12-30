"""Public aggregate consistency and optional private trace replay."""
import argparse
import json
import math
from compare import (HOME, OUT, STORE, METRICS, read, sha, require, validate_plan, verify_run,
                     compute, rates, paired_summary, superiority, PANEL, cohort)
import language_check as lang
import format_control as control


def counts(d, number):
    raw=[d[k] for k in ('tp','tn','fp','fn')]
    require(all(type(x) is int and x>=0 for x in raw) and d['n']==number and d==rates(*raw),
            'Confusion counts inconsistent')


def contrast(c, new, native):
    require(c==dict(cells=c['cells'],**paired_summary(c['cells'])),'Paired interval')
    require(math.isclose(c['gap'],new['accuracy']-native['accuracy'],abs_tol=1e-12),'Paired weighting')


def primary(m):
    require(m['reference']=='three_blinded_AI_readers','Wrong reference')
    v=m['votes']
    require(len(v)==4 and sum(v)==40 and v[0]+v[3]==m['unanimous'],'Votes')
    t=m['results']
    require(set(t)=={'activation','native','named_head','protected_ab','refer_all'},'Missing control')
    for kind,row in t.items():
        n=200 if kind in ('native','named_head') else 40
        counts(row,n)
        require(row['tp']+row['fn']==(v[2]+v[3])*(n//40),'Label denominator')
    require(set(m['by_name'])==set(PANEL),'Wrong names')
    for row in m['by_name'].values():
        counts(row,40)
        require(row['tp']+row['fn']==sum(v[2:]),'Reference drift')
    for field in ('tp','tn','fp','fn'):
        require(sum(r[field] for r in m['by_name'].values())==t['native'][field],'Name totals')
    require(len(m['individual'])==3,'Readers missing')
    for r in m['individual']:
        counts(r['activation'],40)
        counts(r['native'],200)
        require((r['activation']['tp']+r['activation']['fn'])*5==
                r['native']['tp']+r['native']['fn'],'Inconsistent reader')
    require(sum(r['activation']['tp']+r['activation']['fn'] for r in m['individual'])==
            sum(i*n for i,n in enumerate(v)),'Reader totals')
    contrast(m['primary'],t['activation'],t['native'])
    require(m['superiority'] is superiority(m['primary']),'Unsupported claim')
    require(all(m['changes'][k]==0 for k in ('protected_score','protected_explanation','protected_decision'))
            and 1<=m['distinct_scores']<=40,'Conformance claims')


def language(integrity,private):
    a=read(OUT/'language.json')
    c=a['counts']
    require(read(lang.PLAN_TEXT)==lang.spec() and a['plan']==sha(lang.PLAN_TEXT) and
            a['parameters']==integrity['verified_parameters'] and a['inference']==integrity['predictions'],
            'Language audit provenance')
    require(c['groups']==40 and c['generated']==200 and c['comparisons']==160 and
            0<=c['complete']<=40 and 160<=c['steps']<=160*lang.LIMIT,'Explanation counts')
    if private:
        require(sha(lang.OUTPUT)==a['explanations'],'Text drift')
        rows=[json.loads(s) for s in lang.OUTPUT.read_text().splitlines()]
        require([r['case'] for r in rows]==[x['case'] for x in cohort()],'Wrong cases')
        require(sum(r['stop'] is not None and bool(r['answer'].strip()) for r in rows)==c['complete']
                and sum(r['steps'] for r in rows)*4==c['steps'] and
                all(r['stop'] is not None or r['steps']==lang.LIMIT for r in rows),'Termination')

def formats(m,integrity,private):
    a=read(OUT/'format-integrity.json')
    s=read(OUT/'format.json')
    require(control.spec()==read(control.FREEZE) and a['plan']==sha(control.FREEZE) and
            a['matches']==240 and a['parameters']==integrity['verified_parameters'],'Control provenance')
    require(set(s['by_name'])==set(control.EXTRA),'Wrong supplementary panel')
    for row in s['by_name'].values():
        counts(row,40)
    for key in ('corrected','full_names'):
        item=s[key]
        counts(item['native'],200)
        contrast(item['paired'],m['results']['activation'],item['native'])
        require(0<=item['changed']<=40,'Format change count')
        for field in ('tp','tn','fp','fn'):
            if key=='corrected':
                expected=sum(m['by_name'][n][field] for n in PANEL[:-1])+s['by_name']['Wang'][field]
            else:
                expected=sum(s['by_name'][n][field] for n in control.NAMES)
            require(expected==item['native'][field],'Native format counts')
    delta=abs(s['by_name']['Wang']['correct']-m['by_name']['Wang.']['correct'])
    require(delta<=s['punctuation_flips']<=40 and (s['punctuation_flips']-delta)%2==0,'Flip count')
    if private:
        require(control.summary()==s,'Format replay')


def verify(private=False):
    p=validate_plan()
    require(p['reference']=='three_blinded_AI_readers' and len(p['readers'])==3,'Provenance')
    integrity=verify_run()
    m=read(METRICS)
    require(m['provenance']==dict(script=sha(HOME/'compare.py'),integrity=sha(OUT/'integrity.json')),
            'Analysis hash')
    primary(m)
    language(integrity,private)
    formats(m,integrity,private)
    if private:
        from cohort import select
        require(compute()==m and select()==cohort(),'Private replay')
        print('Sampling, AI references, claims and traces reproduced from local records.')
    print('Activation-only primary comparison, name controls and explanation audit verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--private',action='store_true')
    verify(parser.parse_args().private)
