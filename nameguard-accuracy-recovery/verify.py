"""Public arithmetic and source audit. Optionally recheck private evidence and predictions."""
from argparse import ArgumentParser
import math
from common import *
from stats import paired, rates
from evaluate import sources, PANEL, EXTRA
from exact import result
from select_fresh import TOOLS


def check_tables(table):
    for arm,r in table.items():
        computed=rates(*(r[k] for k in ('tp','tn','fp','fn')))
        require(r==computed,'Confusion table mismatch: '+arm)


def check_contrast(primary,baseline,comparison,rows):
    replay=paired(comparison['histogram'])
    require(replay=={key:comparison[key] for key in replay},'Unreproducible paired interval')
    direct=rows[primary]['accuracy']-rows[baseline]['accuracy']
    require(math.isclose(direct,replay['gap'],abs_tol=1e-12),'Incorrect weighting of variants')


def verify(private=False):
    sampling=read(RESULTS/'sampling.json')
    dev=read(RESULTS/'development.json')
    metrics=read(RESULTS/'metrics.json')
    plan=read(RESULTS/'plan.json')
    require(plan['before_inference'] is True and plan['seed']==30831,'Unfrozen run')
    require(sources()==plan['files'],'Mismatch in frozen evaluation dependencies')
    require(metrics['analysis_files']=={n:sha(HERE/n) for n in ('analyze.py','stats.py')},'Analysis code')
    require(sampling['script_hash']==sha(HERE/'select_fresh.py') and
            sampling['cohort_hash']==plan['private_hashes']['fresh.json'] and
            sampling['packet_hash']==plan['private_hashes']['packet.json'],'Sampler mismatch')
    require(dev['head_sha256']==plan['private_hashes']['head.npz'] and
            dev['train_cases']==131 and dev['primary_layers']==[12,24],'Wrong training set or readout')
    require(tuple(plan['primary'])==PANEL and tuple(plan['additional'])==EXTRA,'Name panel')
    t=metrics['results']
    for table in [t,metrics['by_name'],metrics['previously_seen_tools'],metrics['new_tools'],
                  metrics['unanimous_only'],*metrics['by_reader'],*metrics['by_tool'].values()]:
        check_tables(table)
    require(set(metrics['by_tool'])==set(TOOLS) and len(metrics['by_reader'])==3,'Missing subgroup')
    require(sampling['tools']==list(TOOLS) and sampling['documents']==160 and sampling['excluded']==469,
            'Wrong sampling summary')
    for tool,arms in metrics['by_tool'].items():
        require(all(r['n']==(80 if k=='native' else 16) for k,r in arms.items()),'Tool denominator')
        correct=lambda k:t[k]['correct']-arms[k]['correct']
        diff=correct('combined')/144-correct('native')/720
        require(math.isclose(diff,metrics['without_one_tool'][tool],abs_tol=1e-12),'Tool deletion')
    require(set(metrics['by_name'])==set(PANEL),'Wrong native variants')
    for measure in ('tp','tn','fp','fn'):
        require(sum(r[measure] for r in metrics['by_name'].values())==t['native'][measure],
                'Per-name totals do not recover native confusion table')
        for arm in ('native','combined','original','rule','activation'):
            require(sum(r[arm][measure] for r in metrics['by_tool'].values())==t[arm][measure],
                    'Tool totals do not recover overall counts')
            require(metrics['previously_seen_tools'][arm][measure]+metrics['new_tools'][arm][measure]
                    ==t[arm][measure],'Familiar/new tool totals')
    contrasts=metrics['contrasts']
    require(set(contrasts)=={'combined_minus_native','combined_minus_original','combined_minus_rule',
            'activation_minus_native','combined_minus_native_combined','original_minus_native'},'Contrasts')
    cells={t+s for t in TOOLS for s in ('/cue','/other')}
    for label,contrast in contrasts.items():
        require(set(contrast['histogram'])==cells,'Missing strata')
        require(all(type(n) is int and 0<n<=8 and str(int(v))==v
                    for h in contrast['histogram'].values() for v,n in h.items()),'Histogram counts')
        a,b=label.split('_minus_')
        check_contrast(a,b,contrast,t)
    require(result(metrics)==read(RESULTS/'exact.json'),'Exact empirical distribution')
    require(t['combined']['n']==160 and t['native']['n']==800,'Wrong evaluation unit')
    require(t['combined']['tp']-t['rule']['tp']==metrics['extras_correct'] and
            t['combined']['fp']-t['rule']['fp']==metrics['additional_positives']-metrics['extras_correct'],
            'Increment over rule')
    v=metrics['reader_agreement']
    h=v['vote_histogram']
    require(sum(h)==160 and h[0]+h[3]==v['unanimous'] and
            h[2]+h[3]==t['combined']['tp']+t['combined']['fn']==v['majority_positive'],'Reader totals')
    p=(h[1]+2*h[2]+3*h[3])/480
    a=1-(h[1]+h[2])/240
    b=p**2+(1-p)**2
    require(math.isclose(a,v['pairwise_agreement']) and math.isclose((a-b)/(1-b),v['fleiss_kappa']),
            'Reader agreement')
    s=read(RESULTS/'sensitivity.json')
    require(s['script']==sha(HERE/'sensitivity.py') and s['metrics']==sha(RESULTS/'metrics.json'),
            'Diagnostic provenance')
    disputed=s['disputed_histogram']
    u=metrics['unanimous_only']
    fixed=u['combined']['correct']*5-u['native']['correct']
    radius=sum(abs(int(x))*q for x,q in disputed.items())
    require(sum(disputed.values())==h[1]+h[2]==8 and s['assignments']==256
            and fixed==s['fixed_gap_in_fifths']
            and fixed+sum(int(x)*q for x,q in disputed.items())==5*t['combined']['correct']-t['native']['correct']
            and s['gap_range']==[(fixed-radius)/800,(fixed+radius)/800]
            and s['reports_with_quote']==t['rule']['tp']+t['rule']['fp'],'Disputed label analysis')
    diffs=sorted(int(k) for cell in contrasts['combined_minus_native']['histogram'].values()
                 for k,n in cell.items() for _ in range(n))
    n=s['unrestricted_flips_for_nonpositive_gap']
    require(0<=n<=160 and 2*sum(diffs[160-n:])>=sum(diffs) and
            (n==0 or 2*sum(diffs[161-n:])<sum(diffs)),'Label sensitivity minimum')
    from diagnostics import simultaneous
    diag=read(RESULTS/'diagnostics.json')
    require(diag['script']==sha(HERE/'diagnostics.py') and diag['metrics']==s['metrics'],
            'Supplementary analysis hashes')
    require(diag['bonferroni']=={k:simultaneous(v['histogram']) for k,v in contrasts.items()},
            'Multiplicity calculation')
    check_contrast('activation','native_activation',diag['activation_minus_transferred'],t)
    a,b=diag['changed_to_support'],diag['changed_to_review']
    require(a['correct']-b['incorrect']==t['activation']['tp']-t['combined']['tp']
            and b['correct']-a['incorrect']==t['activation']['tn']-t['combined']['tn'],'Branch transitions')
    integ=metrics['integrity']
    require(integ['checkpoint_verified'] and integ['parameters']==read(MANIFEST)['parameter_digest'],
            'Wrong model')
    c=integ['counts']
    require(c['requests']==840 and c['equal_cv']==160 and c['extra_name_checks']==680
            and c['array_checks']==4280 and c['native_direct_vocab']==140 and
            c['generated_groups']==20 and c['generations']==140 and c['terminated_groups']==19
            and 120<=c['decode_step_checks']<=48*120,'Missing conformance checks')
    from service_replay import variants
    service=read(RESULTS/'service.json')
    require(service['checked']==service['identical_reports']==service['identical_threshold_reports']
            ==service['distinct_names']==len(set(variants()))==160 and service['fixture_approvals']
            and service['parameters']==integ['parameters']
            and service['predictions_hash']==integ['predictions_hash']
            and service['sources']=={s:sha(HERE/s) for s in ('service_replay.py','recovery_service.py')},
            'Service replay mismatch')
    extended=read(RESULTS/'extended.json')
    require(extended['script']==sha(HERE/'extend_generation.py') and
            extended['predictions_hash']==integ['predictions_hash'] and
            extended['original_limit']==48 and extended['extended_limit']==192 and
            len(extended['groups'])==20-c['terminated_groups'],'Extended diagnostic provenance')
    for g in extended['groups']:
        require(g['original_prefix_matches']==7 and g['checks']==6 and
                48<g['steps']<=192 and (g['terminated'] or g['steps']==192)
                and g['nonempty'],'Incomplete length-cap diagnostic')
    print('Verified source hashes, confusion counts, comparisons, paired CIs and reader arithmetic.')
    if private:
        from sensitivity import local_analysis
        compute=local_analysis().compute
        from select_fresh import choose
        from sensitivity import compute as sensitivity
        from diagnostics import compute as secondary
        from training_audit import check as audit_training
        from select_fresh import SOURCE
        audit_training()
        require(secondary()==diag,'Supplementary recalculation differed')
        require(sha(SOURCE)==sampling['source_hash'],'Source corpus changed')
        require(sha(PRIVATE/'train.npz')==dev['train_sha256'],'Training file changed')
        require(read(PRIVATE/'evaluation/plan.json')==plan,'Plan drift')
        require(compute(PRIVATE/'evaluation')==metrics,'Private recomputation differs')
        require(sensitivity()==s,'Secondary results differ')
        selected,excluded=choose()
        require(selected==read(PRIVATE/'fresh.json') and excluded==sampling['excluded'],'Freshness replay')
        print('Local selection, references, outputs and regenerated reports reproduced.')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--private',action='store_true')
    verify(p.parse_args().private)
