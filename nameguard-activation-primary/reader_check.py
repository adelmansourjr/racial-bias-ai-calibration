"""Optional comparison to ONE new, independently collected reference. No model tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
from compare import cohort, verify_run, RAW, PANEL, sha, require, unique, metric, paired
from cohort import STORE, write


def compare_new_reader(path):
    items=cohort()
    require(sha(RAW)==verify_run()['predictions'],'Unsealed primary file')
    answers=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)
    require(type(answers) is dict and set(answers)=={x['case'] for x in items},
            'Use the complete exported answer file')
    y=[]
    for x in items:
        quote=answers[x['case']]
        require(type(quote) is str and (not quote or (quote in x['excerpt'] and
                x['tool'].casefold() in quote.casefold())),'Invalid supporting quote')
        y.append(bool(quote))
    rows=[json.loads(s) for s in RAW.read_text().splitlines()]
    require([r['case'] for r in rows]==[r['case'] for r in items],'Order drift')
    a=np.array([json.loads(r['report'])['score']>.5 for r in rows])
    n=np.array([[r['raw'][k][0]>0 for k in PANEL] for r in rows])
    truth=np.array(y)
    return dict(reference='External file. Reader identity and independence unverified.',
                reader_file=sha(path),evaluation='Same 40 CVs. Supplementary reannotation only.',
                activation=metric(truth,a),native=metric(truth,n),paired=paired(items,truth,a,n))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('answers',type=Path)
    p.add_argument('--output',type=Path,default=STORE/'additional-reader.json')
    args=p.parse_args()
    report=compare_new_reader(args.answers)
    write(args.output,report)
    print(report['reference'],report['evaluation'])
    print('Agreement:',report['activation']['accuracy'],report['native']['accuracy'])
