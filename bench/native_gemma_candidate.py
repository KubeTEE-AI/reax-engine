"""Run the actual native backend sequentially (c1), writing bench.agreement records."""
import argparse
import json
from pathlib import Path
import time
from bench import sets
from engine import registry


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family',choices=['sieve','onejev'],required=True)
    ap.add_argument('--model-dir',required=True)
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args()
    model_id={'sieve':'sieve-31b-v3','onejev':'onejev1.6g-31b'}[a.family]
    be=registry.build(model_id,a.model_dir,device=a.device,dtype='bfloat16')
    ok=refused=0;start=time.perf_counter()
    try:
        with open(a.out,'w') as output:
            for item in sets.load('p300',a.data_dir):
                t=time.perf_counter()
                try:
                    enc=be.encode_rows(item.state,{item.qid:item.question})[item.qid]
                except (ValueError,TypeError,KeyError) as exc:
                    record={'key':item.key,'http':422,'ms':0,'answer':None,'error':str(exc)};refused+=1
                else:
                    probs=be.run([enc])[0]
                    record={'key':item.key,'http':200,'ms':(time.perf_counter()-t)*1000,
                            'answer':be.answer(item.question,probs),'error':None};ok+=1
                output.write(json.dumps(record)+'\n');output.flush()
    finally:
        be.close()
    report={'family':a.family,'concurrency':1,'answered':ok,'refused':refused,'seconds':time.perf_counter()-start}
    Path(a.out+'.info.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    main()
