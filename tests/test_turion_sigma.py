"""Native Turion/Sigma semantics on CPU; no author imports, weights, network or GPU."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine import registry
from engine.backends import turion_sigma as N
from engine.backends.common import softmax_t
from bench import turion_sigma_reference as R
from tests.fake_tok import FakeTok


class CodeTok(FakeTok):
    """Bare and space-prefixed codes each one token, with distinct token ids."""
    def encode(self, text, add_special_tokens=False):
        if text.isupper() and text.isalpha() and len(text)<=2:
            return [1000000+sum((ord(c)-64)*27**i for i,c in enumerate(text[::-1]))]
        if text.startswith('Answer: ') and len(text[8:])<=2:
            return super().encode('Answer:') + self.encode(text[8:])
        return super().encode(text)


CHOICE = {'type':'choice','instructions':' Pick one. ','criteria':{'x':'first','y':'second'}}
NOUL = {'type':'noul','instructions':'Is it true?','criteria':{'true':'CUSTOM YES','false':'CUSTOM NO'}}
SCORE = {'type':'score','instructions':'Rate it.','criteria':['low','medium','high']}


@pytest.fixture(scope='module')
def real_tok():
    root=os.environ.get('NATIVE_TOKENIZER_DIR')
    if not root: pytest.skip('set NATIVE_TOKENIZER_DIR to the pinned tokenizer data')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(root,trust_remote_code=False)


@pytest.mark.parametrize('family',['turion','sigma'])
@pytest.mark.parametrize('state',[None,'',{'a':'Ä','n':1},'  raw state  '])
@pytest.mark.parametrize('questions',[{'c':CHOICE},{'n':NOUL},{'s':SCORE},{'c':CHOICE,'n':NOUL,'s':SCORE}])
def test_renderer_matches_independent_reference(family,state,questions):
    tok=CodeTok();engine=N.NativeEncoder(tok,family)
    codes,ids=R.codebook(tok,family)
    assert (engine.codes,engine.code_ids)==(codes,ids)
    ref=R.rendered(tok,family,state,questions,codes)
    actual=engine.encode_request(state,questions)
    for qid,e in actual.items():
        item=e.payload
        assert [item.ids]+([item.reverse_ids] if item.reverse_ids is not None else [])==ref[qid]
        assert e.n_tokens==sum(map(len,ref[qid]))


@pytest.mark.parametrize('family',['turion','sigma'])
def test_real_tokenizer_and_fixed_source_goldens(family,real_tok):
    fixture=json.loads((Path(__file__).parent/'fixtures/native_gemma_goldens.json').read_text())
    source=fixture[family]
    enc=N.NativeEncoder(real_tok,family)
    ref=R.codebook(real_tok,family)
    assert (enc.codes,enc.code_ids)==ref
    assert len(enc.codes)==len(set(enc.code_ids))==255
    e=enc.encode(source['state'],source['question'])
    assert real_tok.decode(e.payload.ids)==source['prompt']
    assert hashlib.sha256(json.dumps(e.payload.ids).encode()).hexdigest()==source['ids_sha256']
    assert enc.codes==source['codes'] and enc.code_ids==source['code_ids']
    assert e.payload.ids==R.rendered(real_tok,family,source['state'],{'q':source['question']},ref[0])['q'][0]


def test_turion_words_and_codebook_differs_from_sigma(real_tok):
    tur=N.NativeEncoder(real_tok,'turion');sig=N.NativeEncoder(real_tok,'sigma')
    assert not N.TURION_WORDS.intersection(tur.codes)
    assert 'AM' in sig.codes
    assert tur.code_ids[:26]!=sig.code_ids[:26]


def test_turion_request_count_controls_repetition_and_reversal():
    tok=CodeTok();enc=N.NativeEncoder(tok,'turion')
    one=enc.encode('S',CHOICE).payload
    assert tok.decode(one.ids).count('The same request again:')==1
    assert one.reverse_ids is not None
    two=enc.encode_request('S',{'c':CHOICE,'n':NOUL})
    for e in two.values():
        assert 'The same request again:' not in tok.decode(e.payload.ids)
        assert e.payload.reverse_ids is None
        assert '- Pick one.\n- Is it true?' in tok.decode(e.payload.ids)
    assert enc.encode('S',NOUL).payload.reverse_ids is None
    assert 'A) yes\nB) no' in tok.decode(enc.encode('S',NOUL).payload.ids)
    assert 'CUSTOM' not in tok.decode(enc.encode('S',NOUL).payload.ids)
    triple={**CHOICE,'criteria':{'a':'a','b':'b','c':'c'}}
    assert enc.encode('S',triple).payload.reverse_ids is None


def test_turion_character_boundary_is_on_user_message():
    tok=CodeTok();keys=['x','y'];vals=['first','second']
    base=N.turion_user('','q','choice',keys,vals,['A','B'],['q'],repeat=False)
    for total,expected in [(12000,True),(12001,False)]:
        # Empty state is '(empty)' (7 chars); choose a nonempty state of exact target length.
        state='s'*(total-len(base)+7)
        once=N.turion_user(state,'q','choice',keys,vals,['A','B'],['q'],repeat=False)
        assert len(once)==total
        full=N.turion_user(state,'q','choice',keys,vals,['A','B'],['q'])
        assert ('The same request again:' in full)==expected


def test_sigma_token_boundary_counts_shared_prefix_and_chat_head():
    tok=CodeTok()
    once,_=N.sigma_prefix(tok,'x',['q'],twice_max_tokens=0)
    for threshold,expected in [(len(once),True),(len(once)-1,False)]:
        result,_=N.sigma_prefix(tok,'x',['q'],twice_max_tokens=threshold)
        assert ('Read the questions and the state again.' in tok.decode(result))==expected
    # Large options must not disable a repeated short request block.
    enc=N.NativeEncoder(tok,'sigma')
    q={'type':'choice','instructions':'q','criteria':{'x':'v'*4000,'y':'w'*4000}}
    assert 'Read the questions and the state again.' in tok.decode(enc.encode('x',q).payload.ids)


def test_sigma_header_caps_without_truncating_actual_question():
    header=N.sigma_header(['x'*220]*81)
    assert '80. '+('x'*200)+'…' in header and '81.' not in header and '(and 1 more questions)' in header
    assert N.sigma_header(['first\nsecond\n\nthird'])=='Questions about this state:\n1. first\n   second\n\n   third'
    tok=CodeTok();enc=N.NativeEncoder(tok,'sigma')
    q={'type':'choice','instructions':'x'*17000,'criteria':{'a':None}}
    ids=enc.encode('s',q).payload.ids
    assert 'Question: '+q['instructions'] in tok.decode(ids)


@pytest.mark.parametrize('family',['turion','sigma'])
def test_limits_refuse_without_truncation(family):
    tok=CodeTok();enc=N.NativeEncoder(tok,family)
    n=max(len(enc.encode('s',CHOICE).payload.ids),len(enc.encode('s',CHOICE).payload.reverse_ids or []))
    N.NativeEncoder(tok,family,max_input_tokens=n).encode('s',CHOICE)
    with pytest.raises(ValueError,match='maximum context length'):
        N.NativeEncoder(tok,family,max_input_tokens=n-1).encode('s',CHOICE)
    with pytest.raises(ValueError,match='1 to 255'):
        enc.encode('s',{**CHOICE,'criteria':{str(i):None for i in range(256)}})
    with pytest.raises(ValueError): enc.encode('s',{**CHOICE,'criteria':{}})


def test_native_score_bridge_and_noul_order():
    for family in ['turion','sigma']:
        enc=N.NativeEncoder(CodeTok(),family)
        assert enc.options(SCORE)==['0','1','2']
        assert enc.options(NOUL)==['true','false']
        assert enc.answer(NOUL,[0.8,0.2])['noul']==0.8
        if family=='turion': assert enc.answer(SCORE,[0.2,0.3,0.5])['score']==1.3
    assert N.parse_question(NOUL,'turion')[3]==['yes','no']
    assert N.parse_question(NOUL,'sigma')[3]==['CUSTOM YES','CUSTOM NO']
    assert N.parse_question({**CHOICE,'criteria':{'x':None,'y':''}},'sigma')[3]==['x','y']


def test_turion_calibration_and_pinned_layout_validation(tmp_path):
    (tmp_path/'calibration.json').write_text(json.dumps({'temperatures':{'choice':2.5}}))
    e=N.NativeEncoder(CodeTok(),'turion',tmp_path).encode('s',CHOICE)
    assert e.payload.temperature==2.5
    (tmp_path/'prompt_config.json').write_text(json.dumps({'layout':'v1'}))
    with pytest.raises(ValueError,match='requires layout v2'): N.NativeEncoder(CodeTok(),'turion',tmp_path)
    (tmp_path/'merge.json').write_text(json.dumps({'decision_config':{'layout':'v5','bidirectional':True}}))
    with pytest.raises(ValueError,match='causal'): N.NativeEncoder(CodeTok(),'sigma',tmp_path)


def bare(family):
    backend=object.__new__(N.NativeGemmaBackend)
    backend.encoder=N.NativeEncoder(CodeTok(),family)
    backend.family=family;backend.name='turion-jev-31b' if family=='turion' else 'logits-sigma-1'
    return backend


def test_backend_averages_probabilities_after_inverse_order_not_logits():
    be=bare('turion');calls=[]
    vals=[[4.0,-1.0],[-2.0,1.0]]
    def logits(ids,code_ids): calls.append(ids);return vals[len(calls)-1]
    be.client=SimpleNamespace(option_values=logits)
    enc=be.encode('s',CHOICE);probs=be.run([enc])[0]
    t=N.TURION_TEMPERATURES['choice']
    expected=[(a+b)/2 for a,b in zip(softmax_t(vals[0],t),softmax_t(vals[1],t)[::-1])]
    assert probs==pytest.approx(expected) and len(calls)==2
    assert calls==[enc.payload.ids,enc.payload.reverse_ids]
    singleton=be.encode('s',{**CHOICE,'criteria':{'x':'only'}})
    assert be.run([singleton])==[[1.0]] and singleton.n_tokens==0 and len(calls)==2


def test_sigma_backend_reads_once_without_order_averaging():
    be=bare('sigma');calls=[]
    be.client=SimpleNamespace(option_values=lambda ids,codes:calls.append(ids) or [1.,2.])
    assert be.run([be.encode('s',CHOICE)])[0]==pytest.approx(softmax_t([1.,2.],1.))
    assert len(calls)==1


@pytest.mark.parametrize('family',['turion','sigma'])
def test_registry_presets_and_capacity(family,real_tok):
    model='turion-jev-31b' if family=='turion' else 'logits-sigma-1'
    spec=registry.get(model)
    assert registry.get(N.TURION_ID if family=='turion' else N.SIGMA_ID) is spec
    assert len(spec.revision)==40 and 'pending' in spec.notes
    be=registry.build(model,'unused',base_url='http://127.0.0.1:9',tokenizer=real_tok)
    assert be.preset.name=='bf16' and be.max_batch_tokens==0 and be.max_input_tokens==65536
    di=N.native_preset(family,'di-fp8')
    assert '--kv-cache-dtype' in di.args if family=='sigma' else '--quantization' in di.args
    assert '--quantization' not in di.args if family=='sigma' else '--kv-cache-dtype' not in di.args
    if family=='sigma':
        assert di.args[di.args.index('--max-model-len')+1]=='131073'
        with pytest.raises(ValueError,match='capacity'):
            registry.build(model,'unused',base_url='http://127.0.0.1:9',tokenizer=real_tok,max_input_tokens=131072)
    be.close()


def test_server_preserves_request_context_and_concurrent_request_isolation():
    from tests.test_serve_backends import make_app,call
    be=bare('turion');captured=[]
    def run(batch):
        result=[]
        for group in batch:
            assert isinstance(group.payload,dict)
            captured.extend(CodeTok().decode(e.payload.ids) for e in group.payload.values())
            result.append({qid:[1/e.n_options]*e.n_options for qid,e in group.payload.items()})
        return result
    be.run=run
    async def go():
        app=make_app(be)
        rs=await asyncio.gather(call(app,'/v1/systemone',{'state':'STATE1','questions':{'c':CHOICE,'n':NOUL}}),
                                call(app,'/v1/systemone',{'state':'STATE2','questions':{'c':CHOICE}}))
        assert [x[0] for x in rs]==[200,200]
        assert rs[0][1]['answers']['n']['noul']==0.5
    asyncio.run(go())
    assert len(captured)==3
    for text in captured:
        if 'STATE1' in text:
            assert '- Pick one.\n- Is it true?' in text and 'The same request again:' not in text
        else:
            assert 'STATE2' in text and '- Is it true?' not in text and 'The same request again:' in text


def test_tiny_checkpoint_readout_fp32_head_scaling_softcap_and_final_position(tmp_path):
    torch = pytest.importorskip("torch")  # integration: the CI venv (no torch) skips, as the other torch tests do
    from safetensors.torch import save_file,load_file
    torch.set_num_threads(1)
    # 7-token vocab, 4 hidden units; synthetic weights authored here, saved/reloaded.
    weight=torch.tensor([[i/3,-i/4,i/5,1.] for i in range(7)],dtype=torch.bfloat16)
    save_file({'lm_head.weight':weight},str(tmp_path/'tiny.safetensors'))
    head=load_file(str(tmp_path/'tiny.safetensors'))['lm_head.weight']
    class Decoder(torch.nn.Module):
        def forward(self,input_ids,attention_mask=None,use_cache=False):
            # Distinct causal accumulated state at every position makes a wrong-position read observable.
            hidden=torch.nn.functional.one_hot(input_ids%4,4).to(torch.bfloat16).cumsum(1)
            return SimpleNamespace(last_hidden_state=hidden)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.head=torch.nn.Embedding.from_pretrained(head)
            self.config=SimpleNamespace(text_config=SimpleNamespace(logit_scale=1.7,final_logit_softcapping=3.))
            self.decoder=Decoder()
        def get_decoder(self): return self.decoder
        def get_output_embeddings(self): return self.head
    model=Tiny();x=torch.tensor([[0,1,1,3]]);code_ids=[1,5,6]
    actual=R.frozen_code_logits(model,x,code_ids)
    h=torch.tensor([1.,2.,0.,1.])
    raw=head[code_ids].float()@h*1.7
    expected=3*torch.tanh(raw/3)
    assert actual.dtype==torch.float32 and torch.equal(actual,expected)
    assert softmax_t(actual.tolist(),N.TURION_TEMPERATURES['choice'])==pytest.approx(torch.softmax(expected.double()/N.TURION_TEMPERATURES['choice'],0).tolist())


def test_tiny_official_gemma4_checkpoint_can_run_both_reference_readouts(tmp_path):
    torch = pytest.importorskip("torch")  # integration: the CI venv (no torch) skips
    from transformers import Gemma4TextConfig,Gemma4ForCausalLM
    torch.set_num_threads(1)
    cfg=Gemma4TextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,head_dim=8,global_head_dim=8,
                         num_global_key_value_heads=2,layer_types=['sliding_attention','full_attention'],
                         hidden_size_per_layer_input=0,vocab_size_per_layer_input=64,
                         max_position_embeddings=64,sliding_window=16,attention_k_eq_v=True,
                         final_logit_softcapping=3.0,tie_word_embeddings=True,
                         rope_parameters={'full_attention':{'rope_type':'default','rope_theta':10000.0},
                                          'sliding_attention':{'rope_type':'default','rope_theta':10000.0}})
    cfg._attn_implementation='eager'
    torch.manual_seed(42)
    initial=Gemma4ForCausalLM(cfg).eval()
    initial.save_pretrained(tmp_path)
    model=Gemma4ForCausalLM.from_pretrained(tmp_path,attn_implementation='eager').eval()
    ids=torch.tensor([[2,3,4,5]])
    with torch.inference_mode():
        full=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1,[7,11,17]]
        a=R.frozen_code_logits(model,ids,[7,11,17],family='turion')
        b=R.frozen_code_logits(model,ids,[7,11,17],family='sigma')
        assert torch.allclose(a,full.float(),atol=1e-6) and torch.equal(b,full.float())
        # Last-position causal readout: changing a future token cannot affect earlier hidden states.
        x=torch.tensor([[2,3,4,5]])
        y=torch.tensor([[2,3,4,9]])
        before=model.get_decoder()(input_ids=x,use_cache=False).last_hidden_state[:,:-1]
        after=model.get_decoder()(input_ids=y,use_cache=False).last_hidden_state[:,:-1]
        assert torch.equal(before,after)


def test_turion_singleton_skips_context_cap_as_author_does():
    enc=N.NativeEncoder(CodeTok(),'turion',max_input_tokens=1)
    item=enc.encode('s'*10000,{**CHOICE,'criteria':{'only':'one'}})
    assert item.n_tokens==0 and item.payload.ids==[] and item.payload.deterministic


@pytest.mark.parametrize('values',[{'token_id:1':0.0},{'token_id:1':float('nan'),'token_id:2':0.0}])
def test_native_vllm_client_refuses_missing_or_nonfinite_logits(values):
    client=N.NativeClient('http://127.0.0.1:9')
    client._post=lambda path,body:{'choices':[{'logprobs':{'top_logprobs':[values]}}]}
    with pytest.raises(RuntimeError):client.option_values([2,3],[1,2])


def test_native_vllm_client_preserves_processed_values_and_request_options():
    client=N.NativeClient('http://127.0.0.1:9',completion_temperature=1.0)
    sent=[]
    client._post=lambda path,body:sent.append(body) or {'choices':[{'logprobs':{'top_logprobs':[{'token_id:1':1.,'token_id:2':2.}]}}]}
    assert client.option_values([5,6],[1,2])==[1.,2.]
    assert sent[0]['prompt']==[5,6] and sent[0]['allowed_token_ids']==[1,2]
    assert sent[0]['temperature']==1.0 and sent[0]['max_tokens']==1 and sent[0]['top_p']==1.0
    assert sent[0]['top_k']==0 and sent[0]['min_p']==0.0


@pytest.mark.parametrize('family',['turion','sigma'])
def test_native_request_batches_questions_and_warms_according_to_author(family):
    from engine.backends.base import Encoded
    be=bare(family);calls=[]
    class Client:
        def warm_prefix(self,ids): calls.append(('warm',len(ids)))
        def option_values(self,ids,code_ids): calls.append(('single',len(ids)));return list(range(len(code_ids)))
        def option_values_batch(self,items):
            calls.append(('batch',len(items)))
            return [list(range(len(item.code_ids))) for item in items]
    be.client=Client()
    encs=be.encode_rows('shared state '*100,{'c':CHOICE,'n':NOUL,'s':SCORE})
    plan=be.encode_request('shared state '*100,{'c':CHOICE,'n':NOUL,'s':SCORE})  # the unified hook: ONE item, the whole request
    assert len(plan.items)==1 and list(plan.items[0].payload)==list(encs) and plan.items[0].n_tokens==sum(e.n_tokens for e in encs.values())
    result=be.run([Encoded(encs,sum(e.n_tokens for e in encs.values()),0)])[0]
    assert plan.combine([result])==result
    assert set(result)==set(encs)
    assert all(sum(p)==pytest.approx(1) for p in result.values())
    if family=='turion':
        assert calls[0][0]=='warm' and calls[0][1]>=512 and calls[1]==('batch',3)
    else:
        assert calls[0][0]=='single' and calls[1]==('batch',2)
    assert len(calls)==2


def test_batch_client_restores_prompt_order_and_restricts_each_question():
    client=N.NativeClient('http://127.0.0.1:9');sent=[]
    def post(path,body):
        sent.append(body)
        return {'choices':[{'index':1,'logprobs':{'top_logprobs':[{'token_id:1':4.,'token_id:2':5.,'token_id:3':6.}]}},
                           {'index':0,'logprobs':{'top_logprobs':[{'token_id:1':1.,'token_id:2':2.,'token_id:3':3.}]}}]}
    client._post=post
    items=[N.NativeItem([10,11],[1,2],1.),N.NativeItem([20,21],[1,2,3],2.)]
    assert client.option_values_batch(items)==[[1.,2.],[4.,5.,6.]]
    assert sent[0]['prompt']==[[10,11],[20,21]] and sent[0]['allowed_token_ids']==[1,2,3]
    # A wider allowed-token mask's normalization cancels even with per-question T.
    for values,t in [([1.,2.],1.18),([4.,5.,6.],2.)]:
        assert softmax_t(values,t)==pytest.approx(softmax_t([v-20. for v in values],t))


def test_batch_client_refuses_incomplete_output_indices():
    client=N.NativeClient('http://127.0.0.1:9')
    client._post=lambda path,body:{'choices':[{'index':0,'logprobs':{'top_logprobs':[{'token_id:1':1.}]}}]}
    with pytest.raises(RuntimeError,match='indices'):
        client.option_values_batch([N.NativeItem([2],[1],1.),N.NativeItem([3],[1],1.)])


def test_native_backend_http_batch_readout_end_to_end():
    """Actual HTTP token-list batching through the shared scheduler and two answer routes."""
    import threading
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from tests.test_serve_backends import make_app,call
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append(body)
            prompts=body['prompt'] if isinstance(body['prompt'][0],list) else [body['prompt']]
            choices=[{'index':i,'logprobs':{'top_logprobs':[{f'token_id:{t}':float(-j) for j,t in enumerate(body['allowed_token_ids'])}]}}
                     for i,_ in enumerate(prompts)]
            raw=json.dumps({'choices':choices}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    be=bare('sigma');be.client=N.NativeClient(f'http://127.0.0.1:{server.server_port}')
    try:
        async def go():
            app=make_app(be)
            code,out=await call(app,'/v1/systemone',{'state':'short','questions':{'c':CHOICE,'s':SCORE}})
            assert code==200 and out['answers']['c']['choice']=='x'
            assert set(out['answers']['s']['probabilities'])=={'0','1','2'}
            code,out=await call(app,'/internal/v1/decide',{'state':'short','questions':{'s':SCORE}})
            assert code==200 and out['answers']['s']['type']=='score' and 0<out['answers']['s']['score']<2
        asyncio.run(go())
        assert len(seen)==2 and isinstance(seen[0]['prompt'][0],list) and isinstance(seen[1]['prompt'][0],int)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_default_preset_is_bf16_and_di_fp8_is_opt_in_only():
    """GPU parity 21 Nov: bf16 PASS for both; Turion's di-fp8 (FP8 weights) FAILED, so it must never be the default."""
    from engine import registry
    for fam, rid in (('turion', 'turion-jev-31b'), ('sigma', 'logits-sigma-1')):
        assert N.native_preset(fam).name == 'bf16'
        assert '--quantization' not in N.native_preset(fam).args and 'fp8' not in ' '.join(N.native_preset(fam).args)
        assert 'preset' not in (registry.get(rid).production_opts or {})
    assert ('--quantization', 'fp8') == tuple(N.native_preset('turion', 'di-fp8').args[-2:])
