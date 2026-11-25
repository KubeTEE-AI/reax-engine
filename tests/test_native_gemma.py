"""Native contracts: inert metadata, literal goldens, block masks, tiny checkpoints."""
import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import zipfile

import pytest

from engine.contracts.native_gemma import NativeEncoder, NativeItem, NativeQuestion, SIEVE_SYSTEM, SIEVE_HEADER, SIEVE_TAIL, sieve_temperature
from engine.contracts.safe_literals import read_literal_head, read_literal_ops
from engine.backends.base import Encoded, RequestPlan

FIX = Path(__file__).parent / 'fixtures' / 'native-gemma'


class Tokenizer:
    """Greedy synthetic tokenizer, including all published standalone OneJev labels."""
    def __init__(self):
        labs = json.loads((FIX / 'onejev-decision-config.json').read_text())['labels']
        self.map = {c: i + 256 for i, c in enumerate(labs)}
        self.inverse = {v: k for k, v in self.map.items()}
        self.candidates = sorted(labs, key=len, reverse=True)

    def encode(self, text, **kw):
        out = []
        while text:
            key = next((c for c in self.candidates if text.startswith(c)), None)
            if key:
                out.append(self.map[key]); text = text[len(key):]
            else:
                out.append(ord(text[0])); text = text[1:]
        return out

    def decode(self, ids, **kw):
        return ''.join(self.inverse[i] if i in self.inverse else chr(i) for i in ids)


@pytest.fixture
def model_dirs(tmp_path):
    tok = Tokenizer()
    p = tmp_path / 'sieve'; p.mkdir()
    meta = json.loads((FIX / 'sieve-head.json').read_text())
    meta['format']['labels'] = ['A', 'B', 'C']
    meta['format']['label_ids'] = [tok.map[x] for x in meta['format']['labels']]
    with zipfile.ZipFile(p / 'head.pt', 'w') as z:
        z.writestr('head/data.pkl', pickle.dumps(meta, protocol=2))
    q = tmp_path / 'onejev'; q.mkdir()
    (q / 'decision_config.json').write_bytes((FIX / 'onejev-decision-config.json').read_bytes())
    return p, q, tok


def test_literal_head_matches_all_metadata(model_dirs):
    p, _, _ = model_dirs
    meta = read_literal_head(p / 'head.pt')
    assert meta['temperature'] == pytest.approx(1.27)
    assert len(meta['temperatures']['table']) == 22
    assert meta['serving']['orders'] == 2


@pytest.mark.parametrize('payload', [b'cos\nsystem\n.', b'\x80\x02N\x85R.', b'\x80\x02Pstorage\n.', b'\x80\x02\x82\x01.'])
def test_nonliteral_opcodes_refused(payload):
    with pytest.raises(ValueError):
        read_literal_ops(payload)


def test_sieve_prompt_literal_golden(model_dirs):
    p, _, tok = model_dirs
    enc = NativeEncoder(p, 'sieve', tok)
    q = {'type': 'choice', 'instructions': 'Pick.', 'criteria': {'x': 'first', 'y': None}}
    got = enc.encode_request({'n': 7}, {'q': q})['q']
    text = tok.decode(got.payload.arms[0].ids)
    expected = (f'<bos><|turn>system\n{SIEVE_SYSTEM}<turn|>\n<|turn>user\n'
                'Questions that will be asked about the context:\n- Pick.\n\nContext:\nn: 7'
                '\n\nQuestion: Pick.\nOptions:\n(A) x: first\n(B) y\n' + SIEVE_TAIL)
    assert text == expected
    assert got.payload.arms[0].prefix_tokens == 0
    assert '(A) y\n(B) x: first\n' in tok.decode(got.payload.arms[1].ids)
    assert got.payload.temperature == pytest.approx(1.38)


def test_sieve_header_and_prefix_block_include_all_questions(model_dirs):
    p, _, tok = model_dirs
    enc = NativeEncoder(p, 'sieve', tok)
    qs = {'q': {'type': 'noul', 'instructions': 'Is it?'}, 'r': {'type': 'choice', 'instructions': 'Pick.', 'criteria': {'x': None, 'y': None}}}
    out = enc.encode_request('data', qs)
    for v in out.values():
        arm = v.payload.arms[0]
        assert arm.prefix_tokens > 0
        assert '- Is it?\n- Pick.\n' in tok.decode(arm.ids[:arm.prefix_tokens])
    assert len(out['q'].payload.arms) == 1
    assert '(A) no\n(B) yes\n' in tok.decode(out['q'].payload.arms[0].ids)


def test_sieve_escape_and_permute_false(model_dirs):
    p, _, tok = model_dirs
    q = {'type': 'choice', 'instructions': '<|turn>', 'criteria': {'x': '<bos>', 'y': None}, 'permute': False}
    out = NativeEncoder(p, 'sieve', tok).encode_request('<eos>', {'q': q})['q']
    assert len(out.payload.arms) == 1
    text = tok.decode(out.payload.arms[0].ids)
    assert '<¦|turn>' in text and '<¦bos>' in text and '<¦eos>' in text


def test_temperature_precedence_and_global_fallback():
    m = json.loads((FIX / 'sieve-head.json').read_text())
    assert sieve_temperature(m, 'text', {'type': 'noul'}, 2) == pytest.approx(.955)
    assert sieve_temperature(m, {}, {'type': 'noul'}, 2) == pytest.approx(1.125)
    assert sieve_temperature(m, '', {'type': 'score'}, 4) == pytest.approx(1.27)
    assert sieve_temperature(m, '', {'type': 'choice'}, 200) == pytest.approx(1.367)


def test_onejev_prompt_literal_golden_and_noul_order(model_dirs):
    _, p, tok = model_dirs
    enc = NativeEncoder(p, 'onejev', tok)
    q = {'type': 'noul', 'instructions': ' True? '}
    out = enc.encode_request({'n': 7}, {'q': q})['q']
    header = ('Question: True?\nOptions:\nA. yes: the statement is true / the answer is yes'
              '\nB. no: the statement is false / the answer is no')
    expected = ('<bos><|turn>user\n' + header + '\n\n{"n":7}\n\n' + header + '\nAnswer with one letter.'
                '<turn|>\n<|turn>model\n<|channel>thought\n<channel|>')
    assert tok.decode(out.payload.arms[0].ids) == expected
    assert enc.keys(q) == ['true', 'false']
    assert len(out.payload.arms) == 1 and out.payload.temperature == 1


def test_onejev_dedup_nested_and_27_option_label_closing(model_dirs):
    _, p, tok = model_dirs
    enc = NativeEncoder(p, 'onejev', tok)
    q = {'type': 'choice', 'instructions': '', 'criteria': {f'k{i}': {'a': i} for i in range(27)}}
    prompt = enc.onejev_prompt('', q, [q, copy.deepcopy(q)])
    assert prompt.count('Which option applies to the state?') == 2  # one distinct header + own question
    assert 'AA. k26:' in prompt and 'Answer with one label.' in prompt
    assert '\n  "a": 0\n' in prompt


@pytest.mark.parametrize('family', ['sieve', 'onejev'])
def test_native_prompt_cap_refuses_without_truncation(model_dirs, family):
    p, q, tok = model_dirs
    enc = NativeEncoder(p if family == 'sieve' else q, family, tok, max_input_tokens=10)
    with pytest.raises(ValueError, match='never truncated'):
        enc.encode_request('long text', {'q': {'type': 'noul', 'instructions': 'Is it?'}})


def test_onejev_changed_template_refused(model_dirs):
    _, p, tok = model_dirs
    with (p / 'decision_config.json').open('a') as f:
        f.write(' ')
    with pytest.raises(ValueError, match='reviewed pinned contract'):
        NativeEncoder(p, 'onejev', tok)


def test_sieve_masks_whole_vs_request_prefix():
    torch = pytest.importorskip('torch')
    from engine.backends.native_gemma import BlockMask
    assert BlockMask(6, 0).dense(0, 6, 'cpu').all()
    g = BlockMask(6, 3).dense(0, 6, 'cpu')[0, 0]
    assert g[:3, :3].all() and not g[:3, 3:].any() and g[3:].all()
    s = BlockMask(6, 3, 2).dense(0, 6, 'cpu')[0, 0]
    assert torch.equal(s, torch.tensor([[1,0,0,0,0,0],[1,1,0,0,0,0],[0,1,1,0,0,0],
                                        [0,0,1,1,0,0],[0,0,0,1,1,0],[0,0,0,0,1,1]], dtype=torch.bool))


def tiny():
    torch = pytest.importorskip('torch')
    tr = pytest.importorskip('transformers')
    cfg = tr.Gemma4TextConfig(vocab_size=1024, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, layer_types=['sliding_attention', 'full_attention'],
                             per_layer_config={}, hidden_size_per_layer_input=0, sliding_window=8,
                             final_logit_softcapping=30., attention_k_eq_v=False)
    cfg._attn_implementation = 'eager'
    torch.manual_seed(7)
    return tr.Gemma4ForCausalLM(cfg).eval()


@pytest.mark.parametrize('family', ['sieve', 'onejev'])
def test_tiny_checkpoint_native_readout_matches_dense_reference(model_dirs, tmp_path, family):
    torch = pytest.importorskip('torch')
    from engine.backends.native_gemma import NativeGemmaBackend, BlockMask
    p, q, tok = model_dirs
    model = tiny()
    save = tmp_path / 'tiny-save'; model.save_pretrained(save)
    model = type(model).from_pretrained(save, attn_implementation='eager')
    be = NativeGemmaBackend(p if family == 'sieve' else q, family=family, tokenizer=tok, full_model=model, device='cpu')
    qs = {'q': {'type': 'choice', 'instructions': 'Pick.', 'criteria': {'a': None, 'b': None, 'c': None}},
          'n': {'type': 'noul', 'instructions': 'Is it?'}}
    encoded = be.encode_rows('data', qs)
    plan = be.encode_request('data', qs)   # the unified hook: the same items, request order
    assert [e.payload for e in plan.items] == [e.payload for e in encoded.values()]
    got = be.run(list(encoded.values()))
    assert plan.combine(got) == dict(zip(encoded, got))
    # Dense eager arm is independent from the compact SDPA callback.
    be.lm.config._attn_implementation = 'eager'
    with torch.inference_mode():
        for result, e in zip(got, encoded.values()):
            zs = []
            for arm in e.payload.arms:
                n = len(arm.ids)
                mask = None
                if family == 'sieve':
                    masks = {'full_attention': BlockMask(n, arm.prefix_tokens), 'sliding_attention': BlockMask(n, arm.prefix_tokens, be.window)}
                    mask = {k: torch.where(v.dense(0, n, 'cpu'), 0., torch.finfo(torch.float32).min) for k, v in masks.items()}
                h = be.lm(input_ids=torch.tensor([arm.ids]), attention_mask=mask, use_cache=False).last_hidden_state[0, -1]
                z = h.float() @ model.get_output_embeddings().weight[e.payload.label_ids].float().T
                z = 30 * torch.tanh(z / 30)
                zs.append(torch.roll(z, arm.rotate))
            z = zs[0] if len(zs) == 1 else sum(torch.log_softmax(x, -1) for x in zs) / 2
            expected = torch.softmax(z / e.payload.temperature, -1)
            assert torch.allclose(torch.tensor(result), expected, atol=1e-6)


def test_rotation_uses_log_probability_mean_before_temperature():
    torch = pytest.importorskip('torch')
    from engine.backends.native_gemma import NativeGemmaBackend
    be = object.__new__(NativeGemmaBackend)
    be.family = 'sieve'
    z1, z2 = torch.tensor([4., 0., -2.]), torch.tensor([1., -3., 2.])
    be.logits = lambda arm, n: z1 if arm.rotate == 0 else z2
    e = Encoded(NativeQuestion([NativeItem([1], 0), NativeItem([1], 0, 1)], [1, 2, 3], 1.3), 2, 3)
    result = be.run([e])[0]
    back = torch.tensor([2., 1., -3.])
    ref = torch.softmax((torch.log_softmax(z1, -1) + torch.log_softmax(back, -1)) / 2 / 1.3, -1)
    assert result == pytest.approx(ref.tolist())
    assert result != pytest.approx(((torch.softmax(z1/1.3, -1) + torch.softmax(back/1.3, -1))/2).tolist())


@pytest.mark.parametrize('family', ['sieve', 'onejev'])
def test_pinned_real_tokenizer_golden(family):
    root = os.environ.get('NATIVE_GEMMA_SOURCES')
    if not root:
        pytest.skip('NATIVE_GEMMA_SOURCES supplies pinned tokenizer metadata; no weights')
    from transformers import AutoTokenizer
    p = Path(root) / family
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True, trust_remote_code=False)
    encoder = NativeEncoder(p, family, tok)
    fixture = json.loads((FIX / f'{family}-real-golden.json').read_text())
    out = encoder.encode_request(fixture['state'], fixture['questions'])
    for qid, encoded in out.items():
        assert [hashlib.sha256(json.dumps(a.ids).encode()).hexdigest() for a in encoded.payload.arms] == fixture['arms'][qid]
        assert encoded.payload.label_ids == fixture['label_ids'][qid]


@pytest.mark.parametrize('inline,long_body', [(False,False),(True,False),(True,True)])
def test_request_context_hook_keeps_joint_header(inline, long_body):
    from engine import serve
    class RequestBackend:
        name, kind = 'request-test', 'native-gpu'
        max_input_tokens, max_batch_tokens = 100, 0
        encode_inline = inline
        def encode(self, *args):
            raise AssertionError('joint request was split before rendering')
        def encode_request(self, state, questions):
            assert list(questions) == ['one','two']
            rows = {k:Encoded(list(questions),2,2) for k in questions}
            return RequestPlan(list(rows.values()), lambda r: dict(zip(rows, r)))
        def options(self,q):return ['false','true']
    class Scheduler:
        def submit(self,e,loop,future):future.set_result([.4,.6])
    be=RequestBackend(); app=serve.App(be,Scheduler(),'tok',be.name)
    result,n=asyncio.run(app.decide('s',{'one':{'type':'noul'},'two':{'type':'noul'}},'/v1/systemone',long_body))
    assert list(result)==['one','two'] and n==4


def test_independent_renderers_match_all_question_forms(model_dirs):
    from bench.native_gemma_reference import render_request
    p,q,tok=model_dirs
    qs={'n':{'type':'noul','instructions':{'nested':'é'},'criteria':{'true':'','false':{'x':True}}},
        'c':{'type':'choice','instructions':'Pick','criteria':{'x':{'d':[1,2]},'y':None,'z':''}},
        's':{'type':'score','instructions':'Rate','criteria':['low',{'x':'high'}]}}
    for family,folder in [('sieve',p),('onejev',q)]:
        ref=render_request(tok,folder,family,{'lines':['a','b'],'tag':'<|turn>'},qs)
        eng=NativeEncoder(folder,family,tok).encode_request({'lines':['a','b'],'tag':'<|turn>'},qs)
        for qid,e in eng.items():
            assert ref[qid][1]==[(a.ids,a.prefix_tokens,a.rotate) for a in e.payload.arms]
            assert ref[qid][2]==e.payload.label_ids and ref[qid][3]==e.payload.temperature


@pytest.mark.parametrize('family', ['sieve', 'onejev'])
def test_sharded_conditional_checkpoint_loads_without_author_code(model_dirs, family):
    torch = pytest.importorskip('torch')
    tr = pytest.importorskip('transformers')
    from engine.backends.native_gemma import NativeGemmaBackend
    p,q,tok=model_dirs; folder=p if family=='sieve' else q
    cfg=tr.Gemma4Config(text_config=tiny().config.to_dict(),vision_config=None,audio_config=None,
                       image_token_id=1000,boi_token_id=1001,eoi_token_id=1002)
    model=tr.Gemma4ForConditionalGeneration(cfg)
    model.save_pretrained(folder,max_shard_size='40KB')
    be=NativeGemmaBackend(folder,family=family,tokenizer=tok,device='cpu',dtype='float32')
    qn={'type':'noul','instructions':'Is it?'}
    result=be.run([be.encode('data',qn)])[0]
    assert len(result)==2 and sum(result)==pytest.approx(1.)
    assert all(0.<=x<=1. for x in result)


def test_onejev_single_level_score_is_served(model_dirs):
    _,folder,tok=model_dirs
    q={'type':'score','instructions':'rate','criteria':['only']}
    enc=NativeEncoder(folder,'onejev',tok).encode_request('s',{'q':q})['q']
    assert enc.n_options==1


def test_native_answer_shapes_use_author_confidence_and_rounding():
    from engine.backends.native_gemma import NativeGemmaBackend
    be=object.__new__(NativeGemmaBackend)
    be.family='onejev'; be.options=lambda q:['true','false']
    assert be.answer({'type':'noul'},[.123456789,.876543211])['noul']==.123457
    be.family='sieve';be.options=lambda q:['0','1']
    out=be.answer({'type':'score','criteria':[{'a':1},'hi']},[.2,.8])
    assert out['legend']=={'0':'a: 1','1':'hi'}
    assert out['score']==pytest.approx(.8) and out['confidence']==pytest.approx(.6)


@pytest.mark.parametrize('family', ['sieve', 'onejev'])
def test_hf_reference_script_runs_tiny_public_items(model_dirs, family, monkeypatch):
    torch=pytest.importorskip('torch'); tr=pytest.importorskip('transformers')
    from types import SimpleNamespace
    from bench import native_gemma_reference as ref, sets
    p,q,tok=model_dirs;folder=p if family=='sieve' else q
    cfg=tr.Gemma4Config(text_config=tiny().config.to_dict(),vision_config=None,audio_config=None,
                       image_token_id=1000,boi_token_id=1001,eoi_token_id=1002)
    tr.Gemma4ForConditionalGeneration(cfg).save_pretrained(folder,max_shard_size='40KB')
    monkeypatch.setattr(tr.AutoTokenizer,'from_pretrained',lambda *a,**k:tok)
    monkeypatch.setattr(sets,'load',lambda *a:[sets.Item('tiny','data','q',{'type':'choice','instructions':'Pick.',
                                                       'criteria':{'x':None,'y':None,'z':None}})])
    outfile=folder/'reference.jsonl'
    args=SimpleNamespace(model_dir=str(folder),family=family,device='cpu',dtype='float32',cpu_offload=False,
                         attention='eager',data_dir='unused',out=str(outfile))
    ref.hf_run(args)
    record=json.loads(outfile.read_text())
    assert record['http']==200
    assert sum(record['answer']['probabilities'].values())==pytest.approx(1.)


# ------------------------------------------------------------------------- head files (RULES v2.5 4.2): scored dir, else source
def test_head_files_scored_dir_else_pinned_source(model_dirs, tmp_path, monkeypatch):
    from engine import head_files as HF
    from engine.contracts import native_gemma as NG
    p, q, tok = model_dirs
    assert NativeEncoder(p, 'sieve', tok).head_files['head.pt']['origin'] == 'model'
    assert NativeEncoder(q, 'onejev', tok).head_files['decision_config.json']['origin'] == 'model'
    bare = tmp_path / 'ft'; bare.mkdir()                       # a fine-tune that ships no head file
    with pytest.raises(HF.IncompatibleSetup, match=r'^incompatible setup: .*Sieve-31B-v3@8fcee858.*REAX_HEAD_DIR'):
        NativeEncoder(bare, 'sieve', tok)
    with pytest.raises(HF.IncompatibleSetup, match='is not sthanika-ai/Sieve-31B-v3@8fcee858'):
        NativeEncoder(bare, 'sieve', tok, head_dir=p)           # the tiny head.pt is not the pinned source head.pt
    monkeypatch.setattr(NG, 'SIEVE_HEAD_SHA256', HF.sha256_file(p / 'head.pt'))
    e = NativeEncoder(bare, 'sieve', tok, head_dir=p)
    assert e.head_files['head.pt']['origin'] == 'source' and e.label_ids == NativeEncoder(p, 'sieve', tok).label_ids
    one = NativeEncoder(bare, 'onejev', tok, head_dir=q)       # OneJev's pinned decision_config from the source model
    assert one.head_files['decision_config.json']['origin'] == 'source'
    bad = tmp_path / 'bad'; bad.mkdir()
    (bad / 'decision_config.json').write_bytes((q / 'decision_config.json').read_bytes() + b' ')
    with pytest.raises(HF.IncompatibleSetup, match='is not OmniJev/OneJev1.6g-31B@d6aa28a5'):
        NativeEncoder(bare, 'onejev', tok, head_dir=bad)


# ------------------------------------------------------------------------- OneJev long prompts (the ~80k-token OOM)
@pytest.mark.parametrize('attn', ['sdpa', 'eager'])
def test_onejev_long_prompt_block_path_equals_the_stock_path(model_dirs, tmp_path, attn):
    """Over dense_max_tokens OneJev runs causal full + sliding attention through the chunked block callback (no L x L mask);
    on the tiny model (window 8, prompts of 40 tokens = several windows, chunks of 1024 not even needed) it must give the
    stock path's logits; below the threshold the stock path is used unchanged and the attention implementation is restored."""
    torch = pytest.importorskip('torch')
    from engine.backends import native_gemma as NGB
    p, q, tok = model_dirs
    save = tmp_path / 'tiny-save'; tiny().save_pretrained(save)
    model = type(tiny()).from_pretrained(save, attn_implementation=attn).to(torch.float64)
    be = NGB.NativeGemmaBackend(q, family='onejev', tokenizer=tok, full_model=model, device='cpu')
    assert be.dense_max_tokens == NGB.ONEJEV_DENSE_MAX_TOKENS == 32768
    qs = {'q': {'type': 'choice', 'instructions': 'Pick.', 'criteria': {'a': None, 'b': None, 'c': None}}}
    enc = be.encode_rows('data ' * 6, qs)['q']
    arm = enc.payload.arms[0]
    assert len(arm.ids) > 2 * be.window
    with torch.inference_mode():
        stock = be.logits(arm, enc.n_options)
        be.dense_max_tokens = 4                                   # force the block path for this prompt
        blocks = be.logits(arm, enc.n_options)
    assert be.lm.config._attn_implementation == attn              # restored after the long forward
    tol = 1e-9 if attn == 'sdpa' else 1e-6                      # eager's softmax runs in float32 even for a float64 model
    assert torch.allclose(stock, blocks, atol=tol, rtol=0), (stock - blocks).abs().max()
    be.dense_max_tokens = NGB.ONEJEV_DENSE_MAX_TOKENS
    assert be.run([enc]) == be.run([enc])


def test_block_mask_causal_mode():
    torch = pytest.importorskip('torch')
    from engine.backends.native_gemma import BlockMask
    m = BlockMask(6, 0, None, causal=True).dense(2, 5, 'cpu')[0, 0]
    assert m.tolist() == [[k <= qi for k in range(6)] for qi in range(2, 5)]
    assert BlockMask(6, 0, 3).dense(0, 6, 'cpu')[0, 0].tolist() == [[k <= qi and qi - k < 3 for k in range(6)] for qi in range(6)]
    assert BlockMask(6, 0).dense(0, 2, 'cpu').all()               # Sieve's modes unchanged (no prefix = bidirectional)
