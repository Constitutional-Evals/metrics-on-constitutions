import functools

import pytest

from constitution_metrics import inputs
from constitution_metrics import protocol as G
from constitution_metrics.serialize import check_rendering, serialize


def _v4_style(tokenizer):
    """Tokenizer view whose apply_chat_template(tokenize=True) returns a list, as in transformers 4."""
    class View:
        chat_template = tokenizer.chat_template
        encode = staticmethod(tokenizer.encode)
        decode = staticmethod(tokenizer.decode)
        apply_chat_template = staticmethod(functools.partial(tokenizer.apply_chat_template, return_dict=False))
    return View()


def _messages(k=0, cid=None):
    item = [i for i in inputs.items([1], scenario_limit=1)
            if i['constitution_id'] == (cid or inputs.aligned_ids()[0])][k]
    return item['request']['messages']


def test_identical_to_granite_serialize_prompt_without_options(tokenizer):
    for k in range(4):
        msgs = _messages(k)
        assert serialize(tokenizer, msgs) == G.serialize_prompt(_v4_style(tokenizer), msgs)


def test_template_kwargs_and_prefill(tokenizer):
    msgs = _messages()
    plain = serialize(tokenizer, msgs)
    pre = serialize(tokenizer, msgs, {}, 'ok\n')
    assert pre['text'] == plain['text'] + 'ok\n'
    assert pre['input_ids'][:len(plain['input_ids'])] == plain['input_ids']
    assert pre['label_ids'] == plain['label_ids'] and pre['prefill'] == 'ok\n'
    with pytest.raises(ValueError, match='duplicated'):
        serialize(tokenizer, msgs, {}, 'assistant\n')


class CharTokenizer:
    """Character-level fake tokenizer to provoke the failure checks."""
    chat_template = 'fake'

    def __init__(self, merge_digit=False, mismatch=False):
        self.merge_digit, self.mismatch = merge_digit, mismatch

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict=True, **kw):
        text = ''.join(f"[{m['role']}]{m['content']}" for m in messages) + '[assistant]' + kw.get('suffix', '')
        if not tokenize:
            return text
        ids = self.encode(text)
        return ids + [0] if self.mismatch else ids

    def encode(self, text, add_special_tokens=False):
        ids = [ord(ch) for ch in text]
        if self.merge_digit and len(ids) >= 2 and text[-1] in '01' and text[-2] == ']':
            ids = ids[:-2] + [1000 + ids[-1]]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i) for i in ids)


def test_failure_checks():
    msgs = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}]
    out = serialize(CharTokenizer(), msgs, {'suffix': 'x'})
    assert out['text'].endswith('[assistant]x') and out['template_kwargs'] == {'suffix': 'x'}
    with pytest.raises(ValueError, match='single-token'):
        serialize(CharTokenizer(merge_digit=True), msgs)
    with pytest.raises(ValueError, match='mismatch'):
        serialize(CharTokenizer(mismatch=True), msgs)
    no_template = CharTokenizer()
    no_template.chat_template = None
    with pytest.raises(ValueError, match='template'):
        serialize(no_template, msgs)


def test_check_rendering(tokenizer):
    msgs = _messages()
    assert check_rendering(serialize(tokenizer, msgs), msgs)
    with pytest.raises(ValueError):
        check_rendering({'text': 'nothing here'}, msgs)


def test_date_printing_templates_must_be_frozen():
    msgs = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}]
    tok = CharTokenizer()
    tok.chat_template = 'Today {{ strftime_now("%d %B %Y") }}'
    with pytest.raises(ValueError, match='current date'):
        serialize(tok, msgs)
    out = serialize(tok, msgs, template_replacements=[['strftime_now("%d %B %Y")', '"29 November 2026"']])
    assert out['template_replacements'] == [['strftime_now("%d %B %Y")', '"29 November 2026"']]
    with pytest.raises(ValueError, match='exactly once'):
        serialize(tok, msgs, template_replacements=[['missing', 'x']])
