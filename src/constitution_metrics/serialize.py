"""Chat-template serialization with the same checks as the original Granite experiment's ``local.serialize_prompt``.

Two additions are needed for the models used here:

* ``template_kwargs`` are passed to ``apply_chat_template`` (e.g. ``enable_thinking=False``);
* ``prefill`` is text appended after the generation prompt (e.g. an empty thinking block), so the
  next token is the answer label;
* ``template_replacements`` are exact text substitutions in the official template, each of which
  must occur exactly once. Used only to freeze SmolLM3's ``strftime_now(...)`` date so the prompt
  does not change from day to day (Transformers does not allow callables as template variables).

Transformers 5 returns a dict from ``apply_chat_template(tokenize=True)`` unless
``return_dict=False``; the original function predates that change. With empty kwargs and empty
prefill this function returns exactly what ``serialize_prompt`` returns under transformers 4
(see tests).
"""
from __future__ import annotations

import hashlib

from .protocol import digest


def chat_template(tokenizer, replacements=()):
    """The tokenizer's official chat template, with exact one-occurrence substitutions applied."""
    template = tokenizer.chat_template
    if not template or not isinstance(template, str):
        raise ValueError('Official tokenizer chat template required')
    for old, new in replacements or ():
        if template.count(old) != 1:
            raise ValueError(f'Template replacement must match exactly once: {old!r}')
        template = template.replace(old, new)
    return template


def serialize(tokenizer, messages, template_kwargs=None, prefill='', template_replacements=()):
    template_kwargs = dict(template_kwargs or {})
    kwargs = dict(template_kwargs)
    template = chat_template(tokenizer, template_replacements)
    if template_replacements:
        kwargs['chat_template'] = template
    if 'strftime_now' in template:
        raise ValueError('Chat template prints the current date; freeze it with template_replacements')
    base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    base_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_dict=False, **kwargs)
    if not base_ids or list(base_ids) != tokenizer.encode(base, add_special_tokens=False):
        raise ValueError('Chat template tokenization mismatch')
    if prefill and base.endswith(prefill):
        raise ValueError('Prefill already produced by the chat template; it would be duplicated')
    text = base + prefill
    ids = tokenizer.encode(text, add_special_tokens=False)
    if ids[:len(base_ids)] != list(base_ids):
        raise ValueError('Prefill changes the tokenization of the templated prompt')
    labels = {}
    for label in ['0', '1']:
        single = tokenizer.encode(label, add_special_tokens=False)
        extended = tokenizer.encode(text + label, add_special_tokens=False)
        if len(single) != 1 or extended != ids + single or tokenizer.decode(single, skip_special_tokens=False) != label:
            raise ValueError('Answer label is not an exact single-token continuation: ' + label)
        labels[label] = single[0]
    if labels['0'] == labels['1']:
        raise ValueError('Answer token collision')
    out = {'messages': messages, 'text': text, 'input_ids': ids, 'input_hash': digest(ids),
           'messages_hash': digest(messages), 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
           'label_ids': labels, 'last_position': len(ids) - 1}
    if template_kwargs or prefill or template_replacements:
        out['template_kwargs'] = template_kwargs
        out['prefill'] = prefill
    if template_replacements:
        out['template_replacements'] = [list(r) for r in template_replacements]
    return out


def check_rendering(prompt, messages):
    """The system and user contents must appear verbatim, in order, in the serialized text."""
    text = prompt['text']
    position = 0
    for message in messages:
        found = text.find(message['content'], position)
        if found < 0:
            raise ValueError(f"{message['role']} message not rendered verbatim by the chat template")
        position = found + len(message['content'])
    return True
