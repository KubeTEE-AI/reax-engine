"""Inspect a torch ZIP's metadata as literals; never invoke a pickle loader.

Only primitive/container opcodes used by Sieve's published head metadata are
accepted. GLOBAL, REDUCE, persistent storage, extensions and object creation
are refused before interpreting any data. This is not a general pickle reader.
"""
from __future__ import annotations

import pickletools
import zipfile
from pathlib import Path


def read_literal_head(path):
    with zipfile.ZipFile(Path(path)) as archive:
        names = [x for x in archive.infolist() if x.filename.endswith('/data.pkl')]
        if len(names) != 1 or names[0].file_size > 1_000_000:
            raise ValueError('expected one small metadata data.pkl')
        raw = archive.read(names[0])
    return read_literal_ops(raw)


def read_literal_ops(raw):
    if len(raw) > 1_000_000:
        raise ValueError('metadata too large')
    allowed = {'PROTO', 'EMPTY_DICT', 'EMPTY_LIST', 'MARK', 'BINUNICODE', 'SHORT_BINUNICODE',
               'BININT', 'BININT1', 'BININT2', 'BINFLOAT', 'BINPUT', 'LONG_BINPUT',
               'BINGET', 'LONG_BINGET', 'APPENDS', 'SETITEMS', 'TUPLE2', 'STOP',
               'NONE', 'NEWTRUE', 'NEWFALSE'}
    ops = list(pickletools.genops(raw))
    if any(op.name not in allowed for op, _, _ in ops):
        raise ValueError('non-literal pickle opcode refused')
    stack, memo, mark = [], {}, object()
    for op, arg, _ in ops:
        n = op.name
        if n == 'PROTO':
            if arg > 4:
                raise ValueError('unsupported literal protocol')
        elif n == 'MARK':
            stack.append(mark)
        elif n == 'EMPTY_DICT':
            stack.append({})
        elif n == 'EMPTY_LIST':
            stack.append([])
        elif n in ('BINUNICODE', 'SHORT_BINUNICODE', 'BININT', 'BININT1', 'BININT2', 'BINFLOAT'):
            stack.append(arg)
        elif n in ('NONE', 'NEWTRUE', 'NEWFALSE'):
            stack.append({'NONE': None, 'NEWTRUE': True, 'NEWFALSE': False}[n])
        elif n in ('BINPUT', 'LONG_BINPUT'):
            memo[arg] = stack[-1]
        elif n in ('BINGET', 'LONG_BINGET'):
            stack.append(memo[arg])
        elif n == 'TUPLE2':
            a, b = stack[-2:]; stack[-2:] = [(a, b)]
        elif n in ('APPENDS', 'SETITEMS'):
            i = len(stack) - 1
            while i >= 0 and stack[i] is not mark:
                i -= 1
            if i < 1:
                raise ValueError('invalid literal stack')
            values, target = stack[i + 1:], stack[i - 1]
            del stack[i:]
            if n == 'APPENDS' and isinstance(target, list):
                target.extend(values)
            elif n == 'SETITEMS' and isinstance(target, dict) and len(values) % 2 == 0:
                for k, v in zip(values[::2], values[1::2]):
                    if not isinstance(k, (str, int, float, tuple)):
                        raise ValueError('invalid literal key')
                    target[k] = v
            else:
                raise ValueError('invalid literal container')
        elif n == 'STOP':
            if len(stack) != 1 or not isinstance(stack[0], dict):
                raise ValueError('metadata must be a dictionary')
            return stack[0]
    raise ValueError('literal stream has no STOP')
