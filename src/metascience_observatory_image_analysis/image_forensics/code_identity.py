"""The identity of the code that decides ONE answer, not of the whole detector.

`retain.detector_fingerprint` hashes ~37 files, so any edit anywhere in the
detector restarts every cached answer. A cross-paper pair result depends on far
less: the pair matcher, the feature extraction it calls and the text
eligibility rule. `closure_sha256(roots)` hashes exactly that: the bytecode,
constants and names of each root, followed transitively through every
package-level function, class and plain constant those roots reference --
including names bound by function-local `from .x import y` statements.

What is deliberately NOT followed: third-party modules (their versions belong
in `complete.execution_environment`, which callers add), and objects that are
neither code nor a plain value (an instance, a lock). A reference to such an
object is recorded by NAME and TYPE, so renaming or retyping it still changes
the hash; its internal state does not.
"""
from __future__ import annotations

import dis
import hashlib
import importlib
import sys
import types

PACKAGE = __name__.split('.')[0]
_PLAIN = (int, float, complex, str, bytes, bool, type(None), tuple, frozenset, list, dict, set)


def _functions(obj):
    """Every plain function defined directly on `obj` (a function or class)."""
    if isinstance(obj, type):
        for name, value in sorted(vars(obj).items()):
            inner = getattr(value, '__func__', value)
            if isinstance(value, property):
                yield from (f for f in (value.fget, value.fset, value.fdel) if f)
            elif isinstance(inner, types.FunctionType):
                yield inner
            elif isinstance(inner, type) and inner.__module__ == obj.__module__:
                yield from _functions(inner)
        return
    while hasattr(obj, '__wrapped__'):
        obj = obj.__wrapped__
    if isinstance(obj, types.FunctionType):
        yield obj


def _codes(function):
    stack = [function.__code__]
    while stack:
        code = stack.pop()
        yield code
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))


def _plain_repr(value) -> str | None:
    """A stable text for a plain constant, or None for anything else."""
    if isinstance(value, (set, frozenset)):
        items = [_plain_repr(v) for v in value]
        return None if None in items else f'{type(value).__name__}{{{",".join(sorted(items))}}}'
    if isinstance(value, (tuple, list)):
        items = [_plain_repr(v) for v in value]
        return None if None in items else f'{type(value).__name__}({",".join(items)})'
    if isinstance(value, dict):
        items = [(_plain_repr(k), _plain_repr(v)) for k, v in value.items()]
        if any(k is None or v is None for k, v in items):
            return None
        return 'dict{' + ','.join(sorted(f'{k}:{v}' for k, v in items)) + '}'
    if isinstance(value, _PLAIN):
        return repr(value)
    return None


def _code_text(code: types.CodeType) -> str:
    """Bytecode plus everything it names, without addresses or line numbers."""
    consts = []
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            consts.append(f'<code {const.co_qualname}>')
        else:
            consts.append(_plain_repr(const) or type(const).__name__)
    return '\x1f'.join([code.co_qualname, code.co_code.hex(), repr(code.co_names),
                        repr(code.co_varnames), repr(consts), repr(code.co_flags),
                        repr(code.co_argcount), repr(code.co_kwonlyargcount)])


def _local_imports(code, module):
    """{bound name: object} for `from .x import y [as z]` inside `code`."""
    bound = {}
    instructions = list(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname != 'IMPORT_NAME':
            continue
        level = instructions[index - 2].argval if index >= 2 else 0
        try:
            target = importlib.import_module(
                instruction.argval if not level else '.' * level + (instruction.argval or ''),
                package=module.__package__ if level else None)
        except (ImportError, TypeError, ValueError):
            continue
        following = instructions[index + 1:]
        for position, follow in enumerate(following):
            if follow.opname == 'IMPORT_FROM':
                value = getattr(target, follow.argval, None)
                store = following[position + 1] if position + 1 < len(following) else None
                name = store.argval if store is not None and store.opname.startswith('STORE') else follow.argval
                bound[name] = value
            elif not follow.opname.startswith('STORE') and follow.opname != 'POP_TOP':
                break
    return bound


#: The toolkit that the general modules moved to on 2026-10-16. The package
#: still imports them under its own name (`atomicio`, ...: reverse aliases), so
#: a module of the toolkit that IS one of the package's modules keeps the
#: package name here, and moving the code changed no closure.
_HOST = 'forensic_metascience_ai_toolkit'


def _module_name(name: str) -> str:
    if name.startswith(_HOST + '.'):
        alias = PACKAGE + name[len(_HOST):]
        if alias in sys.modules and sys.modules[alias] is sys.modules.get(name):
            return alias
    return name


def _in_package(value) -> bool:
    return (isinstance(value, (types.FunctionType, type))
            and _module_name(getattr(value, '__module__', '') or '').startswith(PACKAGE))


def _stopped(module_name: str, stop) -> bool:
    return any(module_name == f'{PACKAGE}.{s}' or module_name.startswith(f'{PACKAGE}.{s}.')
               for s in stop)


def closure(roots, *, stop=()) -> dict[str, str]:
    """{qualified name: text} for every package object the roots reach.

    `stop` names package modules (relative, e.g. 'atomicio', 'compute') whose
    objects decide no answer -- locks, caches, resource budgets. They are
    recorded by name only, so an edit inside them does not change the hash.
    """
    texts: dict[str, str] = {}
    pending = list(roots)
    while pending:
        obj = pending.pop()
        module = sys.modules[obj.__module__]
        module_name = _module_name(module.__name__)
        qualified = f'{module_name}:{obj.__qualname__}'
        if qualified in texts:
            continue
        if _stopped(module_name, stop):
            texts[qualified] = '<stopped>'
            continue
        parts = []
        for function in _functions(obj):
            for code in _codes(function):
                parts.append(_code_text(code))
                scope = {**vars(module), **_local_imports(code, module)}
                names = set(code.co_names)
                for name in sorted(names):
                    if name not in scope:
                        continue
                    value = scope[name]
                    if _in_package(value):
                        pending.append(value)
                    elif isinstance(value, types.ModuleType):
                        if _module_name(value.__name__).startswith(PACKAGE):
                            # `module.attr`: follow the attributes this code reads.
                            for attribute in sorted(names):
                                inner = getattr(value, attribute, None)
                                if _in_package(inner):
                                    pending.append(inner)
                                elif inner is not None and _plain_repr(inner) is not None:
                                    texts[f'{_module_name(value.__name__)}:{attribute}'] = _plain_repr(inner)
                    else:
                        text = _plain_repr(value)
                        texts[f'{module_name}:{name}'] = (
                            text if text is not None else f'<{type(value).__module__}.{type(value).__qualname__}>')
            if function.__defaults__:
                parts.append(_plain_repr(tuple(function.__defaults__)) or 'defaults')
            if function.__kwdefaults__:
                parts.append(_plain_repr(dict(function.__kwdefaults__)) or 'kwdefaults')
        if isinstance(obj, type):
            parts.append(repr([b.__qualname__ for b in obj.__mro__]))
            for name, value in sorted(vars(obj).items()):
                text = _plain_repr(value)
                if text is not None and not name.startswith('__'):
                    parts.append(f'{name}={text}')
            pending.extend(b for b in obj.__mro__[1:] if _in_package(b))
        texts[qualified] = '\x1e'.join(parts)
    return texts


def closure_sha256(roots, *, stop=()) -> str:
    texts = closure(roots, stop=stop)
    h = hashlib.sha256(f'python {sys.version_info[:2]}\n'.encode())
    for name in sorted(texts):
        h.update(name.encode() + b'\x1d' + texts[name].encode() + b'\n')
    return h.hexdigest()
