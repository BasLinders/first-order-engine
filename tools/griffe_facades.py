"""
Griffe extension for the API docs: render FOE's facade methods.

The engines expose module functions as methods with
``run_synthesis = staticmethod(run_synthesis)``. Statically, griffe sees a
class attribute, so the docs would show ``run_synthesis = staticmethod(...)``
with no signature or docstring. This extension replaces each such attribute
with an alias of the wrapped function, so the method renders with the
function's own signature, docstring and source.

Docs-only: loaded from mkdocs.yml; nothing in ``foe`` imports it.
"""

from __future__ import annotations

from typing import Any

import griffe

_WRAPPERS = {"staticmethod", "classmethod"}


class FacadeMethods(griffe.Extension):
    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        self._walk(pkg)

    def _walk(self, obj: griffe.Object) -> None:
        for name, member in list(obj.members.items()):
            if member.is_alias:
                continue
            if member.is_class:
                self._alias_wrapped(member)
            if member.is_module or member.is_class:
                self._walk(member)

    @staticmethod
    def _alias_wrapped(cls: griffe.Class) -> None:
        for name, member in list(cls.members.items()):
            if member.is_alias or not member.is_attribute:
                continue
            value = member.value
            if not isinstance(value, griffe.ExprCall):
                continue
            if str(value.function) not in _WRAPPERS or len(value.arguments) != 1:
                continue
            target = value.arguments[0]
            if isinstance(target, griffe.ExprAttribute):
                target_path = target.canonical_path
            elif isinstance(target, griffe.ExprName):
                # A bare name in the class body refers to the enclosing scope,
                # not to the class attribute that shares its name
                # (`run_synthesis = staticmethod(run_synthesis)`).
                scope = cls.parent
                if scope is None or target.name not in scope.members:
                    continue
                found = scope.members[target.name]
                target_path = found.target_path if found.is_alias else found.path
            else:
                continue
            alias = griffe.Alias(
                name,
                target_path,
                lineno=member.lineno,
                endlineno=member.endlineno,
                parent=cls,
            )
            cls.set_member(name, alias)
