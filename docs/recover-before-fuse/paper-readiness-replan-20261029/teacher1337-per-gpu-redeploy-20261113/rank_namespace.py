"""Explicit, reversible relocation of deployment path literals in frozen scripts.

Original source files remain byte-identical. Only scripts beneath explicitly
provided source roots are adapted during compilation. Metadata and numerical
constants are preserved. Every adapted AST is checked against the original.
"""
import argparse
import ast
import builtins
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys

PREFIXES = ('/job','/sample','/output','/runtime','/inputs','/factor-source','/reference','/Volumes/Data/test/recover-before-fuse')

def relocate(tree, mappings):
    changes = []
    class Replace(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for before, after in mappings.items():
                    if node.value == before or node.value.startswith(before + '/'):
                        value = after + node.value[len(before):]
                        changes.append((node.value, value))
                        return ast.copy_location(ast.Constant(value=value, kind=node.kind), node)
            return node
    return Replace().visit(copy.deepcopy(tree)), changes

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--namespace',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,action='append',required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--generated-source-name',action='append',default=[])
    parser.add_argument('entry',type=Path)
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    namespace=args.namespace.resolve(strict=True)
    assert namespace.is_absolute() and namespace!=Path('/')
    roots=[p.resolve(strict=True) for p in args.source_root]
    entry=args.entry.resolve(strict=True)
    assert any(entry.is_relative_to(p) for p in roots)
    mapping={prefix:str(namespace/prefix.lstrip('/')) for prefix in PREFIXES}
    original_compile=builtins.compile
    records=[]
    def scoped_compile(source, filename, mode, flags=0, dont_inherit=False, optimize=-1, **kwargs):
        path=Path(filename)
        eligible=(path.is_absolute() and any(path.is_relative_to(root) for root in roots)) or filename in args.generated_source_name
        if not eligible or flags & ast.PyCF_ONLY_AST:
            return original_compile(source,filename,mode,flags,dont_inherit,optimize,**kwargs)
        if isinstance(source,ast.AST):
            tree=source
        else:
            tree=original_compile(source,filename,mode,flags | ast.PyCF_ONLY_AST,dont_inherit,optimize,**kwargs)
        adapted, changes=relocate(tree,mapping)
        restored, reverse=relocate(adapted,{v:k for k,v in mapping.items()})
        assert len(changes)==len(reverse)
        original_ast=ast.dump(tree,include_attributes=False)
        assert ast.dump(restored,include_attributes=False)==original_ast
        records.append(dict(filename=str(path),mapped_literals=changes,
                            original_AST_SHA256=hashlib.sha256(original_ast.encode()).hexdigest(),
                            reverse_AST_equal=True))
        return original_compile(adapted,filename,mode,flags,dont_inherit,optimize,**kwargs)
    builtins.compile=scoped_compile
    sys.dont_write_bytecode=True
    sys.argv=[str(entry),*args.arguments]
    try:
        runpy.run_path(str(entry),run_name='__main__')
    finally:
        builtins.compile=original_compile
        with args.receipt.open('x') as stream:
            json.dump(dict(mapping=mapping,source_roots=[str(p) for p in roots],
                           compiled_sources=records,source_files_rewritten=False),stream,indent=2)

if __name__=='__main__':
    main()
