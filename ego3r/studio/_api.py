"""Read local Python signatures or one definition without importing the target."""
import ast
import tokenize
from pathlib import Path


def _location(target):
    target=target.removeprefix("ego3r.studio.")
    if target.endswith(".py") or ".py:" in target:
        path,_,symbol=target.rpartition(".py:")
        return Path(path+".py" if path else target),symbol if path else ""
    module,_,symbol=target.partition(".")
    if not module.isidentifier():
        raise ValueError("expected a kit module or path.py:Class.method")
    return Path(__file__).with_name(module+".py"),symbol


def show(targets,*,source=False):
    """List signatures, first doc lines and source ranges. No dispatch or eval."""
    files={}
    rows=[]
    previous=None
    for target in targets:
        path,symbol=_location(target)
        if path not in files:
            with tokenize.open(path) as f:
                body=f.read()
            files[path]=(ast.parse(body,filename=str(path)),body.splitlines())
        node,lines=files[path]
        def defs(obj):
            return [n for n in obj.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
        if source and not symbol:
            raise ValueError("use --source with a named definition")
        if symbol:
            for name in symbol.split("."):
                hits=[n for n in defs(node) if n.name==name]
                if len(hits)!=1:
                    raise ValueError(f"{target}: missing or ambiguous {name}. Inspect {path} directly.")
                node=hits[0]
        if path!=previous:rows.append(str(path))
        previous=path
        def display(n,prefix=""):
            first=min([n.lineno]+[d.lineno for d in n.decorator_list])
            loc=f"L{first}-{n.end_lineno}"
            if source:
                rows.extend([loc,*lines[first-1:n.end_lineno]])
                return
            name=prefix+n.name
            if isinstance(n,ast.ClassDef):
                signature="class "+name
            else:
                signature=("async " if isinstance(n,ast.AsyncFunctionDef) else "")+name+"("+ast.unparse(n.args)+")"
                if n.returns:signature+=" -> "+ast.unparse(n.returns)
            doc=(ast.get_docstring(n) or "").split("\n")[0]
            rows.append(f"{loc} {signature}"+("  "+doc if doc else ""))
            if isinstance(n,ast.ClassDef):
                for sub in defs(n):
                    if not sub.name.startswith("_") or sub.name in ("__init__","__call__"):
                        display(sub,name+".")
        if symbol:
            display(node,symbol[:-len(node.name)])
        else:
            for n in defs(node):
                if not n.name.startswith("_"):display(n)
    return "\n".join(rows)
