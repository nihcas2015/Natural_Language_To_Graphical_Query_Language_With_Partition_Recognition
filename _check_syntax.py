import ast, os, sys
root = r"D:\vscode\text_to_gql"
bad = []
for dirpath, _, files in os.walk(root):
    if ".git" in dirpath:
        continue
    for fn in files:
        if not fn.endswith(".py"):
            continue
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, root)
        try:
            with open(p, encoding="utf-8") as f:
                ast.parse(f.read(), filename=p)
        except SyntaxError as e:
            bad.append((rel, e))
if not bad:
    print("ALL CLEAN")
else:
    for rel, e in bad:
        print(f"SYNTAX ERROR: {rel}:{e.lineno} col {e.offset} -> {e.msg}")
        # print offending lines
        with open(os.path.join(root, rel)) as f:
            lines = f.readlines()
        lo = max(1, (e.lineno or 1) - 1)
        hi = min(len(lines), (e.lineno or 1) + 1)
        for i in range(lo, hi + 1):
            print(f"  {i:4d}| {lines[i-1].rstrip()}")
    sys.exit(1)
