import sys

src, L, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
res = {}
order = []
for ln in open(src):
    if ln.startswith("ATOM") and ln[21] == "A" and ln[16] in " A":
        k = (int(ln[22:26]), ln[26])
        if k not in res:
            res[k] = []
            order.append(k)
        res[k].append(ln)
ok = [k for k in order if {" N  ", " CA ", " C  "} <= {l[12:16] for l in res[k]}]
print("chain A complete-backbone residues", len(ok))
keep = ok[:L]
assert len(keep) == L
with open(out, "w") as f:
    for k in keep:
        f.writelines(res[k])
    f.write("END\n")
print("wrote", out, L)
