// Per-atom / per-residue loops of the native parse (no Python in the loop).
#include <cstdint>

extern "C" {

// Peptide / phosphodiester links between consecutive residues of a chain (the scan of `_add_polymer_bonds`).
// Residue i supplies p0[i] (atom that leaves when it is the earlier residue) and p1[i] (atom that is bonded
// when it is the later residue), -1 when the component has none or the atom is absent.  Adjacency is CSR over
// atoms (adj_off, adj_partner, adj_type); `coord` is the coordination bond type, which never counts as a link.
// Writes (out_atom, in_atom) pairs, returns their number.
int64_t fj_polymer_pairs(int64_t n_res, const int64_t* chain, const int64_t* tid, const int64_t* res_id,
                         const int64_t* p0, const int64_t* p1, const int64_t* adj_off, const int64_t* adj_partner,
                         const int64_t* adj_type, const int64_t* res_of, int64_t coord, int64_t* out) {
    int64_t n = 0;
    for (int64_t i = 0; i + 1 < n_res; ++i) {
        if (chain[i] != chain[i + 1] || tid[i] != tid[i + 1]) continue;
        if (res_id[i + 1] - res_id[i] > 1) continue;
        const int64_t out_atom = p0[i], in_atom = p1[i + 1];
        if (out_atom < 0 || in_atom < 0) continue;
        bool existing = false;
        for (int pass = 0; pass < 2 && !existing; ++pass) {
            const int64_t atom = pass == 0 ? out_atom : in_atom, other = pass == 0 ? in_atom : out_atom;
            for (int64_t k = adj_off[atom]; k < adj_off[atom + 1]; ++k)
                if (adj_type[k] != coord && res_of[adj_partner[k]] == res_of[other]) { existing = true; break; }
        }
        if (existing) continue;
        const int64_t rev_in = p1[i], rev_out = p0[i + 1];
        if (rev_in >= 0 && rev_out >= 0) {
            bool bonded = false;
            for (int64_t k = adj_off[rev_in]; k < adj_off[rev_in + 1]; ++k)
                if (adj_partner[k] == rev_out && adj_type[k] != coord) { bonded = true; break; }
            if (bonded) continue;
        }
        out[2 * n] = out_atom; out[2 * n + 1] = in_atom; ++n;
    }
    return n;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Link chemistry: the same algorithm, in the same order, as `aw_link.resolve_link_chemistry` (leaving groups, bond
// order restoration, valence repair, link-product charges, amide neutralisation, valence validation).  Atoms are not
// renumbered while it runs: a removed atom is marked dead and its bond rows are dropped at the points where the
// reference drops the atoms (which keeps every index comparison and iteration order identical).  Bond rows keep the
// reference's list semantics: removing a row deletes it, adding appends (re-typing a present pair in place).
#include <algorithm>
#include <climits>
#include <vector>

namespace {

constexpr int64_t COORD = 8, SINGLE = 1, DOUBLE = 2, NONE = INT32_MIN;
constexpr int K_C = 1, K_N = 2, K_O = 3, K_S = 4, K_P = 5;
const int ORD[10] = {1, 1, 2, 3, 4, 1, 2, 3, 0, 1};
inline int64_t order_of(int64_t t) { return (t >= 0 && t < 10) ? ORD[t] : 0; }

struct Err { int code; int64_t a, b, c, d; };
struct Row { int64_t a, b, t; };

struct Ctx {
    int64_t n;
    std::vector<Row> rows;
    bool dirty = true;
    std::vector<int64_t> off, rid;
    const int32_t *elem, *res, *ident, *name;
    std::vector<int32_t> charge;
    const uint8_t *finite, *hasnan, *preserve;
    int64_t ne; const int32_t *e_hyd, *e_kind, *e_defval, *e_upO;
    const uint8_t* vtab; int64_t cmin, cspan, vw;
    int64_t nl; const int32_t* lpc;
    const int32_t *pair_of, *pair_grp_off, *grp_name_off, *grp_names, *lost, *expected, *site0, *site1;
    std::vector<uint8_t> alive, impacted;
    std::vector<int64_t> degree;

    void build() {
        off.assign(n + 1, 0);
        for (const Row& r : rows) { ++off[r.a + 1]; ++off[r.b + 1]; }
        for (int64_t i = 0; i < n; ++i) off[i + 1] += off[i];
        rid.assign(off[n], 0);
        std::vector<int64_t> pos(off.begin(), off.end() - 1);
        for (int64_t k = 0; k < (int64_t)rows.size(); ++k) { rid[pos[rows[k].a]++] = k; rid[pos[rows[k].b]++] = k; }
        dirty = false;
    }
    void nb(int64_t x, std::vector<int64_t>& p, std::vector<int64_t>& t) {
        if (dirty) build();
        p.clear(); t.clear();
        for (int64_t k = off[x]; k < off[x + 1]; ++k) {
            const Row& r = rows[rid[k]];
            p.push_back(r.a == x ? r.b : r.a); t.push_back(r.t);
        }
    }
    void remove_bond(int64_t i, int64_t j) {
        const int64_t lo = std::min(i, j), hi = std::max(i, j);
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Row& r) { return r.a == lo && r.b == hi; }), rows.end());
        dirty = true;
    }
    void add_bond(int64_t i, int64_t j, int64_t t) {
        const int64_t lo = std::min(i, j), hi = std::max(i, j);
        for (Row& r : rows) if (r.a == lo && r.b == hi) { r.t = t; return; }
        rows.push_back({lo, hi, t}); dirty = true;
    }
    void set_bond(int64_t i, int64_t j, int64_t t) { remove_bond(i, j); add_bond(i, j, t); }
    void compute_degree() {
        degree.assign(n, 0);
        for (const Row& r : rows) { degree[r.a] += order_of(r.t); degree[r.b] += order_of(r.t); }
    }
    int kind(int64_t i) const { return e_kind[elem[i]]; }
    bool hyd(int64_t i) const { return e_hyd[elem[i]] != 0; }
    bool valid(int64_t e, int64_t ch, int64_t v) const {
        if (ch < cmin || ch >= cmin + cspan || v < 0 || v >= vw) return false;
        return vtab[(e * cspan + (ch - cmin)) * vw + v] != 0;
    }
    bool overvalent(int64_t i) const {
        int64_t dv = e_defval[elem[i]];
        if (dv == NONE) return false;
        if (kind(i) != K_C) dv += charge[i];
        return degree[i] > dv;
    }
    bool has_valid(int64_t i) {
        std::vector<int64_t> p, t; nb(i, p, t);
        int64_t v = 0;
        for (int64_t x : t) v += order_of(x);
        return valid(elem[i], charge[i], v);
    }
    // inter-residue (identity differs) covalent rows
    std::vector<Row> inter() const {
        std::vector<Row> o;
        for (const Row& r : rows) if (r.t != COORD && ident[r.a] != ident[r.b]) o.push_back(r);
        return o;
    }
    int64_t displace(int64_t idx, int64_t count, std::vector<uint8_t>& removed) {
        std::vector<int64_t> p, t; nb(idx, p, t);
        std::vector<int64_t> hs, nf, fi;
        for (int64_t x : p) if (hyd(x)) hs.push_back(x);
        if (hs.empty()) return 0;
        for (int64_t x : hs) (finite[x] ? fi : nf).push_back(x);
        hs = nf; hs.insert(hs.end(), fi.begin(), fi.end());
        const int64_t sz = (int64_t)hs.size();
        const int64_t take = count >= 0 ? std::min(count, sz) : std::max<int64_t>(0, sz + count);
        for (int64_t k = 0; k < take; ++k) { remove_bond(idx, hs[k]); removed[hs[k]] = 1; }
        return take;
    }
    void compact(const std::vector<uint8_t>& dead) {
        bool any = false;
        for (int64_t i = 0; i < n; ++i) if (dead[i] && alive[i]) { alive[i] = 0; any = true; }
        if (!any) return;
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Row& r) { return !alive[r.a] || !alive[r.b]; }), rows.end());
        dirty = true;
    }
    int64_t rank(int64_t i) const { int64_t k = 0; for (int64_t x = 0; x < i; ++x) k += alive[x]; return k; }

    bool lower_multiple(int64_t idx, bool need) {
        std::vector<int64_t> p, t; nb(idx, p, t);
        for (size_t k = 0; k < p.size(); ++k) {
            const int64_t o = order_of(t[k]), q = p[k];
            const bool ov = overvalent(q);
            if (o <= 1 || !(kind(q) == K_C || kind(q) == K_N) || res[q] != res[idx] || (need && !ov)) continue;
            if (!ov) continue;
            remove_bond(idx, q); add_bond(idx, q, o - 1);
            --degree[idx]; --degree[q]; impacted[idx] = 1; impacted[q] = 1;
            return true;
        }
        return false;
    }
    void maybe_fix_carbon(int64_t idx, std::vector<uint8_t>& removed, std::vector<int64_t>& gone) {
        gone.clear();
        std::vector<int64_t> p, t; nb(idx, p, t);
        if (displace(idx, 1, removed)) { --degree[idx]; return; }
        const size_t m = p.size();
        std::vector<uint8_t> own(m);
        bool carbonyl = false, outside = false;
        for (size_t k = 0; k < m; ++k) {
            own[k] = res[p[k]] == res[idx];
            if (own[k] && kind(p[k]) == K_O && t[k] == DOUBLE) carbonyl = true;
            if (!own[k] && t[k] != COORD) outside = true;
        }
        if (carbonyl && outside) {
            for (size_t k = 0; k < m; ++k) {
                if (!(own[k] && t[k] == SINGLE)) continue;
                std::vector<int64_t> q, qt; nb(p[k], q, qt);
                int64_t heavy = 0;
                for (int64_t x : q) heavy += !hyd(x);
                if (kind(p[k]) == K_N && hasnan[p[k]] && heavy == 1) {
                    gone.push_back(p[k]);
                    for (int64_t x : q) if (hyd(x)) gone.push_back(x);
                    return;
                }
            }
        }
        for (size_t k = 0; k < m; ++k) {
            if (kind(p[k]) == K_O && t[k] == DOUBLE) {
                set_bond(idx, p[k], SINGLE); charge[p[k]] = -1;
                --degree[idx]; --degree[p[k]]; impacted[p[k]] = 1;
                return;
            }
        }
        lower_multiple(idx, false);
    }

    // ---- stage 1: leaving groups of the linked atoms
    void remove_leaving() {
        std::vector<Row> in = inter();
        if (in.empty()) return;
        std::vector<uint8_t> link(n, 0), poly(n, 0), leaving(n, 0);
        for (const Row& r : in) { link[r.a] = 1; link[r.b] = 1; }
        for (const Row& r : in) {
            const int64_t a = r.a, b = r.b;
            if ((name[a] == site0[a] && name[b] == site1[b]) || (name[a] == site1[a] && name[b] == site0[b])) { poly[a] = 1; poly[b] = 1; }
        }
        std::vector<int64_t> disp(n, 0);
        for (const Row& r : in) { disp[r.a] += order_of(r.t); disp[r.b] += order_of(r.t); }
        int32_t nn = 0;
        for (int64_t i = 0; i < n; ++i) nn = std::max(nn, name[i] + 1);
        std::vector<int64_t> present(nn, 0), preserved(nn, 0), linked(nn, 0);
        int64_t cur = -1;
        std::vector<int64_t> rs(n), re(n);  // residue start / stop of each atom's residue
        for (int64_t i = 0; i < n;) { int64_t j = i; while (j < n && res[j] == res[i]) ++j; for (int64_t k = i; k < j; ++k) { rs[k] = i; re[k] = j; } i = j; }
        for (int64_t idx = 0; idx < n; ++idx) {
            if (!link[idx]) continue;
            const int32_t pr = pair_of[idx];
            const int64_t g0 = pair_grp_off[pr], g1 = pair_grp_off[pr + 1];
            if (g1 == g0) continue;
            const int64_t s = rs[idx], e = re[idx];
            if (s != cur) {
                for (int64_t i = s; i < e; ++i) {
                    present[name[i]] = s + 1;
                    if (preserve[i]) preserved[name[i]] = s + 1;
                    if (link[i]) linked[name[i]] = s + 1;
                }
                cur = s;
            }
            const int64_t stamp = s + 1;
            std::vector<int64_t> removable; int64_t attached = 0;
            for (int64_t g = g0; g < g1; ++g) {
                bool att = false, pres = false, lnk = false;
                for (int32_t k = grp_name_off[g]; k < grp_name_off[g + 1]; ++k) {
                    const int32_t nm = grp_names[k];
                    att |= present[nm] == stamp; pres |= preserved[nm] == stamp; lnk |= linked[nm] == stamp;
                }
                if (!att) continue;
                ++attached;
                if ((poly[idx] || !pres) && !lnk) removable.push_back(g);
            }
            const int64_t budget = std::max<int64_t>(0, disp[idx] - ((g1 - g0) - attached));
            for (int64_t q = 0; q < budget && q < (int64_t)removable.size(); ++q) {
                const int64_t g = removable[q];
                for (int64_t i = s; i < e; ++i)
                    for (int32_t k = grp_name_off[g]; k < grp_name_off[g + 1]; ++k)
                        if (grp_names[k] == name[i]) { leaving[i] = 1; break; }
            }
        }
        bool any = false;
        for (int64_t i = 0; i < n; ++i) any |= leaving[i] != 0;
        if (!any) return;
        for (int lc = 0; lc < 2; ++lc)
            for (const Row& r : rows) {
                const int64_t l = lc == 0 ? r.a : r.b, o = lc == 0 ? r.b : r.a;
                if (leaving[l] && !(link[o] || leaving[o])) throw Err{1, l, o, 0, 0};
            }
        compact(leaving);
    }

    // ---- stage 2: bond order a leaving double bond carried
    void restore_orders() {
        std::vector<Row> in = inter();
        if (in.empty()) return;
        std::vector<int64_t> gained(n, 0);
        for (const Row& r : in) { gained[r.a] += order_of(r.t); gained[r.b] += order_of(r.t); }
        compute_degree();
        std::vector<uint8_t> removed(n, 0);
        std::vector<int64_t> p, t, q, qt;
        for (int64_t idx = 0; idx < n; ++idx) {
            if (!gained[idx]) continue;
            const int32_t pr = pair_of[idx];
            const int64_t lostv = lost[pr];
            if (lostv <= gained[idx]) continue;
            if (expected[pr] == NONE) throw Err{2, idx, 0, 0, 0};
            const int64_t expv = expected[pr];
            const int64_t reps = std::min(lostv - gained[idx], expv - degree[idx]);
            for (int64_t rep = 0; rep < reps; ++rep) {
                nb(idx, p, t);
                struct Cand { int64_t e, ch, pv, nb; bool has_h; };
                std::vector<Cand> cands;
                for (size_t k = 0; k < p.size(); ++k) {
                    const int64_t x = p[k];
                    const int kd = kind(x);
                    if (!(t[k] == SINGLE && res[x] == res[idx] && (kd == K_O || kd == K_S || kd == K_N))) continue;
                    nb(x, q, qt);
                    std::vector<int64_t> heavy; bool has_h = false;
                    for (int64_t y : q) { if (hyd(y)) has_h = true; else heavy.push_back(y); }
                    const int64_t chg = charge[x] == -1 ? 0 : charge[x];
                    const int64_t pv = degree[x] + 1 - (has_h ? 1 : 0);
                    if (heavy.size() == 1 && heavy[0] == idx && (has_h || charge[x] == -1) && valid(elem[x], chg, pv))
                        cands.push_back({elem[x], chg, pv, x, has_h});
                }
                nb(idx, p, t);  // (the candidate scan reused the buffers)
                if (cands.empty()) throw Err{3, idx, 0, 0, 0};
                for (const Cand& c : cands) if (c.e != cands[0].e || c.ch != cands[0].ch || c.pv != cands[0].pv) throw Err{4, idx, 0, 0, 0};
                size_t best = 0;
                for (size_t k = 1; k < cands.size(); ++k) if (!cands[k].has_h && cands[best].has_h) best = k;
                const Cand c = cands[best];
                if (c.has_h) displace(c.nb, 1, removed);
                set_bond(idx, c.nb, DOUBLE);
                charge[c.nb] = (int32_t)c.ch;
                degree[idx] += 1; degree[c.nb] += 1 - (c.has_h ? 1 : 0);
            }
            if (degree[idx] < expv) throw Err{5, idx, 0, 0, 0};
        }
        compact(removed);
    }

    void rebalance(std::vector<uint8_t>& removed) {
        std::vector<int64_t> snap;
        for (int64_t i = 0; i < n; ++i) if (impacted[i] && alive[i]) snap.push_back(i);
        std::vector<int64_t> p, t, op, ot, sp, st, bp, bt;
        for (int64_t linked : snap) {
            const int kd = kind(linked);
            if (has_valid(linked)) continue;
            nb(linked, p, t);
            if (kd == K_P || kd == K_S) {
                bool found = false; int64_t bc = 0, box = 0;
                for (size_t k = 0; k < p.size(); ++k) {
                    if (!(t[k] == DOUBLE && kind(p[k]) == K_O)) continue;
                    const int64_t ox = p[k];
                    nb(ox, op, ot);
                    std::vector<int64_t> cov; int64_t coordn = 0;
                    for (size_t j = 0; j < op.size(); ++j) { if (ot[j] != COORD) cov.push_back(op[j]); if (ot[j] == COORD) ++coordn; }
                    if (res[ox] == res[linked] && cov.size() == 1 && cov[0] == linked && valid(elem[linked], charge[linked], degree[linked] - 1)) {
                        if (!found || coordn < bc || (coordn == bc && ox < box)) { bc = coordn; box = ox; found = true; }
                    }
                }
                if (found) {
                    set_bond(linked, box, SINGLE); charge[box] = -1;
                    --degree[linked]; --degree[box]; impacted[box] = 1;
                }
                continue;
            }
            if (!(kd == K_O || kd == K_S || kd == K_N)) continue;
            struct Cand { int64_t coord; int64_t sig0, sig2; int64_t center, sibling; bool has_h; int64_t chg; };
            std::vector<Cand> cands;
            for (size_t k = 0; k < p.size(); ++k) {
                if (!(t[k] == DOUBLE && res[p[k]] == res[linked])) continue;
                const int64_t center = p[k];
                nb(center, sp, st);
                for (size_t j = 0; j < sp.size(); ++j) {
                    const int64_t sib = sp[j];
                    if (!(st[j] == SINGLE && res[sib] == res[linked] && elem[sib] == elem[linked])) continue;
                    nb(sib, bp, bt);
                    std::vector<int64_t> hc; int64_t nh = 0, coordn = 0;
                    for (size_t m = 0; m < bp.size(); ++m) {
                        if (bt[m] != COORD && !hyd(bp[m])) hc.push_back(bp[m]);
                        if (hyd(bp[m])) ++nh;
                        if (bt[m] == COORD) ++coordn;
                    }
                    if (!(hc.size() == 1 && hc[0] == center)) continue;
                    const bool has_h = nh > 0;
                    const int64_t chg = charge[sib] == -1 ? 0 : charge[sib];
                    if (valid(elem[linked], chg, degree[sib] + 1 - (has_h ? 1 : 0)))
                        cands.push_back({coordn, charge[sib], nh, center, sib, has_h, chg});
                }
                nb(center, sp, st);
            }
            if (cands.empty()) continue;
            int64_t mc = cands[0].coord;
            for (const Cand& c : cands) mc = std::min(mc, c.coord);
            std::vector<Cand> f;
            for (const Cand& c : cands) if (c.coord == mc) f.push_back(c);
            bool same = true;
            for (const Cand& c : f) if (c.sig0 != f[0].sig0 || c.sig2 != f[0].sig2) same = false;
            if (!same) continue;
            const Cand c = f[0];
            if (c.has_h) displace(c.sibling, 1, removed);
            set_bond(linked, c.center, SINGLE);
            set_bond(c.center, c.sibling, DOUBLE);
            charge[c.sibling] = (int32_t)c.chg;
            --degree[linked]; degree[c.sibling] += 1 - (c.has_h ? 1 : 0);
            impacted[c.sibling] = 1;
        }
    }

    // ---- stage 3: valence repair of the linked atoms
    void resolve_overvalent() {
        std::fill(impacted.begin(), impacted.end(), 0);
        for (const Row& r : inter()) { impacted[r.a] = 1; impacted[r.b] = 1; }
        std::vector<int64_t> carbons, others;
        for (int64_t i = 0; i < n; ++i) if (impacted[i]) (kind(i) == K_C ? carbons : others).push_back(i);
        compute_degree();
        std::vector<uint8_t> removed(n, 0);
        for (int64_t idx : carbons) if (overvalent(idx)) lower_multiple(idx, true);
        rebalance(removed);
        std::vector<int64_t> order = carbons; order.insert(order.end(), others.begin(), others.end());
        std::vector<int64_t> gone, p, t;
        for (int64_t idx : order) {
            if (removed[idx]) continue;
            const int kd = kind(idx);
            if (kd == K_S && degree[idx] == 3 && displace(idx, 1, removed)) { --degree[idx]; continue; }
            if (!overvalent(idx)) continue;
            gone.clear();
            if (kd == K_C) maybe_fix_carbon(idx, removed, gone);
            else if (kd == K_N || kd == K_O) displace(idx, degree[idx] - e_defval[elem[idx]] - charge[idx], removed);
            for (int64_t g : gone) {
                nb(g, p, t);
                for (int64_t x : p) remove_bond(g, x);
                removed[g] = 1;
            }
            compute_degree();
        }
        compact(removed);
    }

    void link_charges() {
        bool anyh = false;
        for (int64_t i = 0; i < n; ++i) anyh |= alive[i] && hyd(i);
        if (!anyh) return;
        compute_degree();
        std::vector<uint8_t> inter_mask(n, 0);
        for (const Row& r : inter()) { inter_mask[r.a] = 1; inter_mask[r.b] = 1; }
        std::vector<int64_t> size(n, 0);
        for (int64_t i = 0; i < n; ++i) if (alive[i]) ++size[res[i]];
        std::vector<int64_t> idxs;
        for (int64_t i = 0; i < n; ++i) if (impacted[i] && alive[i]) idxs.push_back(i);
        for (int64_t i : idxs)
            if (degree[i] == 1 && inter_mask[i] && size[res[i]] > 1) throw Err{6, i, rank(i), 0, 0};
        std::vector<int64_t> deg0;
        for (int64_t i : idxs) deg0.push_back(degree[i]);
        std::vector<int64_t> p, t;
        for (size_t k = 0; k < idxs.size(); ++k) {
            const int64_t i = idxs[k], v = deg0[k];
            bool hit = false;
            for (int64_t l = 0; l < nl; ++l)
                if (lpc[4 * l] == elem[i] && lpc[4 * l + 1] == charge[i] && lpc[4 * l + 2] == v) { charge[i] = lpc[4 * l + 3]; hit = true; break; }
            if (!hit && e_upO[elem[i]] && charge[i] == 0 && v == 3) {
                nb(i, p, t);
                bool o = false;
                for (size_t j = 0; j < p.size(); ++j) if (t[j] != COORD && kind(p[j]) == K_O) o = true;
                if (!o) charge[i] = 1;
            }
        }
    }

    void normalize_amides() {
        bool any = false;
        for (int64_t i = 0; i < n; ++i) any |= impacted[i] && alive[i];
        if (!any) return;
        std::vector<uint8_t> removed(n, 0);
        std::vector<int64_t> cand;
        for (int64_t i = 0; i < n; ++i) if (alive[i] && impacted[i] && kind(i) == K_N && charge[i] == 1) cand.push_back(i);
        std::vector<int64_t> p, t, q, qt;
        for (int64_t ni : cand) {
            bool amide = false;
            nb(ni, p, t);
            for (int64_t c : p) {
                if (kind(c) != K_C) continue;
                nb(c, q, qt);
                for (size_t j = 0; j < q.size() && !amide; ++j) if (kind(q[j]) == K_O && qt[j] == DOUBLE) amide = true;
                if (amide) break;
            }
            if (!amide) continue;
            if (!displace(ni, 1, removed)) throw Err{7, ni, rank(ni), 0, 0};
            --charge[ni];
        }
        compact(removed);
    }

    void validate() {
        compute_degree();
        for (int64_t i = 0; i < n; ++i) {
            if (!(impacted[i] && alive[i])) continue;
            if (has_valid(i)) continue;
            bool ok = false;
            for (int h = 1; h <= 4; ++h) ok |= valid(elem[i], charge[i], degree[i] + h);
            if (ok) continue;
            throw Err{8, i, degree[i], charge[i], 0};
        }
    }
};

}  // namespace

extern "C" {

// Returns 0, or the error code (1 leaving atom bonded outside, 2 template missing, 3/4 bond-order rearrangement
// unsupported/ambiguous, 5 no replacement double bond, 6 lone linked atom, 7 amide nitrogen without hydrogen,
// 8 unresolved valence); `err` receives the indices the message needs.
int64_t fj_link_chemistry(int64_t n, int64_t m, const int64_t* rows_in, const int32_t* elem, const int32_t* res, const int32_t* ident,
                          const int32_t* name, int32_t* charge, const uint8_t* finite, const uint8_t* hasnan, const uint8_t* preserve,
                          int64_t ne, const int32_t* e_hyd, const int32_t* e_kind, const int32_t* e_defval, const int32_t* e_upO,
                          const uint8_t* vtab, int64_t cmin, int64_t cspan, int64_t vw, int64_t nl, const int32_t* lpc,
                          const int32_t* pair_of, const int32_t* pair_grp_off, const int32_t* grp_name_off, const int32_t* grp_names,
                          const int32_t* lost, const int32_t* expected, const int32_t* site0, const int32_t* site1,
                          uint8_t* alive_out, int64_t* rows_out, int64_t* nrows_out, int64_t* err) {
    Ctx c;
    c.n = n; c.elem = elem; c.res = res; c.ident = ident; c.name = name; c.finite = finite; c.hasnan = hasnan; c.preserve = preserve;
    c.ne = ne; c.e_hyd = e_hyd; c.e_kind = e_kind; c.e_defval = e_defval; c.e_upO = e_upO;
    c.vtab = vtab; c.cmin = cmin; c.cspan = cspan; c.vw = vw; c.nl = nl; c.lpc = lpc;
    c.pair_of = pair_of; c.pair_grp_off = pair_grp_off; c.grp_name_off = grp_name_off; c.grp_names = grp_names;
    c.lost = lost; c.expected = expected; c.site0 = site0; c.site1 = site1;
    c.charge.assign(charge, charge + n);
    c.rows.resize(m);
    for (int64_t k = 0; k < m; ++k) c.rows[k] = {rows_in[3 * k], rows_in[3 * k + 1], rows_in[3 * k + 2]};
    c.alive.assign(n, 1); c.impacted.assign(n, 0);
    int64_t code = 0;
    try {
        if (!c.inter().empty()) {
            c.remove_leaving();
            c.restore_orders();
            c.resolve_overvalent();
            bool any = false;
            for (int64_t i = 0; i < n; ++i) any |= c.impacted[i] && c.alive[i];
            if (any) { c.link_charges(); c.normalize_amides(); c.validate(); }
        }
    } catch (const Err& e) {
        code = e.code; err[0] = e.a; err[1] = e.b; err[2] = e.c; err[3] = e.d;
    }
    for (int64_t i = 0; i < n; ++i) { alive_out[i] = c.alive[i]; charge[i] = c.charge[i]; }
    *nrows_out = (int64_t)c.rows.size();
    for (size_t k = 0; k < c.rows.size(); ++k) { rows_out[3 * k] = c.rows[k].a; rows_out[3 * k + 1] = c.rows[k].b; rows_out[3 * k + 2] = c.rows[k].t; }
    return code;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Weisfeiler-Lehman graph hash of `aw_ids._wl_key` (3 rounds, blake2b-128 labels): the hex digest of
// str(tuple(seen)); the caller adds the counts to the key.  Colours must be ASCII (the caller checks).
#include <array>
#include <cstring>
#include <string>

namespace {

const uint64_t B2_IV[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                           0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
const uint8_t B2_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};

inline uint64_t rotr64(uint64_t x, int r) { return (x >> r) | (x << (64 - r)); }

void b2_compress(uint64_t h[8], const uint8_t* block, uint64_t t, bool last) {
    uint64_t m[16], v[16];
    for (int i = 0; i < 16; ++i) { uint64_t w = 0; for (int k = 7; k >= 0; --k) w = (w << 8) | block[8 * i + k]; m[i] = w; }
    for (int i = 0; i < 8; ++i) { v[i] = h[i]; v[i + 8] = B2_IV[i]; }
    v[12] ^= t;
    if (last) v[14] = ~v[14];
    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = B2_SIGMA[r];
        auto g = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[b] + x; v[d] = rotr64(v[d] ^ v[a], 32);
            v[c] = v[c] + v[d];     v[b] = rotr64(v[b] ^ v[c], 24);
            v[a] = v[a] + v[b] + y; v[d] = rotr64(v[d] ^ v[a], 16);
            v[c] = v[c] + v[d];     v[b] = rotr64(v[b] ^ v[c], 63);
        };
        g(0, 4, 8, 12, m[s[0]], m[s[1]]); g(1, 5, 9, 13, m[s[2]], m[s[3]]); g(2, 6, 10, 14, m[s[4]], m[s[5]]); g(3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(0, 5, 10, 15, m[s[8]], m[s[9]]); g(1, 6, 11, 12, m[s[10]], m[s[11]]); g(2, 7, 8, 13, m[s[12]], m[s[13]]); g(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

// blake2b with a 16-byte digest, lower-case hex (32 characters)
std::string blake_hex(const std::string& msg) {
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = B2_IV[i];
    h[0] ^= 0x01010000ULL ^ 16ULL;
    const size_t len = msg.size();
    size_t pos = 0;
    uint8_t block[128];
    while (len - pos > 128) { std::memcpy(block, msg.data() + pos, 128); pos += 128; b2_compress(h, block, pos, false); }
    std::memset(block, 0, 128);
    std::memcpy(block, msg.data() + pos, len - pos);
    b2_compress(h, block, len, true);
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 16; ++i) { const uint8_t byte = (h[i / 8] >> (8 * (i % 8))) & 0xff; out += hex[byte >> 4]; out += hex[byte & 15]; }
    return out;
}

}  // namespace

extern "C" {

int64_t fj_wl_hash(int64_t n, const char* colors, const int64_t* color_off, int64_t n_pairs, const int64_t* pairs, char* out) {
    std::vector<std::vector<int64_t>> nbrs(n);
    for (int64_t i = 0; i < n; ++i) nbrs[i].push_back(i);
    for (int64_t k = 0; k < n_pairs; ++k) { nbrs[pairs[2 * k]].push_back(pairs[2 * k + 1]); nbrs[pairs[2 * k + 1]].push_back(pairs[2 * k]); }
    std::vector<std::string> labels(n), next(n);
    for (int64_t i = 0; i < n; ++i) labels[i].assign(colors + color_off[i], colors + color_off[i + 1]);
    std::string seen = "(";
    bool first = true;
    std::vector<std::string> parts;
    for (int round = 0; round < 3; ++round) {
        for (int64_t i = 0; i < n; ++i) {
            parts.clear();
            for (int64_t j : nbrs[i]) parts.push_back(labels[j]);
            std::sort(parts.begin(), parts.end());
            std::string text = labels[i];
            for (const std::string& p : parts) text += p;
            next[i] = blake_hex(text);
        }
        labels.swap(next);
        std::vector<std::string> sorted = labels;
        std::sort(sorted.begin(), sorted.end());
        for (size_t a = 0; a < sorted.size();) {
            size_t b = a;
            while (b < sorted.size() && sorted[b] == sorted[a]) ++b;
            if (!first) seen += ", ";
            first = false;
            seen += "('" + sorted[a] + "', " + std::to_string(b - a) + ")";
            a = b;
        }
    }
    seen += ")";
    const std::string d = blake_hex(seen);
    std::memcpy(out, d.data(), 32);
    return 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// `add_annotations_from_ccd`: fill the charge / stereo / flag columns of each atom from the component template
// where the column is still unset.  Per component: the template's atom names (global name ids, ascending) and its
// column values; per atom: its component and name id.  Columns are int32 [7][n]; column 1 is the stereo code.
extern "C" {

int64_t fj_template_annotations(int64_t n, const int32_t* rcode, const int32_t* name, int64_t nc, const int64_t* off,
                                const int32_t* tid, int64_t ntv, const int32_t* tv, const uint8_t* has, int32_t* cols,
                                const uint8_t* stereo_miss) {
    for (int64_t i = 0; i < n; ++i) {
        const int32_t c = rcode[i];
        if (c < 0) continue;
        const int32_t* lo = tid + off[c];
        const int32_t* hi = tid + off[c + 1];
        const int32_t* it = std::lower_bound(lo, hi, name[i]);
        if (it == hi || *it != name[i]) continue;
        const int64_t p = it - tid;
        for (int a = 0; a < 7; ++a) {
            if (!has[a * nc + c]) continue;
            const int32_t v = cols[a * n + i];
            const bool miss = a == 1 ? stereo_miss[v] != 0 : v == 0;
            if (miss) cols[a * n + i] = tv[a * ntv + p];
        }
    }
    return 0;
}

}  // extern "C"
