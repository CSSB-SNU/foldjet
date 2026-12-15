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
