/* Fast exact 0-dimensional cubical complex persistent homology (Union-Find elder rule).
 * Bit-identical to `_exact_0d_cubical_persistence_py` in `topo_uncertainty.py`.
 * Compile: gcc -O3 -shared -fPIC _cubical_ph.c -o _cubical_ph.so -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline int32_t uf_find(int32_t *parent, int32_t x) {
    int32_t root = x;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[x] != root) {
        int32_t nxt = parent[x];
        parent[x] = root;
        x = nxt;
    }
    return root;
}

int32_t exact_0d_cubical_persistence_c(
    const float *flat,
    const int32_t *order,
    int32_t h,
    int32_t w,
    int32_t superlevel,
    int32_t exclude_border,
    double *out_lifespans
) {
    const int32_t n = h * w;
    if (n <= 0) {
        return 0;
    }

    int32_t *parent = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    float *birth = (float *)malloc((size_t)n * sizeof(float));
    uint8_t *is_ext = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
    if (!parent || !birth || !is_ext) {
        free(parent);
        free(birth);
        free(is_ext);
        return -1;
    }
    for (int32_t i = 0; i < n; ++i) {
        parent[i] = -1;
    }

    const int32_t use_8 = (!superlevel) && exclude_border;
    int32_t n_spans = 0;
    int32_t nbs[8];
    int32_t roots[8];

    for (int32_t step = 0; step < n; ++step) {
        const int32_t idx = order[step];
        const float val_f = flat[idx];
        const double val = (double)val_f;
        const int32_t r = idx / w;
        const int32_t c = idx - r * w;

        const int32_t on_border = exclude_border && (r == 0 || r == h - 1 || c == 0 || c == w - 1);
        parent[idx] = idx;
        birth[idx] = val_f;
        if (on_border) {
            is_ext[idx] = 1;
        }

        int32_t n_nbs = 0;
        if (r > 0 && parent[idx - w] != -1) nbs[n_nbs++] = idx - w;
        if (r + 1 < h && parent[idx + w] != -1) nbs[n_nbs++] = idx + w;
        if (c > 0 && parent[idx - 1] != -1) nbs[n_nbs++] = idx - 1;
        if (c + 1 < w && parent[idx + 1] != -1) nbs[n_nbs++] = idx + 1;
        if (use_8) {
            if (r > 0 && c > 0 && parent[idx - w - 1] != -1) nbs[n_nbs++] = idx - w - 1;
            if (r > 0 && c + 1 < w && parent[idx - w + 1] != -1) nbs[n_nbs++] = idx - w + 1;
            if (r + 1 < h && c > 0 && parent[idx + w - 1] != -1) nbs[n_nbs++] = idx + w - 1;
            if (r + 1 < h && c + 1 < w && parent[idx + w + 1] != -1) nbs[n_nbs++] = idx + w + 1;
        }
        if (n_nbs == 0) {
            continue;
        }

        int32_t n_roots = 0;
        for (int32_t j = 0; j < n_nbs; ++j) {
            const int32_t rt = uf_find(parent, nbs[j]);
            int32_t dup = 0;
            for (int32_t t = 0; t < n_roots; ++t) {
                if (roots[t] == rt) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                roots[n_roots++] = rt;
            }
        }

        int32_t elder = idx;
        for (int32_t j = 0; j < n_roots; ++j) {
            const int32_t rt = roots[j];
            if (is_ext[rt] && !is_ext[elder]) {
                elder = rt;
            } else if (is_ext[elder] && !is_ext[rt]) {
                continue;
            } else if (superlevel) {
                if (birth[rt] > birth[elder]) {
                    elder = rt;
                }
            } else {
                if (birth[rt] < birth[elder]) {
                    elder = rt;
                }
            }
        }

        for (int32_t j = 0; j <= n_roots; ++j) {
            const int32_t cand = (j < n_roots) ? roots[j] : idx;
            const int32_t rt_c = uf_find(parent, cand);
            if (rt_c == elder) {
                continue;
            }
            if (!is_ext[rt_c]) {
                const double span = fabs((double)birth[rt_c] - val);
                if (span > 1e-4) {
                    out_lifespans[n_spans++] = span;
                }
            }
            parent[rt_c] = elder;
        }
    }

    if (superlevel && !exclude_border) {
        const double top_val = (double)flat[order[0]];
        const double bot_val = (double)flat[order[n - 1]];
        if (top_val - bot_val > 1e-4) {
            out_lifespans[n_spans++] = top_val - bot_val;
        }
    }

    free(parent);
    free(birth);
    free(is_ext);
    return n_spans;
}
