/* Label chunks (mode 11, spec/format.md §16): exact round trips on regions, planes,
 * flags, noise and extremes, block decode == full decode, a second decoder written
 * plainly from the spec, the fallback to volcomp_encode's lossless stream, the golden
 * stream (--regen rewrites it), arguments and damaged streams. */
#include "../volcomp.h"
#include "check.h"

#define N VOLCOMP_CHUNK_VOXELS
#define BOUND (8u + (size_t)N)
static uint8_t g_src[N], g_dec[N], g_ref[N], g_enc[BOUND + 1], g_old[BOUND + 1], g_blk[4096];

/* ---- the spec, read plainly ---- */
typedef struct ref_rc { const uint8_t *p; size_t n, pos; uint32_t range, code; bool over; } ref_rc;
static uint32_t ref_bit(ref_rc *d, uint32_t *p, uint32_t *age) {
  const uint32_t a = *age, s = a < 2 ? 1 : (a < 5 ? 2 : (a < 11 ? 3 : (a < 22 ? 4 : (a < 44 ? 5 : 6))));
  const uint32_t bound = (d->range >> 12) * (*p / 16 | 1u), b = d->code >= bound;
  if (b) d->code -= bound, d->range -= bound, *p -= *p >> s;
  else d->range = bound, *p += (65535u - *p) >> s;
  ++*age;
  while (d->range < 1u << 24) {
    d->range <<= 8;
    d->code = d->code << 8 | (d->pos < d->n ? d->p[d->pos] : 0u);
    d->over |= d->pos++ >= d->n;
  }
  return b;
}
static uint32_t ref_at(const uint8_t *g, int z, int y, int x) {
  return z < 0 || y < 0 || y > 127 || x < 0 || x > 127 ? 0u : g[(z * 128 + y) * 128 + x];
}
static uint32_t ref_hash(uint32_t a) { return (uint32_t)(((uint64_t)a * 0x9e3779b1u) % (1ull << 32) >> 16); }
static bool ref_decode(const uint8_t *in, size_t n, uint8_t *out) {
  static uint32_t p[3][65536], age[3][65536];
  static uint8_t g[N];
  for (int t = 0; t < 3; t++)
    for (int i = 0; i < 65536; i++) p[t][i] = 32768, age[t][i] = 0;
  const uint32_t np = in[8] + 1u;
  uint32_t nb = 0;
  while (1u << nb < np) nb++;
  ref_rc d = {in + 9 + np, n - 9 - np, 5, ~0u, 0, false};
  if (d.n < 5 || d.p[0]) return false;
  for (int i = 1; i < 5; i++) d.code = d.code << 8 | d.p[i];
  for (int z = 0; z < 128; z++)
    for (int y = 0; y < 128; y++)
      for (int x = 0; x < 128; x++) {
        /* one plane back is one row back in the first plane */
#define BACK(dx) (z ? ref_at(g, z - 1, y, x + (dx)) : ref_at(g, z, y - 1, x + (dx)))
        const uint32_t r = BACK(0);
        const uint32_t nbr[12] = {ref_at(g, z, y, x - 1), ref_at(g, z, y - 1, x), r, ref_at(g, z, y - 1, x - 1), BACK(-1),
                                  ref_at(g, z - 1, y - 1, x), ref_at(g, z, y, x - 2), ref_at(g, z, y - 2, x), ref_at(g, z - 2, y, x),
                                  ref_at(g, z, y - 1, x + 1), BACK(1), ref_at(g, z - 1, y + 1, x)};
        static const int ORDER[11] = {0, 1, 9, 10, 11, 3, 4, 5, 6, 7, 8};
        uint32_t c = 0, v = r;
        for (int j = 0; j < 12; j++) c |= (uint32_t)(j != 2 && nbr[j] == r) << j;
        if (ref_bit(&d, &p[0][c], &age[0][c])) {
          uint32_t s[2], ns = 0;
          for (int j = 0; j < 11 && ns < 2; j++) {
            const uint32_t l = nbr[ORDER[j]];
            if (l != r && (ns == 0 || l != s[0])) s[ns++] = l;
          }
          bool found = false;
          for (uint32_t k = 0; k < ns && !found; k++) {
            uint32_t h = (s[0] << 16 | r << 8 | s[1 % (ns ? ns : 1)]) + (1u << 24);
            if (k == 0) {
              uint32_t m = 0;
              for (int j = 0; j < 6; j++) m |= (uint32_t)(nbr[ORDER[j]] == s[0]) << j;
              h = (m << 16 | r << 8 | s[0]) + 1u;
            }
            h = ref_hash(h);
            found = !ref_bit(&d, &p[1][h], &age[1][h]);
            v = s[k];
          }
          if (!found) {
            uint32_t node = 1;
            for (uint32_t j = 0; j < nb; j++) {
              const uint32_t h = ref_hash(node << 8 | r);
              node = 2 * node + ref_bit(&d, &p[2][h], &age[2][h]);
            }
            v = node - (1u << nb);
          }
        }
        if (v >= np) return false;
        g[(z * 128 + y) * 128 + x] = (uint8_t)v;
      }
  for (size_t i = 0; i < N; i++) out[i] = in[9 + g[i]];
  return !d.over && d.pos == d.n;
}

/* round trip of g_src; the mode it took; its size and that of volcomp_encode at q = 0 */
static size_t rt(const char *name, uint32_t nb) {
  size_t n = 0, old = 0;
  CHECK_EQ(volcomp_labels_encode(g_src, g_enc, BOUND, &n), VOLCOMP_OK);
  CHECK_EQ(volcomp_encode(g_src, VOLCOMP_Q_LOSSLESS, g_old, BOUND, &old), VOLCOMP_OK);
  CHECK(g_old[5] <= VLL_MODE_CONST); /* q = 0 never writes mode 11: older readers read it */
  CHECK(n <= BOUND);
  if (g_enc[5] != VLL_MODE_LABELS) CHECK(n == old && memcmp(g_enc, g_old, n) == 0);
  bool ll = false;
  float q = -1.0f;
  volcomp_dtype dt = VOLCOMP_DTYPE_F32;
  uint32_t dim;
  CHECK_EQ(volcomp_is_lossless(g_enc, n, &ll), VOLCOMP_OK);
  CHECK(ll);
  CHECK_EQ(volcomp_stream_q(g_enc, n, &q), VOLCOMP_OK);
  CHECK(q == 0.0f);
  CHECK_EQ(volcomp_chunk_dtype(g_enc, n, &dt), VOLCOMP_OK);
  CHECK_EQ(dt, VOLCOMP_DTYPE_U8);
  CHECK_EQ(volcomp_mask_info(g_enc, n, &dim), VOLCOMP_ERR_ARG);
  memset(g_dec, 0xa5, N);
  CHECK_EQ(volcomp_decode(g_enc, n, g_dec, N), VOLCOMP_OK);
  CHECK(memcmp(g_dec, g_src, N) == 0);
  if (g_enc[5] == VLL_MODE_LABELS) CHECK(ref_decode(g_enc, n, g_ref) && memcmp(g_ref, g_src, N) == 0);
  size_t bad = 0;
  for (uint32_t k = 0; k < nb; k++) {
    const uint32_t b = nb == 512 ? k : k * 167u % 512u, bz = b >> 6, by = b >> 3 & 7, bx = b & 7;
    CHECK_EQ(volcomp_decode_block(g_enc, n, bz, by, bx, g_blk, 4096), VOLCOMP_OK);
    for (uint32_t i = 0; i < 256; i++)
      bad += memcmp(g_blk + i * 16, g_src + ((size_t)(bz * 16 + (i >> 4)) * 128 + by * 16 + (i & 15)) * 128 + bx * 16, 16) != 0;
  }
  CHECK_EQ(bad, 0);
  printf("%-14s mode %2d %8zu bytes (%.4f bits a voxel), q = 0 %8zu\n", name, g_enc[5], n, 8.0 * (double)n / N, old);
  return n;
}
#define EACH(expr)                                                                                 \
  for (uint32_t i = 0; i < N; i++) {                                                               \
    const uint32_t z = i >> 14, y = i >> 7 & 127, x = i & 127, r = vt_rng(&seed);                  \
    (void)z, (void)y, (void)x, (void)r;                                                            \
    g_src[i] = (uint8_t)(expr);                                                                    \
  }
/* sheets around an axis: regions of 6 kinds, with flags on some of them */
static uint32_t sheet(uint32_t z, uint32_t y, uint32_t x, uint32_t r) {
  const double dy = y + 60.0 - 0.3 * z, dx = x - 40.0, w = sqrt(dy * dy + dx * dx) / 11.0 + 0.4 * sin(0.09 * z + 0.05 * x);
  const uint32_t k = (uint32_t)w, in = w - k < 0.45;
  return (k > 11 ? 5u : (in ? k % 3u : 3u + (k & 1u))) | (z + x > 150 ? 16u : 0u) | (r % 211u == 0 ? 64u : 0u) | (in && y > 90 ? 128u : 0u);
}

int main(int argc, char **argv) {
  const bool regen = argc > 1 && !strcmp(argv[1], "--regen");
  uint32_t seed = 1;
  size_t n;

  EACH(sheet(z, y, x, r));
  n = rt("sheets", 512);
  CHECK_EQ(g_enc[5], VLL_MODE_LABELS);
  CHECK(8 * n < N / 2); /* under half a bit */
  if (regen) {
    FILE *f = fopen("tests/golden/labels.volc", "wb");
    CHECK(f && fwrite(g_enc, 1, n, f) == n);
    if (f) fclose(f);
  }
  {
    FILE *f = fopen("tests/golden/labels.volc", "rb");
    CHECK(f != NULL);
    const size_t gn = f ? fread(g_old, 1, BOUND, f) : 0;
    if (f) fclose(f);
    CHECK(gn == n && memcmp(g_old, g_enc, n) == 0); /* the stream is frozen */
    CHECK_EQ(volcomp_decode(g_old, gn, g_dec, N), VOLCOMP_OK);
    CHECK(memcmp(g_dec, g_src, N) == 0);
  }

  EACH(9);
  CHECK_EQ(rt("one label", 8), 9); /* the CONST chunk */
  EACH(i == 1234567 ? 9 : 5);
  CHECK(rt("one voxel", 512) < 400);
  EACH(i == N - 1 ? 255 : 0);
  CHECK(rt("last voxel", 16) < 400);
  EACH(i == 0);
  CHECK(rt("first voxel", 16) < 400);
  EACH((x ^ y ^ z) & 1);
  CHECK(rt("checker", 16) < 1000);
  EACH(z & 1);
  CHECK(rt("planes", 16) < 1000);
  EACH(x);
  CHECK(rt("columns", 16) < 1000);
  EACH((z / 9 * 37 + y / 11 * 5 + x / 7 * 91) & 255);
  CHECK(rt("256 labels", 16) < 60000);
  CHECK(g_enc[8] == 255 || g_enc[5] != VLL_MODE_LABELS);
  EACH(r % 1000 ? 0 : r >> 11);
  CHECK(rt("salt", 16) < 12000);
  EACH(r & 1);
  CHECK(rt("noise 2", 16) < N / 8 + N / 400); /* a bit, and learning */
  EACH(r & 7);
  rt("noise 8", 16);
  CHECK_EQ(g_enc[5], VLL_MODE_CODED); /* past 2 bits: §10 */
  EACH(r >> 9);
  CHECK_EQ(rt("noise 256", 16), BOUND);
  EACH(z < 40 ? 7 : (z < 80 ? (r >> 9) : 3)); /* noise between two regions: many labels, still coded or not, exact */
  rt("noisy layer", 512);
  vt_synth_chunk(g_src, 7);
  rt("ct", 16);

  /* arguments and short buffers */
  EACH(sheet(z, y, x, r));
  CHECK_EQ(volcomp_labels_encode(NULL, g_enc, BOUND, &n), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_labels_encode(g_src, NULL, BOUND, &n), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_labels_encode(g_src, g_enc, BOUND, NULL), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_labels_encode(g_src, g_enc, 7, &n), VOLCOMP_ERR_SHORT_BUF);
  CHECK_EQ(volcomp_labels_encode(g_src, g_enc, 5000, &n), VOLCOMP_ERR_SHORT_BUF);
  CHECK_EQ(volcomp_labels_encode(g_src, g_enc, BOUND, &n), VOLCOMP_OK);
  CHECK_EQ(volcomp_decode(g_enc, n, g_dec, N - 1), VOLCOMP_ERR_SHORT_BUF);
  CHECK_EQ(volcomp_decode_block(g_enc, n, 8, 0, 0, g_blk, 4096), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_decode_typed(g_enc, n, g_dec, N, VOLCOMP_DTYPE_U8), VOLCOMP_OK);
  CHECK(memcmp(g_dec, g_src, N) == 0);
  {
    size_t m = 0;
    CHECK_EQ(volcomp_labels_encode(g_src, g_old, n, &m), VOLCOMP_OK); /* its exact size is enough */
    CHECK_EQ(m, n);
  }

  /* damaged streams: every cut and a byte more are refused; header, list and coded bytes */
  const size_t hn = 9u + g_enc[8] + 1u;
  memcpy(g_old, g_enc, n);
  size_t taken = 0;
  for (size_t cut = 0; cut < n; cut += cut < 200 ? 1 : n / 61 + 1) taken += volcomp_decode(g_old, cut, g_dec, N) == VOLCOMP_OK;
  CHECK_EQ(taken, 0);
  g_old[n] = 0;
  CHECK_EQ(volcomp_decode(g_old, n + 1, g_dec, N), VOLCOMP_ERR_CORRUPT);
  static const struct { uint32_t at, by; } BAD[] = {{5, 12}, {6, 1}, {7, 1}, {8, 0}, {10, 0}, {11, 255}};
  for (size_t k = 0; k < 6; k++) { /* unknown mode, q_raw, a single label, labels out of order */
    memcpy(g_old, g_enc, n);
    g_old[BAD[k].at] = (uint8_t)BAD[k].by;
    CHECK_EQ(volcomp_decode(g_old, n, g_dec, N), VOLCOMP_ERR_CORRUPT);
    CHECK_EQ(volcomp_decode_block(g_old, n, 0, 0, 0, g_blk, 4096), VOLCOMP_ERR_CORRUPT);
  }
  memcpy(g_old, g_enc, n);
  g_old[hn] = 1; /* the range coder's first byte is 0 */
  CHECK_EQ(volcomp_decode(g_old, n, g_dec, N), VOLCOMP_ERR_CORRUPT);
  uint32_t r = 5;
  for (int i = 0; i < 60; i++) { /* no crash, no read outside (sanitizers) */
    memcpy(g_old, g_enc, n);
    g_old[8 + vt_rng(&r) % (i & 1 ? 200u : (uint32_t)n - 8u)] ^= (uint8_t)(1u << vt_rng(&r) % 8u);
    (void)volcomp_decode(g_old, n, g_dec, N);
    (void)volcomp_decode_block(g_old, n, vt_rng(&r) & 7, 1, 2, g_blk, 4096);
  }
  TEST_END();
}
