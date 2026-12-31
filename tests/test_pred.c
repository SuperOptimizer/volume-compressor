/* Typed chunks with a predictor a block (modes 9 and 10, spec/format.md §15): the
 * predictors and contexts against a plain reading of the spec; round trips for every
 * dtype, exact and within q / 2; every predictor and block mode met; block decode ==
 * full decode; the fallback to modes 7 and 8 and the sizes against them; the golden
 * streams (--regen rewrites them); damaged streams; what an older reader sees. */
#include "../volcomp.h"
#include "check.h"

#define N VOLCOMP_CHUNK_VOXELS
static const volcomp_dtype DTS[] = {VOLCOMP_DTYPE_U16, VOLCOMP_DTYPE_I16, VOLCOMP_DTYPE_U32, VOLCOMP_DTYPE_I32,
                                    VOLCOMP_DTYPE_F32};
static const char *const NAMES[] = {"u8", "u16", "i16", "u32", "i32", "f32"};
static uint8_t *g_enc, *g_old, *g_dec, *g_blk, *g_src;

/* ---- the spec, read plainly ---- */
static uint32_t ref_at(const uint32_t *c, int z, int y, int x) { return c[(z * 16 + (y > 15 ? 15 : y)) * 16 + (x > 15 ? 15 : x)]; }
static uint32_t ref_pred(const uint32_t *c, uint32_t w, uint32_t p, int z, int y, int x) {
  static const int OFF[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
                                 {0, 1, -1}, {1, 0, -1}, {1, -1, 0}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1}};
  static const int W[8][13] = {{16}, {16, 0, 16, 0, -16}, {16, 16, 0, -16}, {0, 16, 16, 0, 0, -16}, {16, 8, 8, -8, -8},
                               {11, 11, 10, -6, -5, -5}, {16, 16, 16, -16, -16, -16, 16},
                               {5, 5, 9, 1, -2, -1, -3, 3, 4, 3, -5, -2, -1}};
  if (p == 0) return z ? ref_at(c, z - 1, y, x) : (y ? ref_at(c, 0, y - 1, x) : (x ? ref_at(c, 0, 0, x - 1) : 1u << (w - 1)));
  const int k = (z > 0) + (y > 0) + (x > 0);
  if (k == 0) return 1u << (w - 1);
  if (k == 1) return ref_at(c, z - (z > 0), y - (y > 0), x - (x > 0));
  if (z == 0) return ref_at(c, 0, y - 1, x) + ref_at(c, 0, y, x - 1) - ref_at(c, 0, y - 1, x - 1);
  if (y == 0) return ref_at(c, z - 1, 0, x) + ref_at(c, z, 0, x - 1) - ref_at(c, z - 1, 0, x - 1);
  if (x == 0) return ref_at(c, z - 1, y, 0) + ref_at(c, z, y - 1, 0) - ref_at(c, z - 1, y - 1, 0);
  const uint32_t a = ref_at(c, z - 1, y, x);
  uint32_t s = 8;
  for (int j = 0; j < 13; j++) s += (uint32_t)W[p][j] * (ref_at(c, z - OFF[j][0], y - OFF[j][1], x - OFF[j][2]) - a);
  return a + (uint32_t)((int32_t)s >> 4);
}
static int32_t ref_unzig(uint32_t u) { return (int32_t)(u >> 1) ^ -(int32_t)(u & 1u); }
static uint32_t ref_model(const uint32_t *u, int z, int y, int x) {
  if (z == 0 && y == 0) return 57;
#define V(z_, y_, x_) \
  ((int)(u[((z_) * 16 + ((y_) < 0 ? 0 : ((y_) > 15 ? 15 : (y_)))) * 16 + ((x_) < 0 ? 0 : ((x_) > 15 ? 15 : (x_)))] < 4095u \
             ? u[((z_) * 16 + ((y_) < 0 ? 0 : ((y_) > 15 ? 15 : (y_)))) * 16 + ((x_) < 0 ? 0 : ((x_) > 15 ? 15 : (x_)))]   \
             : 4095u))
  int s = 0, t = 0, cls = 0;
  if (z) s = 2 * V(z - 1, y, x) + V(z - 1, y, x - 1) + V(z - 1, y, x + 1) + V(z - 1, y - 1, x) + V(z - 1, y + 1, x);
  if (y) s += 2 * V(z, y - 1, x) + V(z, y - 1, x - 1) + V(z, y - 1, x + 1);
  if (!z) s = 5 * s / 2;
  if (!y) s += s / 2 + s / 8;
  if (z) t += ref_unzig((uint32_t)V(z - 1, y, x));
  if (y) t += ref_unzig((uint32_t)V(z, y - 1, x));
#undef V
  int k = 0;
  while ((s + 1) >> (k + 1)) k++;
  if (k) cls = 2 * k - 1 + ((s + 1) >> (k - 1) & 1);
  if (cls < 11) cls += t < 0 ? 30 : (t > 0 ? 41 : 0);
  return (uint32_t)(5 + cls);
}
#if VF_HAVE_AVX2
/* the models of a block's rows from the AVX2 decoder's registers: how many are not the spec's */
__attribute__((noinline)) VF_TARGET_AVX2 static size_t bad_models_avx2(const uint32_t *u) {
  static vp_rows w;
  vp_row b = {_mm256_setzero_si256(), _mm256_setzero_si256()};
  size_t bad = 0;
  for (uint32_t row = 0; row < 256; row++) {
    uint8_t m[16];
    _mm_storeu_si128((__m128i *)m, vp_models_avx2(&w, b, row >> 4, row & 15));
    for (int x = 0; x < 16; x++) bad += row && m[x] != ref_model(u, (int)(row >> 4), (int)(row & 15), x);
    b = vp_finish_avx2(&w, vp_get2(u + row * 16), row >> 4, row & 15);
  }
  return bad;
}
#endif
static void check_reference(void) {
  static uint32_t c[4096], u[4096], back[4096], v[VP_PADDED];
  static uint16_t q[VP_CTX];
  uint32_t r = 9;
  /* fields 6 and 7 pass the bounds of the AVX2 rebuild (VP_NEAR), one all over, one towards the last corner */
  for (int f = 0; f < 8; f++)
    for (uint32_t w = 16; w <= 32; w += 16)
      for (uint32_t p = 0; p < 8; p++) {
        const uint32_t mask = w == 32 ? ~0u : 0xffffu;
        for (uint32_t i = 0; i < 4096; i++) {
          const uint32_t z = i >> 8, y = i >> 4 & 15, x = i & 15, n = vt_rng(&r);
          c[i] = (f == 0 ? n : f == 1 ? 70000 + 31 * z + 77 * y - 50 * x + (n & 3) : f == 2 ? n % 5 * 1000003u
                 : f == 3 ? (n & 1 ? mask : 0) : f == 4 ? z * y * x + (n % 64 == 0 ? n : 0) : f == 5 ? 5 * z + 3 * y + 2 * x
                 : f == 6 ? (mask / 2 + 1) + (n & 0x7fffffu) - 0x400000u
                 : (mask / 2 + 1) + (w == 32 ? 93300u : 730u) * (z + y + x) + n % 100) & mask;
        }
        if (p) {
          vp_pad(c, v);
          vp_residual(v, u, w, p);
        } else {
          vt_residual(c, u, w);
        }
        size_t bad = 0;
        for (int i = 0; i < 4096; i++) {
          const uint32_t d = (c[i] - ref_pred(c, w, p, i >> 8, i >> 4 & 15, i & 15)) & mask;
          const uint32_t z = (d << 1 ^ (d >> (w - 1) ? ~0u : 0u)) & mask;
          bad += u[i] != z;
        }
        CHECK_EQ(bad, 0);
        vp_rebuild(back, u, w, p);
        CHECK(memcmp(back, c, sizeof c) == 0);
        for (uint32_t row = 0; row < 256; row++) {
          uint8_t m[16];
          if (row) vp_ctx_row(q, row >> 4, row & 15, m);
          else memset(m, VP_M_ROW0, sizeof m);
          for (int x = 0; x < 16; x++) bad += m[x] != ref_model(u, (int)(row >> 4), (int)(row & 15), x);
          vp_ctx_put(q, u + row * 16, row >> 4, row & 15);
        }
#if VF_HAVE_AVX2
        if (vf_use_avx2()) bad += bad_models_avx2(u);
#endif
        CHECK_EQ(bad, 0);
      }
  /* a plane leaves nothing under predictors 1..6 but its first element and the lines from it; 7 misses by a
   * sixteenth of the slope along x where its neighbours past the x face are copies */
  for (uint32_t i = 0; i < 4096; i++) c[i] = 0x80000000u + 1000 * (i >> 8) - 700 * (i >> 4 & 15) + 300 * (i & 15);
  vp_pad(c, v);
  for (uint32_t p = 1; p < 8; p++) {
    vp_residual(v, u, 32, p);
    size_t nz = 0;
    for (uint32_t i = 0; i < 4096; i++) nz += u[i] != 0;
    CHECK_EQ(nz, p < 7 ? 45 : 45 + 225); /* 15 on each of the three edges */
  }
}

/* ---- fields ---- */
static double wind(uint32_t z, uint32_t y, uint32_t x) {
  const double dy = y + 60.0 - 0.3 * z, dx = x - 40.0;
  return 4.0 + sqrt(dy * dy + dx * dx) / 30.0 + 0.15 * sin(0.09 * z + 3.0 * atan2(dy, dx)) + 0.05 * sin(0.21 * x + 0.13 * y);
}
static void put(void *buf, volcomp_dtype dt, size_t i, double v) {
  uint8_t *p = (uint8_t *)buf + i * volcomp_dtype_size(dt);
  if (dt == VOLCOMP_DTYPE_F32) {
    const float f = (float)v;
    memcpy(p, &f, 4);
  } else {
    const uint32_t k = (uint32_t)(int64_t)llround(v);
    const uint16_t h = (uint16_t)k;
    if (volcomp_dtype_size(dt) == 2) memcpy(p, &h, 2);
    else memcpy(p, &k, 4);
  }
}
static double get(const void *buf, volcomp_dtype dt, size_t i) {
  const uint8_t *p = (const uint8_t *)buf + i * volcomp_dtype_size(dt);
  uint32_t k = 0;
  uint16_t h = 0;
  float f;
  memcpy(volcomp_dtype_size(dt) == 2 ? (void *)&h : (void *)&k, p, volcomp_dtype_size(dt));
  switch (dt) {
  case VOLCOMP_DTYPE_U16: return h;
  case VOLCOMP_DTYPE_I16: return (int16_t)h;
  case VOLCOMP_DTYPE_U32: return k;
  case VOLCOMP_DTYPE_I32: return (int32_t)k;
  default: memcpy(&f, &k, 4); return (double)f;
  }
}
enum { WIND, NOISE, EXTREME, MIXED, FLAT, IDS, NFIELD };
/* MIXED: flat, stepped, smooth, sloping and noisy layers, so every block mode is met */
static void field(void *v, volcomp_dtype dt, int f, uint32_t seed) {
  uint32_t r = seed | 1u;
  const double lo = dt == VOLCOMP_DTYPE_U16 || dt == VOLCOMP_DTYPE_U32 ? 0.0 : (dt == VOLCOMP_DTYPE_I16 ? -32768.0 : -2147483648.0);
  const double hi = dt == VOLCOMP_DTYPE_U16 ? 65535.0 : (dt == VOLCOMP_DTYPE_I16 ? 32767.0 : (dt == VOLCOMP_DTYPE_U32 ? 4294967295.0 : 2147483647.0));
  for (uint32_t z = 0; z < 128; z++)
    for (uint32_t y = 0; y < 128; y++)
      for (uint32_t x = 0; x < 128; x++) {
        const size_t i = ((size_t)z * 128 + y) * 128 + x;
        const uint32_t n = vt_rng(&r);
        double s;
        if (f == WIND) s = wind(z, y, x) * (dt == VOLCOMP_DTYPE_F32 ? 1.0 : 256.0);
        else if (f == EXTREME) s = z < 32 ? (z & 4 ? hi : lo) : (z < 64 ? (i & 1 ? hi : lo) : (z < 96 ? (n % 3 ? (double)(i & 1023) : (i & 2 ? hi : lo)) : (n & 1 ? hi : 0.0)));
        else if (f == FLAT) s = 77.0;
        else if (f == IDS) s = floor(wind(z, y, x)) * 1009.0;
        else if (z < 32) s = 500.0;
        else if (z < 48) s = 400.0 * floor(wind(z, y, x) * 2.0);
        else if (z < 80) s = wind(z, y, x) * 256.0 + n % 3;
        else if (z < 112) s = 9000.0 + 40.0 * z - 33.0 * y + 12.0 * x;
        else s = n & 0x7fff;
        put(v, dt, i, s);
        if (f == NOISE) memcpy((uint8_t *)v + i * volcomp_dtype_size(dt), &n, volcomp_dtype_size(dt));
      }
}

static void check_blocks(size_t n, volcomp_dtype dt, uint32_t nb) {
  const size_t es = volcomp_dtype_size(dt);
  size_t bad = 0;
  for (uint32_t k = 0; k < nb; k++) {
    const uint32_t b = nb == 512 ? k : k * 167u % 512u, bz = b >> 6, by = b >> 3 & 7, bx = b & 7;
    CHECK_EQ(volcomp_decode_block_typed(g_enc, n, bz, by, bx, g_blk, 4096 * es, dt), VOLCOMP_OK);
    for (uint32_t i = 0; i < 256; i++)
      bad += memcmp(g_blk + i * 16 * es, g_dec + (((size_t)(bz * 16 + (i >> 4)) * 128 + by * 16 + (i & 15)) * 128 + bx * 16) * es, 16 * es) != 0;
  }
  CHECK_EQ(bad, 0);
}
/* round trip at q: exact, or within q / 2; the header calls; the size, and that of volcomp_encode_typed */
static size_t rt(volcomp_dtype dt, float q, uint32_t nb, size_t *old) {
  const size_t es = volcomp_dtype_size(dt);
  size_t n = 0;
  CHECK_EQ(volcomp_encode_typed_pred(g_src, dt, q, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_OK);
  CHECK_EQ(volcomp_encode_typed(g_src, dt, q, g_old, VOLCOMP_TYPED_ENCODE_BOUND, old), VOLCOMP_OK);
  CHECK(n <= volcomp_typed_encode_bound(dt));
  const uint32_t m = g_enc[5];
  const bool exact = m == VLL_MODE_TYPED || m == VLL_MODE_PRED;
  CHECK(exact || m == VLL_MODE_TYPED_Q || m == VLL_MODE_PRED_Q);
  if (m < VLL_MODE_PRED) CHECK(n == *old && !memcmp(g_enc, g_old, n)); /* the fallback is volcomp_encode_typed's stream */
  bool ll = !exact;
  float sq = -1.0f, oq = -1.0f;
  volcomp_dtype got = VOLCOMP_DTYPE_U8;
  CHECK_EQ(volcomp_is_lossless(g_enc, n, &ll), VOLCOMP_OK);
  CHECK_EQ(ll, exact);
  CHECK_EQ(volcomp_stream_q(g_enc, n, &sq), VOLCOMP_OK);
  CHECK_EQ(volcomp_stream_q(g_old, *old, &oq), VOLCOMP_OK);
  CHECK(sq == oq);
  CHECK_EQ(volcomp_chunk_dtype(g_enc, n, &got), VOLCOMP_OK);
  CHECK_EQ(got, dt);
  CHECK_EQ(volcomp_decode_typed(g_enc, n, g_dec, N * es, dt), VOLCOMP_OK);
  if (exact) CHECK(memcmp(g_dec, g_src, N * es) == 0);
  size_t bad = 0;
  for (size_t i = 0; !exact && i < N; i++) bad += !(fabs(get(g_src, dt, i) - get(g_dec, dt, i)) <= 0.5 * (double)q);
  CHECK_EQ(bad, 0);
  check_blocks(n, dt, nb);
  return n;
}

static uint8_t *readf(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  uint8_t *b = (uint8_t *)malloc(VOLCOMP_TYPED_ENCODE_BOUND);
  *n = f && b ? fread(b, 1, VOLCOMP_TYPED_ENCODE_BOUND, f) : 0;
  if (f) fclose(f);
  return b;
}
static void golden(const char *path, volcomp_dtype dt, float q, bool regen) {
  const size_t es = volcomp_dtype_size(dt);
  size_t n = 0, gn = 0;
  CHECK_EQ(volcomp_encode_typed_pred(g_src, dt, q, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_OK);
  CHECK_EQ(g_enc[5], q > 0 ? VLL_MODE_PRED_Q : VLL_MODE_PRED);
  if (regen) {
    FILE *f = fopen(path, "wb");
    CHECK(f && fwrite(g_enc, 1, n, f) == n);
    if (f) fclose(f);
  }
  uint8_t *ge = readf(path, &gn);
  CHECK(ge && gn == n && memcmp(ge, g_enc, n) == 0);
  CHECK(ge && volcomp_decode_typed(ge, gn, g_dec, N * es, dt) == VOLCOMP_OK);
  size_t bad = 0;
  for (size_t i = 0; i < N; i++) bad += !(fabs(get(g_src, dt, i) - get(g_dec, dt, i)) <= 0.5 * (double)q);
  CHECK_EQ(bad, 0);
  printf("golden %s: %zu bytes\n", path, n);
  free(ge);
}

int main(int argc, char **argv) {
  const bool regen = argc > 1 && !strcmp(argv[1], "--regen");
  g_enc = (uint8_t *)malloc(VOLCOMP_TYPED_ENCODE_BOUND + 1);
  g_old = (uint8_t *)malloc(VOLCOMP_TYPED_ENCODE_BOUND + 1);
  g_dec = (uint8_t *)malloc(N * 4);
  g_src = (uint8_t *)malloc(N * 4);
  g_blk = (uint8_t *)malloc(4096 * 4);
  if (!g_enc || !g_old || !g_dec || !g_src || !g_blk) return 1;
  check_reference();

  /* ---- round trips ---- */
  static const char *const FN[] = {"winding", "noise", "extreme", "mixed", "flat", "ids"};
  size_t old, n;
  for (size_t d = 0; d < 5; d++)
    for (int f = 0; f < NFIELD; f++) {
      const volcomp_dtype dt = DTS[d];
      field(g_src, dt, f, 5u + (uint32_t)d);
      n = rt(dt, 0.0f, f == MIXED ? 512 : 24, &old);
      printf("%s %-8s exact %8zu bytes, volcomp_encode_typed %8zu, mode %d\n", NAMES[dt], FN[f], n, old, g_enc[5]);
      CHECK(n <= old + old / 50);
      if (f == WIND || f == MIXED) CHECK_EQ(g_enc[5], VLL_MODE_PRED);
      if (f == WIND) CHECK(n * 5 < old * 4);
      if (f == NOISE) CHECK_EQ(n, volcomp_typed_encode_bound(dt)); /* mode 7's RAW form */
      if (f == FLAT) CHECK_EQ(n, 10 + volcomp_dtype_size(dt));      /* mode 7's CONST form */
      static const float QS[] = {1.5f, 2.0f, 7.5f, 64.0f, 5000.0f, 1e9f};
      for (size_t k = 0; k < 6; k++) {
        const float q = f == WIND && dt == VOLCOMP_DTYPE_F32 ? QS[k] / 512.0f : QS[k];
        if (dt == VOLCOMP_DTYPE_F32 && f == NOISE) continue; /* NaNs: below */
        n = rt(dt, q, 6, &old);
        CHECK(n <= old + old / 8);
        if (f == WIND && k == 1) CHECK_EQ(g_enc[5], VLL_MODE_PRED_Q);
      }
    }
  { /* NaNs, infinities and -0 keep their bits, whatever q */
    field(g_src, VOLCOMP_DTYPE_F32, WIND, 1);
    static const uint32_t SP[] = {0x7fc01234u, 0xffc00000u, 0x7f800001u, 0x80000000u, 0x7f800000u, 0xff800000u, 1u};
    for (size_t i = 0; i < 7; i++) memcpy(g_src + 4 * (i * 270001 + 5), &SP[i], 4);
    for (float q = 0.0f; q < 1.0f; q += 0.5f) {
      CHECK_EQ(volcomp_encode_typed_pred(g_src, VOLCOMP_DTYPE_F32, q, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_OK);
      CHECK_EQ(g_enc[5], VLL_MODE_PRED);
      CHECK_EQ(volcomp_decode_typed(g_enc, n, g_dec, N * 4, VOLCOMP_DTYPE_F32), VOLCOMP_OK);
      CHECK(memcmp(g_dec, g_src, N * 4) == 0);
    }
  }
  { /* blocks sloping each their own way: every predictor is taken by some block */
    uint32_t r = 3, seen = 0;
    int32_t *v = (int32_t *)(void *)g_src;
    static uint32_t c[4096], u[4096], t[4096], p[VP_PADDED];
    for (uint32_t b = 0; b < 512; b++) {
      const uint32_t k = b % 8;
      for (uint32_t i = 0; i < 4096; i++) { /* a field predictor k alone foretells, and a little noise */
        const uint32_t e = vt_rng(&r) % 97 == 0;
        c[i] = ref_pred(c, 32, k, (int)(i >> 8), (int)(i >> 4 & 15), (int)(i & 15)) + e * (vt_rng(&r) % 41u - 20u);
        v[((size_t)((b >> 6) * 16 + (i >> 8)) * 128 + (b >> 3 & 7) * 16 + (i >> 4 & 15)) * 128 + (b & 7) * 16 + (i & 15)] = (int32_t)(c[i] ^ 0x80000000u);
      }
      vt_residual(c, u, 32);
      uint64_t best = vp_cost(u);
      uint32_t pr = 0;
      vp_pad(c, p);
      for (uint32_t j = 1; j < 8; j++) {
        vp_residual(p, t, 32, j);
        if (vp_cost(t) < best) best = vp_cost(t), pr = j;
      }
      seen |= 1u << pr;
    }
    CHECK_EQ(seen, 255);
    n = rt(VOLCOMP_DTYPE_I32, 0.0f, 512, &old);
    CHECK_EQ(g_enc[5], VLL_MODE_PRED);
    CHECK(n * 2 < old);
  }

  /* ---- golden streams: frozen, the coder is integers only ---- */
  field(g_src, VOLCOMP_DTYPE_I32, MIXED, 41);
  for (size_t i = N / 8 * 7; i < N; i++) memcpy(g_src + 4 * i, g_src + 4 * (i - N / 8), 4); /* keep it small: */
  { /* one block of noise is enough */
    uint32_t r = 17;
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t t[16];
      for (int x = 0; x < 16; x++) t[x] = vt_rng(&r);
      memcpy(g_src + 4 * (((size_t)(112 + (i >> 4)) * 128 + (i & 15)) * 128), t, sizeof t);
    }
  }
  golden("tests/golden/pred_i32.volc", VOLCOMP_DTYPE_I32, 0.0f, regen);
  field(g_src, VOLCOMP_DTYPE_F32, WIND, 1);
  golden("tests/golden/pred_f32_q.volc", VOLCOMP_DTYPE_F32, 0.02f, regen);

  /* ---- arguments: volcomp_encode_typed's ---- */
  field(g_src, VOLCOMP_DTYPE_U16, WIND, 1);
  CHECK_EQ(volcomp_encode_typed_pred(NULL, VOLCOMP_DTYPE_U16, 0.0f, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_encode_typed_pred(g_src, (volcomp_dtype)6, 0.0f, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_encode_typed_pred(g_src, VOLCOMP_DTYPE_U16, NAN, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_ERR_ARG);
  CHECK_EQ(volcomp_encode_typed_pred(g_src, VOLCOMP_DTYPE_U16, 0.0f, g_enc, 1000, &n), VOLCOMP_ERR_SHORT_BUF);
  CHECK_EQ(volcomp_encode_typed_pred(g_src, VOLCOMP_DTYPE_U8, 0.0f, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_OK);
  CHECK(g_enc[5] <= VLL_MODE_CONST); /* u8: the u8 lossless mode, as volcomp_encode_typed has it */

  /* ---- damaged streams ---- */
  static const struct { volcomp_dtype dt; float q; int f; } CS[] = {
      {VOLCOMP_DTYPE_I32, 0.0f, WIND}, {VOLCOMP_DTYPE_U16, 0.0f, MIXED}, {VOLCOMP_DTYPE_F32, 0.01f, WIND}, {VOLCOMP_DTYPE_I32, 3.0f, MIXED}};
  for (size_t k = 0; k < 4; k++) {
    const volcomp_dtype dt = CS[k].dt;
    const size_t es = volcomp_dtype_size(dt);
    field(g_src, dt, CS[k].f, 8);
    CHECK_EQ(volcomp_encode_typed_pred(g_src, dt, CS[k].q, g_enc, VOLCOMP_TYPED_ENCODE_BOUND, &n), VOLCOMP_OK);
    CHECK(g_enc[5] >= VLL_MODE_PRED);
    memcpy(g_old, g_enc, n);
    size_t taken = 0;
    for (size_t cut = 0; cut < n; cut += cut < 64 ? 1 : n / 61 + 1) taken += volcomp_decode_typed(g_old, cut, g_dec, N * es, dt) == VOLCOMP_OK;
    CHECK_EQ(taken, 0);
    g_old[n] = 0;
    CHECK_EQ(volcomp_decode_typed(g_old, n + 1, g_dec, N * es, dt), VOLCOMP_ERR_CORRUPT);
    for (uint8_t form = 1; form < 4; form++) { /* CONST and RAW are modes 7 and 8's */
      g_old[9] = form;
      CHECK_EQ(volcomp_decode_typed(g_old, n, g_dec, N * es, dt), VOLCOMP_ERR_CORRUPT);
    }
    g_old[9] = 0;
    g_old[5] = (uint8_t)(g_enc[5] - 2); /* named mode 7 or 8, it does not parse: another number of tables */
    CHECK_EQ(volcomp_decode_typed(g_old, n, g_dec, N * es, dt), VOLCOMP_ERR_CORRUPT);
    CHECK_EQ(volcomp_decode(g_enc, n, g_dec, N), VOLCOMP_ERR_ARG); /* the u8 calls refuse it */
    uint32_t r = 77;
    for (int i = 0; i < 80; i++) { /* no crash, no read outside (sanitizers) */
      memcpy(g_old, g_enc, n);
      g_old[10 + vt_rng(&r) % (i & 1 ? 600u : (uint32_t)n - 10u)] ^= (uint8_t)(1u << vt_rng(&r) % 8u);
      (void)volcomp_decode_typed(g_old, n, g_dec, N * es, dt);
      (void)volcomp_decode_block_typed(g_old, n, vt_rng(&r) & 7, vt_rng(&r) & 7, vt_rng(&r) & 7, g_blk, 4096 * es, dt);
    }
  }
  free(g_enc), free(g_old), free(g_dec), free(g_src), free(g_blk);
  TEST_END();
}
