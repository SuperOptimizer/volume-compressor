/* Round-trip fuzzer for typed chunks (spec/format.md §14 and §15): sloping fields with the
 * input's bytes on them, any dtype and step, must come back exactly or within q / 2 from
 * both encoders, within the bound, whole and by the block; then the stream, damaged where
 * the input says, must not crash the decoder. */
#include "../volcomp.h"

#include <stdlib.h>
#include <string.h>

static double value(const uint8_t *p, volcomp_dtype dt) {
  uint16_t h;
  uint32_t k;
  float f;
  memcpy(&h, p, 2);
  if (dt == VOLCOMP_DTYPE_U16) return h;
  if (dt == VOLCOMP_DTYPE_I16) return (int16_t)h;
  memcpy(&k, p, 4);
  memcpy(&f, p, 4);
  return dt == VOLCOMP_DTYPE_U32 ? k : (dt == VOLCOMP_DTYPE_I32 ? (int32_t)k : (double)f);
}
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  static uint8_t *src, *dec, *enc, blk[4 * 4096];
  if (!src) src = malloc(4 * VOLCOMP_CHUNK_VOXELS);
  if (!dec) dec = malloc(4 * VOLCOMP_CHUNK_VOXELS);
  if (!enc) enc = malloc(VOLCOMP_TYPED_ENCODE_BOUND);
  if (size < 16) return 0;
  const volcomp_dtype dt = (volcomp_dtype)(1 + data[0] % 5u);
  const size_t es = volcomp_dtype_size(dt), p = size - 12;
  const int32_t gz = (int8_t)data[1], gy = (int8_t)data[2], gx = (int8_t)data[3];
  const uint32_t up = data[4] % 25u, every = 1u + data[5], coarse = data[6] % 6u, b = data[7] | (data[8] & 1u) << 8;
  static const float QS[] = {0.0f, 0.0f, 2.0f, 5.5f, 64.0f, 0.01f, 1e6f, 3e9f};
  const float q = QS[data[9] % 8u];
  for (uint32_t i = 0; i < VOLCOMP_CHUNK_VOXELS; i++) {
    const int32_t z = (int32_t)(i >> 14), y = (int32_t)(i >> 7 & 127), x = (int32_t)(i & 127);
    uint32_t v = (uint32_t)(gz * z + gy * y + gx * x) << up;
    if (i % every == 0) v += (uint32_t)data[12 + (i >> coarse) % p] << (data[10] % 25u);
    if (dt == VOLCOMP_DTYPE_F32 && !(data[8] & 2)) {
      const float f = (float)(int32_t)v / 1024.0f;
      memcpy(&v, &f, 4);
    }
    memcpy(src + i * es, &v, es); /* the low half for 16 bits (little-endian hosts) */
  }
  for (int pred = 0; pred < 2; pred++) {
    size_t n;
    const volcomp_status st = pred ? volcomp_encode_typed_pred(src, dt, q, enc, VOLCOMP_TYPED_ENCODE_BOUND, &n)
                                   : volcomp_encode_typed(src, dt, q, enc, VOLCOMP_TYPED_ENCODE_BOUND, &n);
    bool exact = false;
    if (st != VOLCOMP_OK || n > volcomp_typed_encode_bound(dt)) abort();
    if (volcomp_is_lossless(enc, n, &exact) != VOLCOMP_OK || (q == 0.0f && !exact)) abort();
    if (volcomp_decode_typed(enc, n, dec, 4 * VOLCOMP_CHUNK_VOXELS, dt) != VOLCOMP_OK) abort();
    if (exact && memcmp(src, dec, es * VOLCOMP_CHUNK_VOXELS)) abort();
    for (size_t i = 0; !exact && i < VOLCOMP_CHUNK_VOXELS; i++)
      if (!(fabs(value(src + i * es, dt) - value(dec + i * es, dt)) <= 0.5 * (double)q)) abort();
    const uint32_t bz = b >> 6, by = b >> 3 & 7, bx = b & 7;
    if (volcomp_decode_block_typed(enc, n, bz, by, bx, blk, sizeof blk, dt) != VOLCOMP_OK) abort();
    for (uint32_t i = 0; i < 256; i++)
      if (memcmp(blk + i * 16 * es, dec + (((size_t)(bz * 16 + (i >> 4)) * 128 + by * 16 + (i & 15)) * 128 + bx * 16) * es, 16 * es))
        abort();
    /* half of the damage falls on the header and the tables */
    for (size_t i = 12; i + 2 < size && i < 36; i += 3)
      enc[(data[i] | (size_t)data[i + 1] << 8) % (i & 1 && n > 600 ? 600 : n)] ^= data[i + 2];
    (void)volcomp_decode_typed(enc, n, dec, 4 * VOLCOMP_CHUNK_VOXELS, dt);
    (void)volcomp_decode_block_typed(enc, n, bz, by, bx, blk, sizeof blk, dt);
  }
  return 0;
}
