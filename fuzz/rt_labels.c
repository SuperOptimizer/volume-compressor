/* Round-trip fuzzer for label chunks (spec/format.md §16): arbitrary voxels must encode
 * within the bound and decode exactly, whole and by the block; then the stream, damaged
 * where the input says, must not crash the decoder, and a block of it that decodes must
 * equal that region of the chunk if the chunk decodes. */
#include "../volcomp.h"

#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  static uint8_t src[VOLCOMP_CHUNK_VOXELS], dec[VOLCOMP_CHUNK_VOXELS], blk[4096], enc[8 + VOLCOMP_CHUNK_VOXELS];
  if (size < 8) return 0;
  /* data[0..2]: how the payload is laid out (regions of 2^s along each axis), data[3]: which bits of it are kept */
  const uint32_t sx = data[0] % 7u, sy = data[1] % 7u, sz = data[2] % 7u, b = data[4] | (data[5] & 1u) << 8;
  const size_t p = size - 6;
  for (uint32_t z = 0; z < 128; z++)
    for (uint32_t y = 0; y < 128; y++)
      for (uint32_t x = 0; x < 128; x++)
        src[(z * 128 + y) * 128 + x] = data[6 + ((z >> sz) * 131u + (y >> sy) * 17u + (x >> sx)) % p] & data[3];
  size_t n;
  if (volcomp_labels_encode(src, enc, sizeof enc, &n) != VOLCOMP_OK || n > sizeof enc) abort();
  for (int damaged = 0; damaged < 2; damaged++) {
    const bool ok = volcomp_decode(enc, n, dec, sizeof dec) == VOLCOMP_OK;
    if (!damaged && (!ok || memcmp(src, dec, sizeof dec))) abort();
    const uint32_t bz = b >> 6, by = b >> 3 & 7, bx = b & 7;
    const bool bok = volcomp_decode_block(enc, n, bz, by, bx, blk, sizeof blk) == VOLCOMP_OK;
    if (ok && !bok) abort();
    for (uint32_t i = 0; ok && i < 256; i++)
      if (memcmp(blk + i * 16, dec + ((size_t)(bz * 16 + (i >> 4)) * 128 + by * 16 + (i & 15)) * 128 + bx * 16, 16)) abort();
    for (size_t i = 6; i + 2 < size && i < 30; i += 3) enc[(data[i] | (size_t)data[i + 1] << 8) % n] ^= data[i + 2];
    if (data[5] & 2) n -= data[5] % n;
  }
  return 0;
}
