/* Reference outputs from NVIDIA's cuRAND host generators (P2.7 27-G).
 *
 * Built and run inside the compiler VM (curand_ref.py) against NVIDIA's
 * libcurand.so. curandCreateGeneratorHost runs on the CPU and produces the same
 * sequences as the device generators, so no GPU is needed. Every generator type,
 * ordering, seed/offset pair and output function is tried; each successful
 * result is written raw to /out/<case>.bin and listed in /out/cases.txt with
 * its status. Sobol direction vectors and scramble constants are dumped too.
 * The cuRAND prototypes are declared here so no CUDA headers are needed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int st;
typedef void *gen;
st curandCreateGeneratorHost(gen *, int);
st curandDestroyGenerator(gen);
st curandSetPseudoRandomGeneratorSeed(gen, unsigned long long);
st curandSetGeneratorOffset(gen, unsigned long long);
st curandSetGeneratorOrdering(gen, int);
st curandSetQuasiRandomGeneratorDimensions(gen, unsigned);
st curandGenerate(gen, unsigned *, size_t);
st curandGenerateLongLong(gen, unsigned long long *, size_t);
st curandGenerateUniform(gen, float *, size_t);
st curandGenerateUniformDouble(gen, double *, size_t);
st curandGenerateNormal(gen, float *, size_t, float, float);
st curandGenerateNormalDouble(gen, double *, size_t, double, double);
st curandGenerateLogNormal(gen, float *, size_t, float, float);
st curandGenerateLogNormalDouble(gen, double *, size_t, double, double);
st curandGeneratePoisson(gen, unsigned *, size_t, double);
st curandGetDirectionVectors32(void **, int);
st curandGetDirectionVectors64(void **, int);
st curandGetScrambleConstants32(unsigned **);
st curandGetScrambleConstants64(unsigned long long **);
st curandGetVersion(int *);

static FILE *cases;

static void save(const char *name, const void *p, size_t bytes) {
  char path[256];
  snprintf(path, sizeof path, "/out/%s.bin", name);
  FILE *f = fopen(path, "wb");
  fwrite(p, 1, bytes, f);
  fclose(f);
}

static gen make(int type, int ordering, unsigned long long seed, unsigned long long offset, unsigned dims, st *why) {
  gen g = 0;
  st s = curandCreateGeneratorHost(&g, type);
  if (!s && type < 200) s = curandSetPseudoRandomGeneratorSeed(g, seed);
  if (!s && type >= 200) s = curandSetQuasiRandomGeneratorDimensions(g, dims);
  if (!s) s = curandSetGeneratorOrdering(g, ordering);
  if (!s && offset) s = curandSetGeneratorOffset(g, offset);
  *why = s;
  if (s && g) {
    curandDestroyGenerator(g);
    g = 0;
  }
  return g;
}

/* fn: 0 u32, 1 u64, 2 uniform f, 3 uniform d, 4 normal f, 5 normal d, 6 lognormal f, 7 lognormal d,
 * 8 poisson 3.5, 9 poisson 1000, 10 u32 in two calls (continuity) */
static const char *fnName[] = {"u32", "u64", "unif", "unifd", "norm", "normd", "lnorm", "lnormd", "pois3", "pois1000",
                               "u32split"};

static void run(int type, int ordering, unsigned long long seed, unsigned long long offset, unsigned dims, int fn,
                size_t n) {
  char name[128];
  snprintf(name, sizeof name, "t%d_o%d_s%llu_x%llu_d%u_%s_n%zu", type, ordering, seed, offset, dims, fnName[fn], n);
  st s;
  gen g = make(type, ordering, seed, offset, dims, &s);
  if (!g) {
    fprintf(cases, "%s setup %d\n", name, s);
    return;
  }
  size_t esz = (fn == 1 || fn == 3 || fn == 5 || fn == 7) ? 8 : 4;
  void *buf = calloc(n, esz);
  switch (fn) {
  case 0: s = curandGenerate(g, buf, n); break;
  case 1: s = curandGenerateLongLong(g, buf, n); break;
  case 2: s = curandGenerateUniform(g, buf, n); break;
  case 3: s = curandGenerateUniformDouble(g, buf, n); break;
  case 4: s = curandGenerateNormal(g, buf, n, 1.0f, 2.0f); break;
  case 5: s = curandGenerateNormalDouble(g, buf, n, 1.0, 2.0); break;
  case 6: s = curandGenerateLogNormal(g, buf, n, 0.3f, 0.5f); break;
  case 7: s = curandGenerateLogNormalDouble(g, buf, n, 0.3, 0.5); break;
  case 8: s = curandGeneratePoisson(g, buf, n, 3.5); break;
  case 9: s = curandGeneratePoisson(g, buf, n, 1000.0); break;
  case 10:
    s = curandGenerate(g, buf, n / 3);
    if (!s) s = curandGenerate(g, (unsigned *)buf + n / 3, n - n / 3);
    break;
  }
  fprintf(cases, "%s run %d\n", name, s);
  if (!s) save(name, buf, n * esz);
  free(buf);
  curandDestroyGenerator(g);
}

int main(void) {
  cases = fopen("/out/cases.txt", "w");
  int v = 0;
  curandGetVersion(&v);
  fprintf(cases, "version %d\n", v);
  const int pseudo[] = {101, 121, 141, 142, 161};
  const int orders[] = {100, 101, 102, 103, 104};
  const unsigned long long seeds[][2] = {{1234, 0}, {777, 12345}};
  for (int t = 0; t < 5; t++)
    for (int o = 0; o < 5; o++)
      for (int k = 0; k < 2; k++) {
        run(pseudo[t], orders[o], seeds[k][0], seeds[k][1], 0, 0, 1 << 17);
        run(pseudo[t], orders[o], seeds[k][0], seeds[k][1], 0, 10, 1 << 17);
        for (int fn = 2; fn <= 9; fn++) run(pseudo[t], orders[o], seeds[k][0], seeds[k][1], 0, fn, 4096);
      }
  const int quasi[] = {201, 202, 203, 204};
  for (int t = 0; t < 4; t++)
    for (unsigned d = 1; d <= 3; d += 2)
      for (unsigned long long off = 0; off <= 1000; off += 1000)
        for (int fn = 0; fn <= 9; fn++) run(quasi[t], 201, 0, off, d, fn, 3 * 4096);
  void *dv = 0;
  unsigned *sc32 = 0;
  unsigned long long *sc64 = 0;
  for (int set = 101; set <= 102; set++) /* 32-bit: JOEKUO6, SCRAMBLED_JOEKUO6 */
    if (!curandGetDirectionVectors32(&dv, set)) {
      char nm[32];
      snprintf(nm, sizeof nm, "dirvec32_%d", set);
      save(nm, dv, 20000 * 32 * 4);
    }
  for (int set = 103; set <= 104; set++) /* 64-bit */
    if (!curandGetDirectionVectors64(&dv, set)) {
      char nm[32];
      snprintf(nm, sizeof nm, "dirvec64_%d", set);
      save(nm, dv, 20000 * 64 * 8);
    }
  if (!curandGetScrambleConstants32(&sc32)) save("scramble32", sc32, 20000 * 4);
  if (!curandGetScrambleConstants64(&sc64)) save("scramble64", sc64, 20000 * 8);
  fclose(cases);
  return 0;
}
