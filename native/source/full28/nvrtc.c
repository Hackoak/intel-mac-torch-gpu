// NVRTC for the macOS CUDA stand-in (P2.7 27-H).
//
// A program's source goes to PTX through the toolkit's Clang (device-only CUDA compile) and, for a real architecture
// (sm_NN), on to a cubin through the compiler VM's ptxas (tinyjit.h). Options are translated to Clang's; the ones
// with no Clang meaning that only tune NVIDIA's compiler are accepted and ignored, and unknown ones fail the compile
// with a log line, as NVRTC does. -default-device (unannotated functions are device functions) becomes Clang's
// force_cuda_host_device pragma around the program. Name expressions are resolved by matching the demangled names
// of the program's kernels. Everything NVRTC can produce that this cannot - LTO IR, OptiX IR - reports
// NVRTC_ERROR_INVALID_OPTION or NVRTC_ERROR_INVALID_INPUT.
#include "tinyjit.h"


#include <ctype.h>

typedef enum {
  NVRTC_SUCCESS = 0, NVRTC_ERROR_OUT_OF_MEMORY = 1, NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
  NVRTC_ERROR_INVALID_INPUT = 3, NVRTC_ERROR_INVALID_PROGRAM = 4, NVRTC_ERROR_INVALID_OPTION = 5,
  NVRTC_ERROR_COMPILATION = 6, NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
  NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8, NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
  NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10, NVRTC_ERROR_INTERNAL_ERROR = 11,
} nvrtcResult;

#define MAGIC 0x6e767274  // 'nvrt'
typedef struct {
  int magic;
  char *src, *name;
  int nheaders;
  char **hsrc, **hname;
  char **exprs; int nexprs;
  char **lowered;
  tj_buf ptx, cubin, log;
  int compiled;
} prog_t;
typedef prog_t *nvrtcProgram;

static char *dupstr(const char *s) { return s ? strdup(s) : NULL; }
static int valid(nvrtcProgram p) { return p && p->magic == MAGIC; }

const char *nvrtcGetErrorString(nvrtcResult r) {
  static const char *names[] = {
    "NVRTC_SUCCESS", "NVRTC_ERROR_OUT_OF_MEMORY", "NVRTC_ERROR_PROGRAM_CREATION_FAILURE", "NVRTC_ERROR_INVALID_INPUT",
    "NVRTC_ERROR_INVALID_PROGRAM", "NVRTC_ERROR_INVALID_OPTION", "NVRTC_ERROR_COMPILATION",
    "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE", "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION",
    "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION", "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID",
    "NVRTC_ERROR_INTERNAL_ERROR"};
  return (unsigned)r < sizeof names / sizeof *names ? names[r] : "NVRTC_ERROR unknown";
}
nvrtcResult nvrtcVersion(int *major, int *minor) {
  if (!major || !minor) return NVRTC_ERROR_INVALID_INPUT;
  *major = 12, *minor = 8;
  return NVRTC_SUCCESS;
}
static const int ARCHS[] = {50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90};
nvrtcResult nvrtcGetNumSupportedArchs(int *n) {
  if (!n) return NVRTC_ERROR_INVALID_INPUT;
  *n = (int)(sizeof ARCHS / sizeof *ARCHS);
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetSupportedArchs(int *a) {
  if (!a) return NVRTC_ERROR_INVALID_INPUT;
  memcpy(a, ARCHS, sizeof ARCHS);
  return NVRTC_SUCCESS;
}

nvrtcResult nvrtcCreateProgram(nvrtcProgram *out, const char *src, const char *name, int nheaders,
                               const char *const *headers, const char *const *include_names) {
  if (!out || !src || nheaders < 0 || (nheaders && (!headers || !include_names))) return NVRTC_ERROR_INVALID_INPUT;
  prog_t *p = calloc(1, sizeof *p);
  if (!p) return NVRTC_ERROR_OUT_OF_MEMORY;
  p->magic = MAGIC;
  p->src = dupstr(src);
  p->name = dupstr(name && *name ? name : "default_program");
  p->nheaders = nheaders;
  if (nheaders) {
    p->hsrc = calloc((size_t)nheaders, sizeof *p->hsrc);
    p->hname = calloc((size_t)nheaders, sizeof *p->hname);
    for (int i = 0; i < nheaders; i++) { p->hsrc[i] = dupstr(headers[i]); p->hname[i] = dupstr(include_names[i]); }
  }
  *out = p;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcDestroyProgram(nvrtcProgram *pp) {
  if (!pp || !valid(*pp)) return NVRTC_ERROR_INVALID_PROGRAM;
  prog_t *p = *pp;
  free(p->src); free(p->name);
  for (int i = 0; i < p->nheaders; i++) { free(p->hsrc[i]); free(p->hname[i]); }
  free(p->hsrc); free(p->hname);
  for (int i = 0; i < p->nexprs; i++) { free(p->exprs[i]); if (p->lowered) free(p->lowered[i]); }
  free(p->exprs); free(p->lowered);
  free(p->ptx.p); free(p->cubin.p); free(p->log.p);
  p->magic = 0;
  free(p);
  *pp = NULL;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcAddNameExpression(nvrtcProgram p, const char *expr) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!expr) return NVRTC_ERROR_INVALID_INPUT;
  if (p->compiled) return NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION;
  char **e = realloc(p->exprs, (size_t)(p->nexprs + 1) * sizeof *e);
  if (!e) return NVRTC_ERROR_OUT_OF_MEMORY;
  p->exprs = e;
  p->exprs[p->nexprs++] = dupstr(expr);
  return NVRTC_SUCCESS;
}

// ---- option translation ---------------------------------------------------------------------------------------
typedef struct { char **v; int n, cap; } args_t;
static void arg(args_t *a, const char *s) {
  if (a->n + 2 > a->cap) { a->cap = a->cap ? a->cap * 2 : 64; a->v = realloc(a->v, (size_t)a->cap * sizeof *a->v); }
  a->v[a->n++] = strdup(s);
  a->v[a->n] = NULL;
}
static const char *after(const char *o, const char *prefix) {
  size_t L = strlen(prefix);
  return strncmp(o, prefix, L) ? NULL : o + L;
}
static int is_any(const char *o, const char *const *list) {
  for (; *list; list++) {
    size_t L = strlen(*list);
    if (!strcmp(o, *list) || (!strncmp(o, *list, L) && o[L] == '=')) return 1;
  }
  return 0;
}
// NVIDIA-compiler tuning and output-shape options with nothing to do here. -dlto, -lto and --gen-opt-lto ask for
// LTO IR, which this cannot make, so they are refused rather than ignored.
static const char *const IGNORED[] = {
  "-G", "--device-debug", "-lineinfo", "--generate-line-info", "-dopt", "--dopt", "--ptxas-options", "-Xptxas",
  "--maxrregcount", "-maxrregcount", "--ftz", "-ftz", "--prec-sqrt", "-prec-sqrt", "--prec-div", "-prec-div",
  "--fmad", "-fmad", "--extra-device-vectorization", "-extra-device-vectorization", "--extensible-whole-program",
  "-ewp", "--relocatable-device-code", "-rdc", "--disable-warnings", "-w", "--restrict", "-restrict",
  "--device-int128", "-device-int128", "--optimization-info", "--display-error-number", "--no-display-error-number",
  "--diag-error", "--diag-suppress", "--diag-warn", "--brief-diagnostics", "-brief-diag", "--time", "--split-compile",
  "-split-compile", "--fdevice-syntax-only", "--minimal", "--builtin-move-forward", "--builtin-initializer-list",
  "-hip-pch", "--pch", "-pch", "--create-pch", "--use-pch", "--pch-dir", "--pch-verbose", "--pch-messages",
  "--instantiate-templates-in-pch", "--modify-stack-limit", "--device-stack-protector", "--Wreorder", "-Wreorder",
  "--Wno-deprecated-declarations", "--Wno-deprecated-gpu-targets", "--fdevice-time-trace", "-default-device-noop", NULL};

typedef struct { int sm, real, default_device, fast_math, std_set; } opts_t;

static int translate(prog_t *p, int n, const char *const *o, args_t *a, opts_t *op) {
  for (int i = 0; i < n; i++) {
    const char *s = o[i], *v;
    if (!s) continue;
    if ((v = after(s, "--gpu-architecture=")) || (v = after(s, "-arch=")) || (v = after(s, "-arch"))) {
      if (!*v && i + 1 < n) v = o[++i];
      int real = !strncmp(v, "sm_", 3), virt = !strncmp(v, "compute_", 8);
      int num = atoi(v + (real ? 3 : virt ? 8 : 0));
      if ((!real && !virt) || num < 50) {
        tj_puts(&p->log, "nvrtc: unsupported architecture "); tj_puts(&p->log, v); tj_puts(&p->log, "\n");
        return -1;
      }
      op->sm = num, op->real = real;
    } else if ((v = after(s, "--std=")) || (v = after(s, "-std="))) {
      char b[64]; snprintf(b, sizeof b, "-std=%s", v); arg(a, b); op->std_set = 1;
    } else if (!strcmp(s, "-default-device") || !strcmp(s, "--device-as-default-execution-space")) {
      op->default_device = 1;
    } else if (!strcmp(s, "--use_fast_math") || !strcmp(s, "-use_fast_math")) {
      op->fast_math = 1;
    } else if ((v = after(s, "--define-macro=")) || (v = after(s, "-D"))) {
      if (!*v && i + 1 < n) v = o[++i];
      char b[1024]; snprintf(b, sizeof b, "-D%s", v); arg(a, b);
    } else if ((v = after(s, "--undefine-macro=")) || (v = after(s, "-U"))) {
      if (!*v && i + 1 < n) v = o[++i];
      char b[1024]; snprintf(b, sizeof b, "-U%s", v); arg(a, b);
    } else if ((v = after(s, "--include-path=")) || (v = after(s, "-I"))) {
      if (!*v && i + 1 < n) v = o[++i];
      char b[1100]; snprintf(b, sizeof b, "-I%s", v); arg(a, b);
    } else if ((v = after(s, "--pre-include=")) || (v = after(s, "-include="))) {
      arg(a, "-include"); arg(a, v);
    } else if (!strcmp(s, "-dlto") || !strcmp(s, "--dlink-time-opt") || !strcmp(s, "-lto") ||
               !strcmp(s, "--gen-opt-lto") || !strcmp(s, "-gen-opt-lto")) {
      tj_puts(&p->log, "nvrtc: LTO IR output is not supported by this NVRTC\n");
      return -1;
    } else if (is_any(s, IGNORED) || !strncmp(s, "--diag", 6) || !strncmp(s, "-Xptxas", 7)) {
      if ((!strcmp(s, "-Xptxas") || !strcmp(s, "--ptxas-options") || !strcmp(s, "--maxrregcount")) && i + 1 < n) i++;
    } else {
      tj_puts(&p->log, "nvrtc: unknown option "); tj_puts(&p->log, s); tj_puts(&p->log, "\n");
      return -1;
    }
  }
  return 0;
}

// ---- name expressions -------------------------------------------------------------------------------------------
extern char *__cxa_demangle(const char *mangled, char *buf, size_t *n, int *status);
static void squeeze(const char *in, char *out, size_t cap) {  // drop '&', leading "::" and all spaces
  size_t k = 0;
  while (*in == '&' || isspace((unsigned char)*in)) in++;
  if (in[0] == ':' && in[1] == ':') in += 2;
  for (; *in && k + 1 < cap; in++) if (!isspace((unsigned char)*in)) out[k++] = *in;
  out[k] = 0;
}
// Every .entry name in the PTX, demangled with its return type and parameter list removed, compared to each
// expression; NVRTC resolves through the front end, which this approximates for kernels named by qualified id and
// template arguments (the form jiterator and CuPy-style callers use).
static void lower_names(prog_t *p) {
  if (!p->nexprs) return;
  p->lowered = calloc((size_t)p->nexprs, sizeof *p->lowered);
  const char *s = p->ptx.p;
  while (s && (s = strstr(s, ".entry "))) {
    s += 7;
    const char *e = s;
    while (*e && *e != '(' && !isspace((unsigned char)*e)) e++;
    char mangled[4096];
    size_t L = (size_t)(e - s) < sizeof mangled - 1 ? (size_t)(e - s) : sizeof mangled - 1;
    memcpy(mangled, s, L); mangled[L] = 0;
    int st = 0;
    char *dem = __cxa_demangle(mangled, NULL, NULL, &st);
    char core[4096];
    if (dem && !st) {
      char *q = dem;
      if (!strncmp(q, "void ", 5)) q += 5;            // a template kernel's demangled name carries its return type
      int depth = 0; char *cut = NULL;               // the parameter list is the last top-level '('
      for (char *r = q; *r; r++) {
        if (*r == '<') depth++; else if (*r == '>') depth--;
        else if (*r == '(' && depth == 0) cut = r;
      }
      if (cut) *cut = 0;
      squeeze(q, core, sizeof core);
    } else {
      squeeze(mangled, core, sizeof core);           // extern "C"
    }
    free(dem);
    for (int i = 0; i < p->nexprs; i++) {
      char want[4096];
      squeeze(p->exprs[i], want, sizeof want);
      if (!p->lowered[i] && !strcmp(want, core)) p->lowered[i] = strdup(mangled);
    }
  }
}

// NVRTC's environment: no C or C++ standard library and no CUDA runtime headers, but the CUDA keywords, the built-in
// variables, the device math functions and intrinsics, CUDA's vector types and the classification functions, all
// without an #include - what NVIDIA's NVRTC provides, and what code written for it (jiterator's, which defines its own
// std type traits and std::complex) expects. TINYNVRTC_FULL=1 compiles in Clang's full CUDA environment instead.
static const char PRELUDE[] =
  "#define __CUDACC__ 1\n"
  "#define __CUDACC_RTC__ 1\n"
  "#define CUDA_VERSION 12080\n"
  "#ifndef __host__\n"
  "#define __host__ __attribute__((host))\n"
  "#endif\n"
  "#ifndef __device__\n"
  "#define __device__ __attribute__((device))\n"
  "#endif\n"
  "#ifndef __global__\n"
  "#define __global__ __attribute__((global))\n"
  "#endif\n"
  "#ifndef __shared__\n"
  "#define __shared__ __attribute__((shared))\n"
  "#endif\n"
  "#ifndef __constant__\n"
  "#define __constant__ __attribute__((constant))\n"
  "#endif\n"
  "#ifndef __managed__\n"
  "#define __managed__ __attribute__((managed))\n"
  "#endif\n"
  "#ifndef __forceinline__\n"
  "#define __forceinline__ __inline__ __attribute__((always_inline))\n"
  "#endif\n"
  "#ifndef __noinline__\n"
  "#define __noinline__ __attribute__((noinline))\n"
  "#endif\n"
  "#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))\n"
  "#include <vector_types.h>\n"
  "typedef __SIZE_TYPE__ size_t;\n"
  "typedef __PTRDIFF_TYPE__ ptrdiff_t;\n"
  "#define INT_MAX __INT_MAX__\n"
  "#define INT_MIN (-__INT_MAX__ - 1)\n"
  "#define HUGE_VAL __builtin_huge_val()\n"
  "#define HUGE_VALF __builtin_huge_valf()\n"
  "#include <__clang_cuda_builtin_vars.h>\n"
  "#include <__clang_cuda_libdevice_declares.h>\n"
  "#include <__clang_cuda_device_functions.h>\n"
  "#include <__clang_cuda_math.h>\n"
  "typedef unsigned int cuuint32_t;\n"
  "typedef unsigned long long cuuint64_t;\n"
  "#include <__clang_cuda_intrinsics.h>\n"
  "// NVRTC's built-in classification functions, for float and double, in the global namespace\n"
  "#define TINYNVRTC_CLASS(name, builtin) \\\n"
  "  static __device__ __forceinline__ bool name(float x) { return builtin(x); } \\\n"
  "  static __device__ __forceinline__ bool name(double x) { return builtin(x); }\n"
  "TINYNVRTC_CLASS(isnan, __builtin_isnan)\n"
  "TINYNVRTC_CLASS(isinf, __builtin_isinf)\n"
  "TINYNVRTC_CLASS(isfinite, __builtin_isfinite)\n"
  "TINYNVRTC_CLASS(signbit, __builtin_signbit)\n"
  "#undef TINYNVRTC_CLASS\n"
  "static __device__ __forceinline__ float nanf(const char *) { return __builtin_nanf(\"\"); }\n"
  "static __device__ __forceinline__ double nan(const char *) { return __builtin_nan(\"\"); }\n"
  "// NVRTC's built-in atomic functions, over Clang's NVPTX atomics\n"
  "#define TNA static __device__ __forceinline__\n"
  "TNA int atomicAdd(int *p, int v) { return __nvvm_atom_add_gen_i(p, v); }\n"
  "TNA unsigned atomicAdd(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_add_gen_i((int *)p, (int)v); }\n"
  "TNA unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { return (unsigned long long)__nvvm_atom_add_gen_ll((long long *)p, (long long)v); }\n"
  "TNA float atomicAdd(float *p, float v) { return __nvvm_atom_add_gen_f(p, v); }\n"
  "TNA double atomicAdd(double *p, double v) { return __nvvm_atom_add_gen_d(p, v); }\n"
  "TNA int atomicSub(int *p, int v) { return __nvvm_atom_add_gen_i(p, -v); }\n"
  "TNA unsigned atomicSub(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_add_gen_i((int *)p, -(int)v); }\n"
  "TNA int atomicExch(int *p, int v) { return __nvvm_atom_xchg_gen_i(p, v); }\n"
  "TNA unsigned atomicExch(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_xchg_gen_i((int *)p, (int)v); }\n"
  "TNA unsigned long long atomicExch(unsigned long long *p, unsigned long long v) { return (unsigned long long)__nvvm_atom_xchg_gen_ll((long long *)p, (long long)v); }\n"
  "TNA float atomicExch(float *p, float v) { return __int_as_float(__nvvm_atom_xchg_gen_i((int *)p, __float_as_int(v))); }\n"
  "TNA int atomicMin(int *p, int v) { return __nvvm_atom_min_gen_i(p, v); }\n"
  "TNA unsigned atomicMin(unsigned *p, unsigned v) { return __nvvm_atom_min_gen_ui(p, v); }\n"
  "TNA long long atomicMin(long long *p, long long v) { return __nvvm_atom_min_gen_ll(p, v); }\n"
  "TNA unsigned long long atomicMin(unsigned long long *p, unsigned long long v) { return __nvvm_atom_min_gen_ull(p, v); }\n"
  "TNA int atomicMax(int *p, int v) { return __nvvm_atom_max_gen_i(p, v); }\n"
  "TNA unsigned atomicMax(unsigned *p, unsigned v) { return __nvvm_atom_max_gen_ui(p, v); }\n"
  "TNA long long atomicMax(long long *p, long long v) { return __nvvm_atom_max_gen_ll(p, v); }\n"
  "TNA unsigned long long atomicMax(unsigned long long *p, unsigned long long v) { return __nvvm_atom_max_gen_ull(p, v); }\n"
  "TNA unsigned atomicInc(unsigned *p, unsigned v) { return __nvvm_atom_inc_gen_ui(p, v); }\n"
  "TNA unsigned atomicDec(unsigned *p, unsigned v) { return __nvvm_atom_dec_gen_ui(p, v); }\n"
  "TNA int atomicCAS(int *p, int c, int v) { return __nvvm_atom_cas_gen_i(p, c, v); }\n"
  "TNA unsigned atomicCAS(unsigned *p, unsigned c, unsigned v) { return (unsigned)__nvvm_atom_cas_gen_i((int *)p, (int)c, (int)v); }\n"
  "TNA unsigned long long atomicCAS(unsigned long long *p, unsigned long long c, unsigned long long v) { return (unsigned long long)__nvvm_atom_cas_gen_ll((long long *)p, (long long)c, (long long)v); }\n"
  "TNA int atomicAnd(int *p, int v) { return __nvvm_atom_and_gen_i(p, v); }\n"
  "TNA unsigned atomicAnd(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_and_gen_i((int *)p, (int)v); }\n"
  "TNA unsigned long long atomicAnd(unsigned long long *p, unsigned long long v) { return (unsigned long long)__nvvm_atom_and_gen_ll((long long *)p, (long long)v); }\n"
  "TNA int atomicOr(int *p, int v) { return __nvvm_atom_or_gen_i(p, v); }\n"
  "TNA unsigned atomicOr(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_or_gen_i((int *)p, (int)v); }\n"
  "TNA unsigned long long atomicOr(unsigned long long *p, unsigned long long v) { return (unsigned long long)__nvvm_atom_or_gen_ll((long long *)p, (long long)v); }\n"
  "TNA int atomicXor(int *p, int v) { return __nvvm_atom_xor_gen_i(p, v); }\n"
  "TNA unsigned atomicXor(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_xor_gen_i((int *)p, (int)v); }\n"
  "TNA unsigned long long atomicXor(unsigned long long *p, unsigned long long v) { return (unsigned long long)__nvvm_atom_xor_gen_ll((long long *)p, (long long)v); }\n"
  "#undef TNA\n"
  "\n";

// ---- compile ----------------------------------------------------------------------------------------------------
nvrtcResult nvrtcCompileProgram(nvrtcProgram p, int n, const char *const *o) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (n < 0 || (n && !o)) return NVRTC_ERROR_INVALID_INPUT;
  p->log.n = p->ptx.n = p->cubin.n = 0;
  if (p->log.p) p->log.p[0] = 0;
  args_t a = {0};
  opts_t op = {.sm = 86, .real = 1};
  char clang[1100];
  arg(&a, tj_tool("TINYJIT_CLANG", "clang-cuda", clang, sizeof clang));
  if (translate(p, n, o, &a, &op)) { for (int i = 0; i < a.n; i++) free(a.v[i]); free(a.v); return NVRTC_ERROR_INVALID_OPTION; }
  // NVRTC compiles C++17 unless told otherwise
  if (!op.std_set) arg(&a, "-std=c++17");
  char gpu[32]; snprintf(gpu, sizeof gpu, "--cuda-gpu-arch=sm_%d", op.sm);
  arg(&a, "-x"); arg(&a, "cuda"); arg(&a, "--cuda-device-only"); arg(&a, "-S"); arg(&a, "-O3"); arg(&a, gpu);
  arg(&a, "-w");
  if (op.fast_math) arg(&a, "-ffast-math");
  // the cache key: every translated argument (not the tool's path), the headers and the source
  const char *full = getenv("TINYNVRTC_FULL");
  int bare = !(full && !strcmp(full, "1"));
  if (bare) { arg(&a, "-nocudainc"); }
  uint64_t key = tj_hash(0, bare ? "nvrtc4-bare" : "nvrtc4-full", 11);
  for (int i = 1; i < a.n; i++) key = tj_hash(key, a.v[i], strlen(a.v[i]) + 1);
  key = tj_hash(key, &op.default_device, sizeof op.default_device);
  for (int i = 0; i < p->nheaders; i++) {
    key = tj_hash(key, p->hname[i], strlen(p->hname[i]) + 1);
    key = tj_hash(key, p->hsrc[i] ? p->hsrc[i] : "", strlen(p->hsrc[i] ? p->hsrc[i] : "") + 1);
  }
  key = tj_hash(key, p->src, strlen(p->src));
  for (int i = 0; i < p->nexprs; i++) key = tj_hash(key, p->exprs[i], strlen(p->exprs[i]) + 1);
  int rc = 0;
  if (tj_cache_get(key, "ptx", &p->ptx) || p->ptx.n == 0) {
    p->ptx.n = 0;
    char dir[1024];
    if (tj_workdir(dir, sizeof dir)) { rc = -1; tj_puts(&p->log, "nvrtc: cannot create a working directory\n"); }
    else {
      // headers given to nvrtcCreateProgram live in the working directory, found by their include names
      for (int i = 0; i < p->nheaders; i++) {
        char path[2048];
        snprintf(path, sizeof path, "%s/%s", dir, p->hname[i]);
        for (char *q = path + strlen(dir) + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(path, 0755); *q = '/'; }
        tj_write(path, p->hsrc[i] ? p->hsrc[i] : "", strlen(p->hsrc[i] ? p->hsrc[i] : ""));
      }
      char inc[1100]; snprintf(inc, sizeof inc, "-I%s", dir); arg(&a, inc);
      if (bare) {
        char pre[1100]; snprintf(pre, sizeof pre, "%s/tinynvrtc_prelude.h", dir);
        tj_write(pre, PRELUDE, sizeof PRELUDE - 1);
        arg(&a, "-include"); arg(&a, pre);
        char cinc[1100], cflag[1110];
        if (tj_cuda_include(cinc, sizeof cinc)) {   // <cuda_fp16.h> and friends, when a program includes them
          snprintf(cflag, sizeof cflag, "-I%s", cinc);
          arg(&a, cflag);
        }
      }
      tj_buf src = {0};
      if (op.default_device) tj_puts(&src, "#pragma clang force_cuda_host_device begin\n");
      tj_puts(&src, "#line 1 \""); tj_puts(&src, p->name); tj_puts(&src, "\"\n");
      tj_puts(&src, p->src);
      if (op.default_device) tj_puts(&src, "\n#pragma clang force_cuda_host_device end\n");
      // Each name expression is instantiated, as NVRTC does: a host function takes its address, which makes Clang
      // instantiate the template, and the device compile then emits the kernel.
      for (int i = 0; i < p->nexprs; i++) {
        const char *e = p->exprs[i];
        while (*e == '&' || isspace((unsigned char)*e)) e++;
        char line[4200];
        snprintf(line, sizeof line, "\n__host__ static void __tinynvrtc_name_expression_%d(void) { auto p = &%s; (void)p; }\n", i, e);
        tj_puts(&src, line);
      }
      char cu[1100], ptx[1100], lg[1100];
      snprintf(cu, sizeof cu, "%s/prog.cu", dir);
      snprintf(ptx, sizeof ptx, "%s/prog.ptx", dir);
      snprintf(lg, sizeof lg, "%s/clang.log", dir);
      tj_write(cu, src.p, src.n);
      free(src.p);
      arg(&a, "-o"); arg(&a, ptx); arg(&a, cu);
      int st = tj_run(a.v, lg);
      tj_read(lg, &p->log);
      if (st == 0 && !tj_read(ptx, &p->ptx) && p->ptx.n) tj_cache_put(key, "ptx", p->ptx.p, p->ptx.n);
      else { rc = -1; p->ptx.n = 0; }
      tj_workdir_done(dir, &p->log);
    }
  }
  for (int i = 0; i < a.n; i++) free(a.v[i]);
  free(a.v);
  if (rc) return NVRTC_ERROR_COMPILATION;
  if (op.real && tj_ptx_to_cubin(p->ptx.p, p->ptx.n, op.sm, &p->cubin, &p->log)) {
    p->cubin.n = 0;
    return NVRTC_ERROR_COMPILATION;
  }
  p->compiled = 1;
  lower_names(p);
  return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetPTXSize(nvrtcProgram p, size_t *n) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!n) return NVRTC_ERROR_INVALID_INPUT;
  *n = p->ptx.n + 1;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetPTX(nvrtcProgram p, char *out) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!out) return NVRTC_ERROR_INVALID_INPUT;
  if (p->ptx.n) memcpy(out, p->ptx.p, p->ptx.n);
  out[p->ptx.n] = 0;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram p, size_t *n) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!n) return NVRTC_ERROR_INVALID_INPUT;
  *n = p->cubin.n;   // 0 for a virtual architecture (compute_NN), as NVRTC
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetCUBIN(nvrtcProgram p, char *out) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!out) return NVRTC_ERROR_INVALID_INPUT;
  if (!p->cubin.n) return NVRTC_ERROR_INVALID_INPUT;
  memcpy(out, p->cubin.p, p->cubin.n);
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram p, size_t *n) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!n) return NVRTC_ERROR_INVALID_INPUT;
  *n = p->log.n + 1;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetProgramLog(nvrtcProgram p, char *out) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!out) return NVRTC_ERROR_INVALID_INPUT;
  if (p->log.n) memcpy(out, p->log.p, p->log.n);
  out[p->log.n] = 0;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetLoweredName(nvrtcProgram p, const char *expr, const char **lowered) {
  if (!valid(p)) return NVRTC_ERROR_INVALID_PROGRAM;
  if (!expr || !lowered) return NVRTC_ERROR_INVALID_INPUT;
  if (!p->compiled) return NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
  for (int i = 0; i < p->nexprs; i++)
    if (!strcmp(p->exprs[i], expr)) {
      if (!p->lowered || !p->lowered[i]) return NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
      *lowered = p->lowered[i];
      return NVRTC_SUCCESS;
    }
  return NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
}
// LTO IR and OptiX IR need NVIDIA's front end.
nvrtcResult nvrtcGetLTOIRSize(nvrtcProgram p, size_t *n) { (void)p; if (n) *n = 0; return NVRTC_ERROR_INVALID_INPUT; }
nvrtcResult nvrtcGetLTOIR(nvrtcProgram p, char *o) { (void)p; (void)o; return NVRTC_ERROR_INVALID_INPUT; }
nvrtcResult nvrtcGetOptiXIRSize(nvrtcProgram p, size_t *n) { (void)p; if (n) *n = 0; return NVRTC_ERROR_INVALID_INPUT; }
nvrtcResult nvrtcGetOptiXIR(nvrtcProgram p, char *o) { (void)p; (void)o; return NVRTC_ERROR_INVALID_INPUT; }
nvrtcResult nvrtcGetNVVMSize(nvrtcProgram p, size_t *n) { (void)p; if (n) *n = 0; return NVRTC_ERROR_INVALID_INPUT; }
nvrtcResult nvrtcGetNVVM(nvrtcProgram p, char *o) { (void)p; (void)o; return NVRTC_ERROR_INVALID_INPUT; }
