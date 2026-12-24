// Runtime compilation for the NVRTC and driver-API stand-ins (P2.7 27-H).
//
// CUDA C++ becomes PTX with the toolkit's Clang (clang-cuda, device only) and PTX becomes an sm_86 cubin with
// NVIDIA ptxas in the local compiler VM (the toolkit's ptxas wrapper). Both are found through TINYJIT_CLANG and
// TINYJIT_PTXAS, else in $CUDA_HOME/bin, else on PATH. Every ptxas call boots the VM, so results are
// cached by content under TINYJIT_CACHE (default ~/Library/Caches/tinyjit); TINYJIT_CACHE=0 turns the cache off and
// TINYJIT_VM=oneshot boots a guest per compile instead of using the long-lived one (native/cuda/ptxasd.py), and
// TINYJIT_KEEP=1 keeps each compile's working directory and says where.
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;


typedef struct { char *p; size_t n, cap; } tj_buf;

static void tj_put(tj_buf *b, const void *s, size_t n) {
  if (b->n + n + 1 > b->cap) {
    size_t c = b->cap ? b->cap * 2 : 4096;
    while (c < b->n + n + 1) c *= 2;
    char *q = realloc(b->p, c);
    if (!q) return;
    b->p = q, b->cap = c;
  }
  memcpy(b->p + b->n, s, n);
  b->n += n;
  b->p[b->n] = 0;
}
static void tj_puts(tj_buf *b, const char *s) { tj_put(b, s, strlen(s)); }

static int tj_read(const char *path, tj_buf *out) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  char tmp[65536];
  size_t k;
  while ((k = fread(tmp, 1, sizeof tmp, f)) > 0) tj_put(out, tmp, k);
  fclose(f);
  return 0;
}
static int tj_write(const char *path, const void *p, size_t n) {
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  size_t w = fwrite(p, 1, n, f);
  return fclose(f) == 0 && w == n ? 0 : -1;
}

// Run argv with stdout and stderr appended to log; returns the exit status, or -1. extra, if given, is one more
// NAME=value added to the child's environment.
static int tj_run_env(char *const argv[], const char *log, const char *extra);
static int tj_run(char *const argv[], const char *log) { return tj_run_env(argv, log, NULL); }
static int tj_run_env(char *const argv[], const char *log, const char *extra) {
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 1, log, O_WRONLY | O_CREAT | O_APPEND, 0644);
  posix_spawn_file_actions_adddup2(&fa, 1, 2);
  pid_t pid;
  char **envp = environ;
  size_t ne = 0;
  if (extra) {
    while (environ[ne]) ne++;
    envp = calloc(ne + 2, sizeof *envp);
    if (envp) { memcpy(envp, environ, ne * sizeof *envp); envp[ne] = (char *)extra; envp[ne + 1] = NULL; }
    else envp = environ;
  }
  int rc = strchr(argv[0], '/') ? posix_spawn(&pid, argv[0], &fa, NULL, argv, envp)
                                 : posix_spawnp(&pid, argv[0], &fa, NULL, argv, envp);
  if (envp != environ) free(envp);
  posix_spawn_file_actions_destroy(&fa);
  if (rc) {
    FILE *f = fopen(log, "a");
    if (f) { fprintf(f, "tinyjit: cannot run %s: %s\n", argv[0], strerror(rc)); fclose(f); }
    return -1;
  }
  int st = 0;
  while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
  return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static const char *tj_env(const char *name, const char *dflt) {
  const char *v = getenv(name);
  return v && *v ? v : dflt;
}

// A tool of the LocalLLM toolkit: the named environment variable, else $CUDA_HOME/bin/<tool> (the toolkit's cudapath,
// which also holds clang-cuda and the ptxas wrapper), else <tool> on PATH. No build machine's path is compiled in.
static const char *tj_tool(const char *var, const char *tool, char *buf, size_t cap) {
  const char *v = getenv(var);
  if (v && *v) return v;
  const char *home = getenv("CUDA_HOME");
  if (home && *home) {
    snprintf(buf, cap, "%s/bin/%s", home, tool);
    if (access(buf, X_OK) == 0) return buf;
  }
  return tool;   // posix_spawnp searches PATH
}
// $CUDA_HOME/include for programs that include CUDA headers (cuda_fp16.h), or NULL.
static const char *tj_cuda_include(char *buf, size_t cap) {
  const char *home = getenv("CUDA_HOME");
  if (home && *home) { snprintf(buf, cap, "%s/include", home); return buf; }
  // else the toolkit the ptxas on PATH belongs to: <toolkit>/bin/ptxas -> <toolkit>/include
  const char *path = getenv("PATH");
  while (path && *path) {
    const char *end = strchr(path, ':');
    size_t n = end ? (size_t)(end - path) : strlen(path);
    char probe[1100];
    snprintf(probe, sizeof probe, "%.*s/ptxas", (int)n, path);
    if (n && access(probe, X_OK) == 0) {
      snprintf(buf, cap, "%.*s/../include", (int)n, path);
      if (access(buf, R_OK) == 0) return buf;
    }
    path = end ? end + 1 : NULL;
  }
  return NULL;
}

// FNV-1a 64 over a sequence of byte strings, as the cache key.
static uint64_t tj_hash(uint64_t h, const void *p, size_t n) {
  if (!h) h = 1469598103934665603ULL;
  const unsigned char *s = p;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ULL; }
  return h;
}

// The cache directory, created on first use; NULL when caching is off or impossible.
static const char *tj_cache_dir(void) {
  static char dir[1024];
  static int state = 0;  // 0 unknown, 1 ready, -1 off
  if (state) return state > 0 ? dir : NULL;
  const char *c = getenv("TINYJIT_CACHE");
  if (c && !strcmp(c, "0")) { state = -1; return NULL; }
  if (c && *c) snprintf(dir, sizeof dir, "%s", c);
  else snprintf(dir, sizeof dir, "%s/Library/Caches/tinyjit", tj_env("HOME", "/tmp"));
  char tmp[1024];
  snprintf(tmp, sizeof tmp, "%s", dir);
  for (char *q = tmp + 1; *q; q++)
    if (*q == '/') { *q = 0; mkdir(tmp, 0755); *q = '/'; }
  mkdir(tmp, 0755);
  struct stat sb;
  state = stat(dir, &sb) == 0 && S_ISDIR(sb.st_mode) ? 1 : -1;
  return state > 0 ? dir : NULL;
}
static int tj_cache_get(uint64_t key, const char *ext, tj_buf *out) {
  const char *d = tj_cache_dir();
  if (!d) return -1;
  char path[1200];
  snprintf(path, sizeof path, "%s/%016llx.%s", d, (unsigned long long)key, ext);
  return tj_read(path, out);
}
static void tj_cache_put(uint64_t key, const char *ext, const void *p, size_t n) {
  const char *d = tj_cache_dir();
  if (!d) return;
  char path[1200], tmp[1240];
  snprintf(path, sizeof path, "%s/%016llx.%s", d, (unsigned long long)key, ext);
  snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
  if (!tj_write(tmp, p, n)) rename(tmp, path);   // atomic: a reader never sees half a file
  else unlink(tmp);
}

// A private working directory for one compile; removed by tj_workdir_done unless TINYJIT_KEEP=1.
static int tj_workdir(char *dir, size_t cap) {
  char base[900];
  snprintf(base, sizeof base, "%s", tj_env("TMPDIR", "/tmp"));
  size_t L = strlen(base);
  while (L > 1 && base[L - 1] == '/') base[--L] = 0;
  snprintf(dir, cap, "%s/tinyjit.XXXXXX", base);
  return mkdtemp(dir) ? 0 : -1;
}
static void tj_workdir_done(const char *dir, tj_buf *log) {
  const char *k = getenv("TINYJIT_KEEP");
  if (k && !strcmp(k, "1")) {
    if (log) { tj_puts(log, "tinyjit: kept "); tj_puts(log, dir); tj_puts(log, "\n"); }
    return;
  }
  char *argv[] = {"/bin/rm", "-rf", (char *)dir, NULL};
  tj_run(argv, "/dev/null");
}

// PTX text to an sm_NN cubin with the VM's ptxas. Appends the tool's output to log. 0 on success.
static int tj_ptx_to_cubin(const char *ptx, size_t n, int sm, tj_buf *cubin, tj_buf *log) {
  char smname[16];
  snprintf(smname, sizeof smname, "sm_%d", sm);
  uint64_t key = tj_hash(tj_hash(0, "ptxas1", 6), smname, strlen(smname));
  key = tj_hash(key, ptx, n);
  if (!tj_cache_get(key, "cubin", cubin) && cubin->n > 4 && !memcmp(cubin->p, "\177ELF", 4)) return 0;
  cubin->n = 0;
  char dir[1024];
  if (tj_workdir(dir, sizeof dir)) { tj_puts(log, "tinyjit: cannot create a working directory\n"); return -1; }
  char in[1100], out[1100], lg[1100];
  snprintf(in, sizeof in, "%s/k.ptx", dir);
  snprintf(out, sizeof out, "%s/k.cubin", dir);
  snprintf(lg, sizeof lg, "%s/ptxas.log", dir);
  if (tj_write(in, ptx, n)) { tj_workdir_done(dir, log); return -1; }
  char ptxas[1100];
  char *argv[] = {(char *)tj_tool("TINYJIT_PTXAS", "ptxas", ptxas, sizeof ptxas), "-m64", "-O3", "--gpu-name", smname,
                  "--output-file", out, in, NULL};
  // one long-lived compiler guest (native/cuda/ptxasd.py) unless TINYJIT_VM=oneshot asks for a boot per compile
  const char *vm = getenv("TINYJIT_VM");
  int rc = tj_run_env(argv, lg, vm && !strcmp(vm, "oneshot") ? NULL : "PTXAS_DAEMON=1");
  tj_read(lg, log);
  if (rc == 0 && !tj_read(out, cubin) && cubin->n > 4 && !memcmp(cubin->p, "\177ELF", 4)) {
    tj_cache_put(key, "cubin", cubin->p, cubin->n);
    tj_workdir_done(dir, log);
    return 0;
  }
  if (rc) { char m[96]; snprintf(m, sizeof m, "tinyjit: ptxas exited with %d\n", rc); tj_puts(log, m); }
  tj_workdir_done(dir, log);
  return -1;
}
