 /* C wrapper around NVIDIA's cuDSS GPU sparse direct solver, callable
 * from Fortran (see CUDSS_SolveSystem in DirectSolve.F90). 
 * Three entry points (factorize, solve, free).
 *
 * Both real (CUDSS_R_64F) and complex (CUDSS_C_64F) double precision are
 * supported. The two are separate Fortran entry points -- cudss_ffactorize /
 * cudss_fsolve and cudss_zfactorize / cudss_zsolve. They share the implementation
 * below and differ only in the element size and the cuDSS value type. The caller
 * passes a matrix in *complex* CSR for the z entries (n complex rows, not the
 * 2n real rows Elmer stores internally).
 *
 * For Single-GPU and 1 MPI task. The CSR matrix is copied to device memory once, at
 * factorize time; only the right-hand side and solution are transferred on
 * every solve.
 *
 * For Multi-GPU Multi-node setup the additional entry points are 
 * cudss_dfactorize_par (double precision real), cudss_zdfactorize_par (double
 * precision complex).
 */

#include "../config.h"
#ifdef HAVE_CUDSS

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef HAVE_MPI
#include <mpi.h>
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef struct {
  cudssHandle_t handle;
  cudssConfig_t config;
  cudssData_t   data;
  cudssMatrix_t Amat, bmat, xmat;

  int    n;    /* order of the owned block (the solve/refactorize dimension) */
  int    nnz;  /* local nnz of the owned block; with n it identifies the
                * sparsity pattern, so a later factorization with the same
                * (n,nnz) is treated as a value-only update (re-run FACTORIZATION
                * on the reused data object, skipping ANALYSIS). */
  size_t esz;  /* element size in bytes: 8 real, 16 complex */

  int   *d_rows;
  int   *d_cols;
  void  *d_vals;
  void  *d_b;
  void  *d_x;

  /* Host copy of the matrix as assembled (0-based, NOT regularized): the iterative
   * refinement needs the true residual, and the arrays identify the sparsity pattern. */
  int    *h_rows, *h_cols;
  double *h_vals;
  int     is_complex;

  /* Gathered mode: every rank sends its rows to rank 0, which alone uses the GPU. */
  int     gathered, rank, size, nloc, nglob;
  int    *cnt, *dsp;          /* owned rows of each rank, and their offsets */
  double *g_b, *g_x;          /* gathered right-hand side and solution (rank 0) */
  int     hybrid_opt;         /* cudss_hybrid and cudss_dev_limit at the analysis */
  double  dev_limit;
  int     hybrid;             /* the hybrid memory mode is on */

#ifdef HAVE_MPI
  /* MGMN only: kept alive for the whole factorization because the cuDSS
   * communication layer holds a pointer to this MPI_Comm, not a copy. */
  MPI_Comm comm;
#endif
} ElmerCUDSS;

#define CUDSS_GB 1073741824.0

static int    cudss_mgmn_note = 0;    /* the multi-GPU note was printed */
/* Hybrid memory mode (part of the factors stays in host memory, slower): -1 only when the system does
 * not fit into the device memory, 0 never, 1 always. */
static int    cudss_hybrid = -1;
static double cudss_dev_limit = 0.0;  /* device memory cuDSS may use in GB, 0: 90 % of what is free */

/* Free device memory. On Windows CUDA counts memory of other programs as available, because the driver
 * can move it out. NVML (part of the driver, as used by nvidia-smi) reports what is really free. */
static size_t cudss_device_free(void)
{
  typedef struct { unsigned long long total, free, used; } nvml_memory;
  typedef int (*init_t)(void);
  typedef int (*handle_t)(const char *, void **);
  typedef int (*info_t)(void *, nvml_memory *);
  static int state = 0;                /* 0 not tried, 1 usable, -1 not available */
  static void *dev = NULL;
  static info_t info = NULL;
  size_t avail = 0, total = 0;
  nvml_memory m;

  if (cudaMemGetInfo(&avail, &total) != cudaSuccess) return 0;
  if (state == 0) {
    char id[32] = "";
    int d = 0;
    init_t init;
    handle_t handle;
#ifdef _WIN32
    HMODULE lib = LoadLibraryExA("nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
#define NVML_SYM(name) (void *)GetProcAddress(lib, name)
#else
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
#define NVML_SYM(name) dlsym(lib, name)
#endif
    state = -1;
    if (lib) {
      init = (init_t)NVML_SYM("nvmlInit_v2");
      handle = (handle_t)NVML_SYM("nvmlDeviceGetHandleByPciBusId_v2");
      info = (info_t)NVML_SYM("nvmlDeviceGetMemoryInfo");
      if (init && handle && info && cudaGetDevice(&d) == cudaSuccess &&
          cudaDeviceGetPCIBusId(id, sizeof(id), d) == cudaSuccess && init() == 0 && handle(id, &dev) == 0) state = 1;
    }
  }
  if (state == 1 && info(dev, &m) == 0 && m.free < avail) avail = (size_t)m.free;
  return avail;
}

/* cudssDestroy unloads the threading library of CUDSS_THREADING_LIB. The worker threads of its OpenMP
 * runtime are still alive then and crash, so keep the library loaded until the process ends. */
static void cudss_keep_threading_lib(void)
{
  static int done = 0;
  const char *lib = getenv("CUDSS_THREADING_LIB");
  if (done++ || !lib) return;
#ifdef _WIN32
  LoadLibraryA(lib);
#else
  dlopen(lib, RTLD_LAZY);
#endif
}

static void cudss_memory_hint(void)
{
  fprintf(stderr, "CUDSS_SolveSystem: not enough GPU memory (%.2f GB free). %s\n", cudss_device_free() / CUDSS_GB,
          cudss_hybrid ? "Free GPU or host memory, or use MUMPS."
                       : "Remove 'cuDSS Hybrid Memory = False', or use MUMPS.");
}

static int cuda_ok(cudaError_t st, const char *what)
{
  if (st != cudaSuccess) {
    fprintf(stderr, "CUDSS_SolveSystem: CUDA call '%s' failed: %s\n",
            what, cudaGetErrorString(st));
    if (st == cudaErrorMemoryAllocation) cudss_memory_hint();
    return 0;
  }
  return 1;
}

static int cudss_ok(cudssStatus_t st, const char *what)
{
  if (st != CUDSS_STATUS_SUCCESS) {
    fprintf(stderr, "CUDSS_SolveSystem: cuDSS call '%s' failed with status %d\n",
            what, (int)st);
    if (st == CUDSS_STATUS_ALLOC_FAILED) cudss_memory_hint();
    return 0;
  }
  return 1;
}


/* Options of the next factorization, set by CUDSS_SolveSystem from the solver keywords. */
static double cudss_regul = 0.0;      /* shift |a_ii|*regul on the diagonal, as with MUMPS */
static int    cudss_refine_max = 10;
static double cudss_refine_tol = 1.0e-15;
static int    cudss_drop = 0;         /* leave out off-diagonal entries that are exactly zero */

/* The last freed gathered context. Elmer rebuilds a constrained matrix in every nonlinear
 * iteration and frees the old one; keeping the context saves the analysis when the pattern
 * is unchanged. One entry only, dropped before anything else is factorized. */
static ElmerCUDSS *cudss_cached = NULL;

static double cudss_now(void)
{
#ifdef HAVE_MPI
  return MPI_Wtime();
#else
  return (double)clock() / CLOCKS_PER_SEC;
#endif
}

void FC_FUNC_(cudss_options,CUDSS_OPTIONS)(double *regul, int *maxit, double *tol, int *dropzeros,
                                              int *hybrid, double *devlimit)
{
  cudss_hybrid = *hybrid;
  cudss_dev_limit = *devlimit;
  cudss_drop = *dropzeros;
  cudss_regul = *regul;
  cudss_refine_max = *maxit;
  cudss_refine_tol = *tol;
}

/* Compact a 1-based CSR matrix in place, leaving out off-diagonal exact zeros. w: 1 real, 2 complex. */
static void cudss_drop_zeros(int n, int *rows, int *cols, double *vals, int w)
{
  int i, j, q = 0, lo = rows[0] - 1;
  for (i = 0; i < n; i++) {
    int hi = rows[i + 1] - 1;
    for (j = lo; j < hi; j++) {
      const double *v = vals + (size_t)w * j;
      if (v[0] == 0.0 && (w == 1 || v[1] == 0.0) && cols[j] != i + 1) continue;
      cols[q] = cols[j];
      memmove(vals + (size_t)w * q, v, w * sizeof(double));
      q++;
    }
    lo = hi;
    rows[i + 1] = q + 1;
  }
}

/* Keep a host copy of the 0-based matrix. Returns 0 when out of memory. */
static int cudss_keep_host(ElmerCUDSS *ctx, int n, int nnz, const int *rows,
                           const int *cols, const void *vals, int is_complex)
{
  size_t nv = (size_t)nnz * (is_complex ? 2 : 1);
  ctx->is_complex = is_complex;
  ctx->h_rows = (int *)malloc((size_t)(n + 1) * sizeof(int));
  ctx->h_cols = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
  ctx->h_vals = (double *)malloc((nv > 0 ? nv : 1) * sizeof(double));
  if (!ctx->h_rows || !ctx->h_cols || !ctx->h_vals) return 0;
  memcpy(ctx->h_rows, rows, (size_t)(n + 1) * sizeof(int));
  memcpy(ctx->h_cols, cols, (size_t)nnz * sizeof(int));
  memcpy(ctx->h_vals, vals, nv * sizeof(double));
  return 1;
}

/* Upload the values to the GPU, with a_ii + regul*|a_ii| on the diagonal if asked for. */
static int cudss_upload_vals(ElmerCUDSS *ctx)
{
  int i, j, w = ctx->is_complex ? 2 : 1, ok;
  size_t nnz = (size_t)ctx->h_rows[ctx->n];
  double *v = ctx->h_vals;

  if (cudss_regul > 0.0) {
    v = (double *)malloc((nnz > 0 ? nnz : 1) * w * sizeof(double));
    if (!v) return 0;
    memcpy(v, ctx->h_vals, nnz * w * sizeof(double));
    for (i = 0; i < ctx->n; i++)
      for (j = ctx->h_rows[i]; j < ctx->h_rows[i + 1]; j++)
        if (ctx->h_cols[j] == i)
          v[(size_t)w * j] += cudss_regul * (w == 2 ? hypot(v[2 * (size_t)j], v[2 * (size_t)j + 1]) : fabs(v[j]));
  }
  ok = cuda_ok(cudaMemcpy(ctx->d_vals, v, nnz * ctx->esz, cudaMemcpyHostToDevice), "memcpy(vals)");
  if (v != ctx->h_vals) free(v);
  return ok;
}

/* r = b - A x with the unregularized matrix. Returns the componentwise backward error
 * max_i |r_i| / (|A||x| + |b|)_i over the rows that are not negligible, and the plain
 * relative residual |r|/|b| in *rel. */
static double cudss_residual(const ElmerCUDSS *ctx, const double *x, const double *b,
                             double *r, double *rel)
{
  int i, j, w = ctx->is_complex ? 2 : 1;
  double omega = 0.0, rn = 0.0, bn = 0.0, amax = 0.0;
  double *act = (double *)malloc((size_t)(ctx->n > 0 ? ctx->n : 1) * sizeof(double));
  if (!act) { *rel = -1.0; return -1.0; }

  for (i = 0; i < ctx->n; i++) {
    if (w == 2) {
      double rr = b[2 * i], ri = b[2 * i + 1], s = hypot(rr, ri);
      for (j = ctx->h_rows[i]; j < ctx->h_rows[i + 1]; j++) {
        const double *a = ctx->h_vals + 2 * (size_t)j, *q = x + 2 * (size_t)ctx->h_cols[j];
        rr -= a[0] * q[0] - a[1] * q[1];
        ri -= a[0] * q[1] + a[1] * q[0];
        s += (fabs(a[0]) + fabs(a[1])) * (fabs(q[0]) + fabs(q[1]));
      }
      r[2 * i] = rr; r[2 * i + 1] = ri; act[i] = s;
      rn += rr * rr + ri * ri; bn += b[2 * i] * b[2 * i] + b[2 * i + 1] * b[2 * i + 1];
    } else {
      double rr = b[i], s = fabs(b[i]);
      for (j = ctx->h_rows[i]; j < ctx->h_rows[i + 1]; j++) {
        rr -= ctx->h_vals[j] * x[ctx->h_cols[j]];
        s += fabs(ctx->h_vals[j] * x[ctx->h_cols[j]]);
      }
      r[i] = rr; act[i] = s;
      rn += rr * rr; bn += b[i] * b[i];
    }
    if (act[i] > amax) amax = act[i];
  }
  for (i = 0; i < ctx->n; i++) {
    double e = w == 2 ? hypot(r[2 * i], r[2 * i + 1]) : fabs(r[i]);
    double s = act[i] > 1e-12 * amax ? act[i] : 1e-12 * amax;
    if (s > 0.0 && e / s > omega) omega = e / s;
  }
  free(act);
  *rel = bn > 0.0 ? sqrt(rn / bn) : sqrt(rn);
  return omega;
}

/* Destroy and null this context's per-factorization state: the three cuDSS matrix
 * descriptors, the data object (numeric factors + MGMN comm registration). */
static void cudss_release_factors(ElmerCUDSS *ctx)
{
  if (!ctx) return;

  if (ctx->Amat) { cudssMatrixDestroy(ctx->Amat); ctx->Amat = NULL; }
  if (ctx->bmat) { cudssMatrixDestroy(ctx->bmat); ctx->bmat = NULL; }
  if (ctx->xmat) { cudssMatrixDestroy(ctx->xmat); ctx->xmat = NULL; }
  if (ctx->data) { cudssDataDestroy(ctx->handle, ctx->data); ctx->data = NULL; }

  if (ctx->d_rows) { cudaFree(ctx->d_rows); ctx->d_rows = NULL; }
  if (ctx->d_cols) { cudaFree(ctx->d_cols); ctx->d_cols = NULL; }
  if (ctx->d_vals) { cudaFree(ctx->d_vals); ctx->d_vals = NULL; }
  if (ctx->d_b)    { cudaFree(ctx->d_b);    ctx->d_b = NULL; }
  if (ctx->d_x)    { cudaFree(ctx->d_x);    ctx->d_x = NULL; }

  free(ctx->h_rows); ctx->h_rows = NULL;
  free(ctx->h_cols); ctx->h_cols = NULL;
  free(ctx->h_vals); ctx->h_vals = NULL;
}

/* Full teardown: drop the factorization, then the handle/config that outlive it
 * across refactorizations, and finally the context itself. */
static void cudss_teardown(ElmerCUDSS *ctx)
{
  if (!ctx) return;

  cudss_release_factors(ctx);
  free(ctx->cnt); free(ctx->dsp); free(ctx->g_b); free(ctx->g_x);

  if (ctx->config) cudssConfigDestroy(ctx->config);
  if (ctx->handle) cudssDestroy(ctx->handle);

  free(ctx);
}

/* mtype: 0 = general (nonsymmetric), 2 = symmetric positive definite. The
 * caller (CUDSS_SolveSystem) is responsible for passing only the upper
 * triangle (including the diagonal) of rows/cols/vals when mtype is 2.
 *
 * There is no value 1 (CUDSS_MTYPE_SYMMETRIC) implemented.
 */
static int    cudss_host_threads = 1;
static double cudss_t_plan = 0.0;   /* time of the last analysis */

static int cudss_analyse(ElmerCUDSS *ctx)
{
  if (ctx->hybrid &&                       /* has to be chosen before the analysis */
      !cudss_ok(cudssConfigSet(ctx->config, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &ctx->hybrid, sizeof(int)),
                "cudssConfigSet(HYBRID_MEMORY_MODE)")) return 0;
  return cudss_ok(cudssExecute(ctx->handle, CUDSS_PHASE_ANALYSIS, ctx->config, ctx->data,
                               ctx->Amat, ctx->xmat, ctx->bmat), "cudssExecute(ANALYSIS)");
}

/* Hybrid memory mode, after the analysis: tell cuDSS how much device memory it may use. */
static int cudss_set_device_limit(ElmerCUDSS *ctx, double budget)
{
  int64_t lim = (int64_t)budget, need = 0;
  size_t got = 0;

  if (!cudss_ok(cudssDataGet(ctx->handle, ctx->data, CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN, &need, sizeof(need), &got),
                "cudssDataGet(HYBRID_DEVICE_MEMORY_MIN)")) return 0;
  if (lim < need) {
    if (ctx->dev_limit > 0.0) {
      fprintf(stderr, "CUDSS_SolveSystem: 'cuDSS Device Memory Limit' is %.3f GB, but this system needs at least %.3f GB\n",
              lim / CUDSS_GB, need / CUDSS_GB);
      return 0;
    }
    fprintf(stderr, "CUDSS_SolveSystem: %.3f GB of GPU memory can be used, but this system needs at least %.3f GB. Trying anyway.\n",
            lim / CUDSS_GB, need / CUDSS_GB);
    lim = need;
  }
  printf("CUDSS: hybrid memory mode, GPU limit %.3f GB, minimum %.3f GB\n", lim / CUDSS_GB, need / CUDSS_GB);
  return cudss_ok(cudssConfigSet(ctx->config, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT, &lim, sizeof(lim)),
                  "cudssConfigSet(HYBRID_DEVICE_MEMORY_LIMIT)");
}

/* Analysis and factorization. By default the system is analysed for device memory only, and again for
 * the hybrid memory mode if the factors turn out not to fit. The first analysis is skipped if the last
 * system of (nearly) this size needed more than can be used now: Elmer solves similar systems in turn. */
static int cudss_analyse_factorize(ElmerCUDSS *ctx, int nnz)
{
  static int last_n = 0, last_nnz = 0;
  static double last_need = 0.0;
  double budget, t = cudss_now();
  int64_t est[16] = {0};
  size_t got = 0;
  cudssStatus_t st;

  ctx->hybrid_opt = cudss_hybrid;
  ctx->dev_limit = cudss_dev_limit;
  ctx->hybrid = cudss_hybrid == 1;
  budget = ctx->dev_limit > 0.0 ? ctx->dev_limit * CUDSS_GB : 0.9 * (double)cudss_device_free();

  if (cudss_hybrid == -1 && !(ctx->n == last_n && abs(nnz - last_nnz) <= nnz / 1000 && last_need > budget)) {
    if (!cudss_analyse(ctx)) return 0;
    last_need = 0.0;
    if (cudssDataGet(ctx->handle, ctx->data, CUDSS_DATA_MEMORY_ESTIMATES, est, sizeof(est), &got) == CUDSS_STATUS_SUCCESS) {
      last_n = ctx->n; last_nnz = nnz; last_need = (double)est[1];     /* peak device memory */
    }
  }
  if (cudss_hybrid == -1 && last_need > budget) {
    printf("CUDSS: %.3f GB of GPU memory needed, %.3f GB can be used: switching to the hybrid memory mode\n",
           last_need / CUDSS_GB, budget / CUDSS_GB);
    ctx->hybrid = 1;
  }
  if ((cudss_hybrid != -1 || ctx->hybrid) && !cudss_analyse(ctx)) return 0;
  cudss_t_plan = cudss_now() - t;
  if (ctx->hybrid && !cudss_set_device_limit(ctx, budget)) return 0;

  st = cudssExecute(ctx->handle, CUDSS_PHASE_FACTORIZATION, ctx->config, ctx->data, ctx->Amat, ctx->xmat, ctx->bmat);
  if (st == CUDSS_STATUS_ALLOC_FAILED && cudss_hybrid == -1 && !ctx->hybrid) {
    printf("CUDSS: out of GPU memory in the factorization: switching to the hybrid memory mode\n");
    ctx->hybrid = 1;                         /* start again with a new data object: this frees the factors */
    cudssDataDestroy(ctx->handle, ctx->data); ctx->data = NULL;
    if (!cudss_ok(cudssDataCreate(ctx->handle, &ctx->data), "cudssDataCreate")) return 0;
    if (ctx->dev_limit <= 0.0) budget = 0.9 * (double)cudss_device_free();
    if (!cudss_analyse(ctx) || !cudss_set_device_limit(ctx, budget)) return 0;
    st = cudssExecute(ctx->handle, CUDSS_PHASE_FACTORIZATION, ctx->config, ctx->data, ctx->Amat, ctx->xmat, ctx->bmat);
  }
  return cudss_ok(st, "cudssExecute(FACTORIZATION)");
}

static ElmerCUDSS *cudss_factorize_impl(int n, int nnz, const int *rows,
                                        const int *cols, const void *vals,
                                        int mtype, int is_complex)
{
  ElmerCUDSS *ctx;
  cudssMatrixType_t mt;
  cudssMatrixViewType_t mv;
  cudssDataType_t vt;

  ctx = (ElmerCUDSS *)calloc(1, sizeof(ElmerCUDSS));
  if (!ctx) {
    fprintf(stderr, "CUDSS_SolveSystem: out of host memory\n");
    return NULL;
  }
  ctx->n = n;
  ctx->esz = is_complex ? 2 * sizeof(double) : sizeof(double);
  vt = is_complex ? CUDSS_C_64F : CUDSS_R_64F;

  switch (mtype) {
    case 2:  
      mt = CUDSS_MTYPE_SPD;     
      mv = CUDSS_MVIEW_UPPER; 
      break;
    default: 
      mt = CUDSS_MTYPE_GENERAL; 
      mv = CUDSS_MVIEW_FULL;  
      break;
  }

  if (!cuda_ok(cudaMalloc((void **)&ctx->d_rows, (size_t)(n + 1) * sizeof(int)), "cudaMalloc(rows)") ||
      !cuda_ok(cudaMalloc((void **)&ctx->d_cols, (size_t)nnz * sizeof(int)), "cudaMalloc(cols)") ||
      !cuda_ok(cudaMalloc(&ctx->d_vals, (size_t)nnz * ctx->esz), "cudaMalloc(vals)") ||
      !cuda_ok(cudaMalloc(&ctx->d_b, (size_t)n * ctx->esz), "cudaMalloc(b)") ||
      !cuda_ok(cudaMalloc(&ctx->d_x, (size_t)n * ctx->esz), "cudaMalloc(x)")) {
    cudss_teardown(ctx);
    return NULL;
  }

  {
    /* convert 1-based (fortran) indices to 0-based (C), aka zero rows */
    int *z_rows = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *z_cols = (int *)malloc((size_t)nnz * sizeof(int));
    int ok, i;

    if (!z_rows || !z_cols) {
      fprintf(stderr, "CUDSS_SolveSystem: out of host memory for index conversion\n");
      free(z_rows);
      free(z_cols);
      cudss_teardown(ctx);
      return NULL;
    }

    for (i = 0; i <= n; i++) z_rows[i] = rows[i] - 1;
    for (i = 0; i < nnz; i++) z_cols[i] = cols[i] - 1;

    ok = cuda_ok(cudaMemcpy(ctx->d_rows, z_rows, (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice), "memcpy(rows)") &&
         cuda_ok(cudaMemcpy(ctx->d_cols, z_cols, (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice), "memcpy(cols)") &&
         cudss_keep_host(ctx, n, nnz, z_rows, z_cols, vals, is_complex) &&
         cudss_upload_vals(ctx);

    free(z_rows);
    free(z_cols);

    if (!ok) {
      cudss_teardown(ctx);
      return NULL;
    }
  }

  if (!cudss_ok(cudssCreate(&ctx->handle), "cudssCreate") ||
      !cudss_ok(cudssConfigCreate(&ctx->config), "cudssConfigCreate") ||
      !cudss_ok(cudssDataCreate(ctx->handle, &ctx->data), "cudssDataCreate")) {
    cudss_teardown(ctx);
    return NULL;
  }

  /* The analysis runs on the host. With cuDSS's threading library in CUDSS_THREADING_LIB it uses
   * ELMER_CUDSS_THREADS threads, by default as many as there are ranks (they are waiting). */
  if (getenv("CUDSS_THREADING_LIB")) {
    const char *e = getenv("ELMER_CUDSS_THREADS");
    int nt = e ? atoi(e) : cudss_host_threads;
    if (nt < 1) nt = 1;
    cudss_keep_threading_lib();
    if (!cudss_ok(cudssSetThreadingLayer(ctx->handle, NULL), "cudssSetThreadingLayer") ||
        !cudss_ok(cudssConfigSet(ctx->config, CUDSS_CONFIG_HOST_NTHREADS, &nt, sizeof(nt)), "cudssConfigSet(HOST_NTHREADS)")) {
      cudss_teardown(ctx);
      return NULL;
    }
  }

  /* Standard (gap-free) CSR: row i's entries run from d_rows[i] to
   * d_rows[i+1]-1, which is the only layout cuDSS supports -- rowEnd must be
   * NULL for it (a non-NULL rowEnd asks for the gapped CSR-3 variant). The
   * index arrays were rebased to zero above, so CUDSS_BASE_ZERO applies. */
  if (!cudss_ok(cudssMatrixCreateCsr(&ctx->Amat, n, n, nnz,
                    ctx->d_rows, NULL, ctx->d_cols, ctx->d_vals,
                    CUDSS_R_32I, CUDSS_R_32I, vt, mt, mv, CUDSS_BASE_ZERO),
                "cudssMatrixCreateCsr") ||
      !cudss_ok(cudssMatrixCreateDn(&ctx->bmat, n, 1, n, ctx->d_b, vt,
                    CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn(b)") ||
      !cudss_ok(cudssMatrixCreateDn(&ctx->xmat, n, 1, n, ctx->d_x, vt,
                    CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn(x)")) {
    cudss_teardown(ctx);
    return NULL;
  }

  if (!cudss_analyse_factorize(ctx, nnz)) {
    cudss_teardown(ctx);
    return NULL;
  }

  return ctx;
}

static int cudss_solve_once(ElmerCUDSS *ctx, int n, void *x, const void *b)
{
  if (!ctx) {
    fprintf(stderr, "CUDSS_SolveSystem: solve called without a factorization\n");
    return 0;
  }

  /* Guards against a real/complex mix-up: the complex path must hand us the
   * complex row count n, not Elmer's 2n real row count. */
  if (n != ctx->n) {
    fprintf(stderr, "CUDSS_SolveSystem: solve called with n=%d but the "
                    "factorization is of order %d\n", n, ctx->n);
    return 0;
  }

  if (!cuda_ok(cudaMemcpy(ctx->d_b, b, (size_t)n * ctx->esz, cudaMemcpyHostToDevice),
               "memcpy(b)"))
    return 0;

  if (!cudss_ok(cudssExecute(ctx->handle, CUDSS_PHASE_SOLVE, ctx->config, ctx->data,
                    ctx->Amat, ctx->xmat, ctx->bmat), "cudssExecute(SOLVE)"))
    return 0;

  return cuda_ok(cudaMemcpy(x, ctx->d_x, (size_t)n * ctx->esz, cudaMemcpyDeviceToHost),
                 "memcpy(x)");
}


/* Solve, then refine against the matrix as assembled (the factors may hold the regularized
 * one). Stops at the tolerance, at the iteration limit, or when a step no longer helps. */
static int cudss_solve_refined(ElmerCUDSS *ctx, int n, double *x, const double *b)
{
  size_t i, m = (size_t)n * (ctx && ctx->is_complex ? 2 : 1);
  double *r, *d, *y, w0, w1, r0, r1, t0 = cudss_now();
  int it = 0;

  if (!cudss_solve_once(ctx, n, x, b)) return 0;
  if (!ctx->h_vals) return 1;
  r = (double *)malloc(m * sizeof(double)); d = (double *)malloc(m * sizeof(double)); y = (double *)malloc(m * sizeof(double));
  if (!r || !d || !y) { free(r); free(d); free(y); return 0; }

  w0 = w1 = cudss_residual(ctx, x, b, r, &r0); r1 = r0;
  while (it < cudss_refine_max && !(w1 <= cudss_refine_tol)) {
    double w2, r2;
    if (!cudss_solve_once(ctx, n, d, r)) { free(r); free(d); free(y); return 0; }
    for (i = 0; i < m; i++) y[i] = x[i] + d[i];
    w2 = cudss_residual(ctx, y, b, r, &r2);
    if (!(w2 < w1)) break;
    memcpy(x, y, m * sizeof(double)); it++;
    r1 = r2;
    if (w2 > 0.5 * w1) { w1 = w2; break; }
    w1 = w2;
  }
  free(r); free(d); free(y);
  printf("CUDSS: refinement steps %d, backward error %.2e -> %.2e, |r|/|b| %.2e -> %.2e, solve time %.3f s\n",
         it, w0, w1, r0, r1, cudss_now() - t0);
  fflush(stdout);
  if (!isfinite(w1)) { fprintf(stderr, "CUDSS_SolveSystem: solution is not finite\n"); return 0; }
  return 1;
}

static int cudss_solve_impl(ElmerCUDSS *ctx, int n, void *x, const void *b)
{
#ifdef HAVE_MPI
  if (ctx && ctx->gathered) {
    int i, ok = 1, w = ctx->esz == 2 * sizeof(double) ? 2 : 1, *c = NULL, *o = NULL;
    if (n != ctx->nloc) {
      fprintf(stderr, "CUDSS_SolveSystem: solve called with n=%d, expected %d\n", n, ctx->nloc);
      MPI_Abort(ctx->comm, 1);
    }
    if (ctx->rank == 0) {
      c = (int *)malloc(ctx->size * sizeof(int)); o = (int *)malloc(ctx->size * sizeof(int));
      for (i = 0; i < ctx->size; i++) { c[i] = w * ctx->cnt[i]; o[i] = w * ctx->dsp[i]; }
    }
    MPI_Gatherv((void *)b, w * n, MPI_DOUBLE, ctx->g_b, c, o, MPI_DOUBLE, 0, ctx->comm);
    if (ctx->rank == 0) ok = cudss_solve_refined(ctx, ctx->nglob, ctx->g_x, ctx->g_b);
    MPI_Bcast(&ok, 1, MPI_INT, 0, ctx->comm);
    if (ok) MPI_Scatterv(ctx->g_x, c, o, MPI_DOUBLE, x, w * n, MPI_DOUBLE, 0, ctx->comm);
    free(c); free(o);
    return ok;
  }
#endif
  return cudss_solve_refined(ctx, n, (double *)x, (const double *)b);
}

ElmerCUDSS *FC_FUNC_(cudss_ffactorize,CUDSS_FFACTORIZE)
    (int *n, int *nnz, int *rows, int *cols, double *vals, int *mtype)
{
  return cudss_factorize_impl(*n, *nnz, rows, cols, vals, *mtype, 0);
}

/* vals holds 2*nnz doubles: interleaved (re,im) pairs, i.e. Fortran
 * COMPLEX(KIND=dp), which is layout-compatible with cuDoubleComplex. */
ElmerCUDSS *FC_FUNC_(cudss_zfactorize,CUDSS_ZFACTORIZE)
    (int *n, int *nnz, int *rows, int *cols, double *vals, int *mtype)
{
  if (cudss_drop) cudss_drop_zeros(*n, rows, cols, vals, 2);   /* the caller's temporary copy */
  return cudss_factorize_impl(*n, rows[*n] - 1, rows, cols, vals, *mtype, 1);
}

void FC_FUNC_(cudss_fsolve,CUDSS_FSOLVE)(ElmerCUDSS **handle, int *n, double *x,
                                         double *b, int *status)
{
  *status = cudss_solve_impl(*handle, *n, x, b);
}

void FC_FUNC_(cudss_zsolve,CUDSS_ZSOLVE)(ElmerCUDSS **handle, int *n, double *x,
                                         double *b, int *status)
{
  *status = cudss_solve_impl(*handle, *n, x, b);
}

void FC_FUNC_(cudss_ffree,CUDSS_FFREE)(ElmerCUDSS **handle)
{
  if (*handle && (*handle)->gathered) {
    if (cudss_cached) cudss_teardown(cudss_cached);
    cudss_cached = *handle;
  } else
    cudss_teardown(*handle);
  *handle = NULL;
}

/* ------------------------------------------------------------------------- *
 * CuDSS multi-GPU multi-node mode
 *
 * Each rank is assumed hold complete fully assembled rows 
 * and there is no overlap and numbering must be contiguous.
 *
 * Reuses cudss_fsolve() and cudss_ffree() from single-task case
 * ------------------------------------------------------------------------- */
#ifdef HAVE_MPI

/* 
 * Distribute devices on node to node local ranks in round-robin manner.
 * */
static void cudss_bind_device(MPI_Comm comm)
{
  MPI_Comm shmcomm;
  int grank, lrank, ndev = 0;

  MPI_Comm_rank(comm, &grank);
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, grank, MPI_INFO_NULL, &shmcomm);
  MPI_Comm_rank(shmcomm, &lrank);
  MPI_Comm_free(&shmcomm);

  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0)
    cudaSetDevice(lrank % ndev);
}

/* nglob/nnz_glob: global order and global nonzero count (cuDSS descriptor
 * metadata, identical on every rank). nloc/nnzloc: the owned rows and their
 * nonzeros this rank actually provides. rows: local CSR offsets (nloc+1,
 * 1-based from Fortran). cols: GLOBAL column indices (1-based). first_row/
 * last_row: 0-based inclusive global range of the owned block (empty rank:
 * first_row > last_row). */
/* Build a fresh factorization on ctx: allocate the device buffers, upload the
 * CSR pattern and values, create the data object and (MGMN) register the
 * communicator, create the matrix descriptors, and run ANALYSIS +
 * FACTORIZATION. Assumes ctx->handle/config/comm layer already exist and
 * ctx->data == NULL (call cudss_release_factors first on a rebuild). Returns 1
 * on success; on failure returns 0 with ctx left for the caller to tear down. */
static int cudss_build_factors(ElmerCUDSS *ctx, int nglob, int nnz_glob,
    int nloc, int nnzloc, int first_row, int last_row, const int *rows,
    const int *cols, const void *vals, int mtype, int is_complex)
{
  cudssMatrixType_t mt;
  cudssMatrixViewType_t mv;
  cudssDataType_t vt = is_complex ? CUDSS_C_64F : CUDSS_R_64F;

  ctx->n   = nloc;              /* the solve works on the owned block */
  ctx->nnz = nnzloc;
  ctx->esz = is_complex ? 2 * sizeof(double) : sizeof(double);

  switch (mtype) {
    case 2:
      mt = CUDSS_MTYPE_SPD;
      mv = CUDSS_MVIEW_UPPER;
      break;
    default:
      mt = CUDSS_MTYPE_GENERAL;
      mv = CUDSS_MVIEW_FULL;
      break;
  }

  /* nloc/nnzloc can be 0 on an empty partition; keep device allocations >0. */
  if (!cuda_ok(cudaMalloc((void **)&ctx->d_rows, (size_t)(nloc + 1) * sizeof(int)), "cudaMalloc(rows)") ||
      !cuda_ok(cudaMalloc((void **)&ctx->d_cols, (size_t)(nnzloc > 0 ? nnzloc : 1) * sizeof(int)), "cudaMalloc(cols)") ||
      !cuda_ok(cudaMalloc(&ctx->d_vals, (size_t)(nnzloc > 0 ? nnzloc : 1) * ctx->esz), "cudaMalloc(vals)") ||
      !cuda_ok(cudaMalloc(&ctx->d_b, (size_t)(nloc > 0 ? nloc : 1) * ctx->esz), "cudaMalloc(b)") ||
      !cuda_ok(cudaMalloc(&ctx->d_x, (size_t)(nloc > 0 ? nloc : 1) * ctx->esz), "cudaMalloc(x)")) {
    return 0;
  }

  /* Modify local rows and offsets to 0-based indexing and copy to device.
   * TODO: Modify on device to get rid of extra memory copy. */
  {
    int *z_rows = (int *)malloc((size_t)(nloc + 1) * sizeof(int));
    int *z_cols = (int *)malloc((size_t)(nnzloc > 0 ? nnzloc : 1) * sizeof(int));
    int ok, i;

    if (!z_rows || !z_cols) {
      fprintf(stderr, "CUDSS_SolveSystem: out of host memory for index conversion\n");
      free(z_rows); free(z_cols);
      return 0;
    }

    for (i = 0; i <= nloc; i++)  z_rows[i] = rows[i] - 1;
    for (i = 0; i < nnzloc; i++) z_cols[i] = cols[i] - 1;

    ok = cuda_ok(cudaMemcpy(ctx->d_rows, z_rows, (size_t)(nloc + 1) * sizeof(int), cudaMemcpyHostToDevice), "memcpy(rows)") &&
         (nnzloc == 0 || cuda_ok(cudaMemcpy(ctx->d_cols, z_cols, (size_t)nnzloc * sizeof(int), cudaMemcpyHostToDevice), "memcpy(cols)")) &&
         (nnzloc == 0 || cuda_ok(cudaMemcpy(ctx->d_vals, vals, (size_t)nnzloc * ctx->esz, cudaMemcpyHostToDevice), "memcpy(vals)"));

    free(z_rows); free(z_cols);
    if (!ok) return 0;
  }

  /* The data object holds the numeric factors and the registered communicator.
   * It is created once per context (here) and then reused across timesteps by
   * the value-only fast path in cudss_dfactorize_par_impl. 
   *
   * cuDSS splits the communicator into a device and a host one. With the MPI
   * (openmpi) comm layer both backends are MPI, so both get the same MPI
   * communicator.  For an NCCL device backend, CUDSS_DATA_COMM_DEVICE would
   * instead take an ncclComm_t and only CUDSS_DATA_COMM_HOST would stay MPI.
   *
   * If you build against an older cuDSS that still has the single
   * CUDSS_DATA_COMM, replace the two calls below with one on CUDSS_DATA_COMM.
   * */
  if (!cudss_ok(cudssDataCreate(ctx->handle, &ctx->data), "cudssDataCreate") ||
      !cudss_ok(cudssDataSet(ctx->handle, ctx->data, CUDSS_DATA_COMM_DEVICE,
                    &ctx->comm, sizeof(&ctx->comm)), "cudssDataSet(COMM_DEVICE)") ||
      !cudss_ok(cudssDataSet(ctx->handle, ctx->data, CUDSS_DATA_COMM_HOST,
                    &ctx->comm, sizeof(&ctx->comm)), "cudssDataSet(COMM_HOST)")) {
    return 0;
  }

  /* Global descriptor (nglob x nglob, nnz_glob) with this rank's LOCAL arrays;
   * SetDistributionRow1d tells cuDSS which global rows the local arrays are. For
   * a complex system nglob/nloc/nnz are complex counts and vt is CUDSS_C_64F. */
  if (!cudss_ok(cudssMatrixCreateCsr(&ctx->Amat, nglob, nglob, nnz_glob,
                    ctx->d_rows, NULL, ctx->d_cols, ctx->d_vals,
                    CUDSS_R_32I, CUDSS_R_32I, vt, mt, mv, CUDSS_BASE_ZERO),
                "cudssMatrixCreateCsr") ||
      !cudss_ok(cudssMatrixSetDistributionRow1d(ctx->Amat, first_row, last_row),
                "cudssMatrixSetDistributionRow1d(A)")) {
    return 0;
  }

  /* b and x share the matrix's owned-block distribution (no overlap). ld is the
   * local leading dimension; for a single RHS the stride is immaterial. */
  if (!cudss_ok(cudssMatrixCreateDn(&ctx->bmat, nglob, 1, nloc > 0 ? nloc : 1,
                    ctx->d_b, vt, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn(b)") ||
      !cudss_ok(cudssMatrixSetDistributionRow1d(ctx->bmat, first_row, last_row),
                "cudssMatrixSetDistributionRow1d(b)") ||
      !cudss_ok(cudssMatrixCreateDn(&ctx->xmat, nglob, 1, nloc > 0 ? nloc : 1,
                    ctx->d_x, vt, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn(x)") ||
      !cudss_ok(cudssMatrixSetDistributionRow1d(ctx->xmat, first_row, last_row),
                "cudssMatrixSetDistributionRow1d(x)")) {
    return 0;
  }

  /* Analysis + factorization are collective over the communicator. */
  if (!cudss_ok(cudssExecute(ctx->handle, CUDSS_PHASE_ANALYSIS, ctx->config, ctx->data,
                    ctx->Amat, ctx->xmat, ctx->bmat), "cudssExecute(ANALYSIS)") ||
      !cudss_ok(cudssExecute(ctx->handle, CUDSS_PHASE_FACTORIZATION, ctx->config, ctx->data,
                    ctx->Amat, ctx->xmat, ctx->bmat), "cudssExecute(FACTORIZATION)")) {
    return 0;
  }

  return 1;
}

/* Value-only update of an existing factorization: upload the new numeric values
 * into the device buffer the matrix descriptor already points at, then rebuild
 * the factors with `numeric_phase`. The data object, matrix descriptors and the
 * cached symbolic ANALYSIS (and, in MGMN, the registered communicator) are all
 * reused -- nothing is created or destroyed here, which is what keeps the
 * distributed path from leaking per timestep. Returns 1 on success, 0 on a CUDA
 * or cuDSS error (the caller tears the context down).
 * ------------------------------------------------------------------------- */
static int cudss_refactor_values(ElmerCUDSS *ctx, const void *vals, int nnzloc,
                                 int numeric_phase)
{
  if (nnzloc > 0 &&
      !cuda_ok(cudaMemcpy(ctx->d_vals, vals, (size_t)nnzloc * ctx->esz,
                          cudaMemcpyHostToDevice), "memcpy(vals)"))
    return 0;

  return cudss_ok(cudssExecute(ctx->handle, numeric_phase, ctx->config,
                      ctx->data, ctx->Amat, ctx->xmat, ctx->bmat),
                  "cudssExecute(numeric refactor)");
}

/* Gathered factorization: the owned block rows of all ranks are collected on rank 0, which
 * factorizes them on its GPU like a serial run. For one GPU per node, where the MGMN mode
 * would only make the ranks share it; needs no cuDSS communication layer. Assembly and
 * post-processing stay parallel. The context lives on every rank; same pattern (compared
 * entry by entry) means a value-only update that skips the analysis. Collective. */
static int cudss_dfactorize_gathered(ElmerCUDSS **ctxp, int nglob, int nloc, int nnzloc,
    int first_row, const int *rows, const int *cols, const void *vals, int mtype,
    int reuse_pivoting, int is_complex, MPI_Comm comm)
{
  ElmerCUDSS *ctx = *ctxp, *f = NULL;
  int i, k, fresh = 0, ok = 1, w = is_complex ? 2 : 1, rank, size, *rl = NULL;
  int *cnt = NULL, *dsp = NULL, *zc = NULL, *zd = NULL, *vc = NULL, *vd = NULL, *fr = NULL;
  int *G = NULL, *gr = NULL, *gc = NULL;
  double *gv = NULL, t0 = cudss_now(), t1;
  const char *what = "analysis+factorization";

  MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &size);
  if (rank == 0) {
    cnt = (int *)malloc(size * sizeof(int)); dsp = (int *)malloc(size * sizeof(int)); fr = (int *)malloc(size * sizeof(int));
    zc = (int *)malloc(size * sizeof(int)); zd = (int *)malloc(size * sizeof(int));
    vc = (int *)malloc(size * sizeof(int)); vd = (int *)malloc(size * sizeof(int));
  }
  MPI_Gather(&nloc, 1, MPI_INT, cnt, 1, MPI_INT, 0, comm);
  MPI_Gather(&nnzloc, 1, MPI_INT, zc, 1, MPI_INT, 0, comm);
  MPI_Gather(&first_row, 1, MPI_INT, fr, 1, MPI_INT, 0, comm);
  if (rank == 0) {
    long long nz = 0; int nr = 0;
    for (i = 0; i < size; i++) {
      dsp[i] = nr; zd[i] = (int)nz; vc[i] = w * zc[i]; vd[i] = (int)(w * nz);
      if (cnt[i] > 0 && fr[i] != nr) ok = 0;     /* rank order must be row order */
      nr += cnt[i]; nz += zc[i];
    }
    if (nr != nglob || w * nz > 2147483647LL) ok = 0;
    if (ok) {
      G = (int *)malloc((size_t)(nglob > 0 ? nglob : 1) * sizeof(int)); gr = (int *)malloc((size_t)(nglob + 1) * sizeof(int));
      gc = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int)); gv = (double *)malloc((size_t)(nz > 0 ? nz : 1) * w * sizeof(double));
      if (!G || !gr || !gc || !gv) ok = 0;
    }
    if (!ok) fprintf(stderr, "CUDSS_SolveSystem: cannot gather the matrix (n=%d of %d, nnz=%lld)\n", nr, nglob, nz);
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
  if (!ok) goto done;

  rl = (int *)malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(int));
  if (!rl) MPI_Abort(comm, 1);
  for (i = 0; i < nloc; i++) rl[i] = rows[i + 1] - rows[i];
  MPI_Gatherv(rl, nloc, MPI_INT, G, cnt, dsp, MPI_INT, 0, comm);
  MPI_Gatherv((void *)cols, nnzloc, MPI_INT, gc, zc, zd, MPI_INT, 0, comm);
  MPI_Gatherv((void *)vals, w * nnzloc, MPI_DOUBLE, gv, vc, vd, MPI_DOUBLE, 0, comm);
  free(rl); rl = NULL;
  t1 = cudss_now();

  if (cudss_cached) {
    if (!ctx) ctx = cudss_cached; else cudss_teardown(cudss_cached);
    cudss_cached = NULL;
  }
  if (!ctx) {
    ctx = (ElmerCUDSS *)calloc(1, sizeof(ElmerCUDSS));
    if (!ctx) MPI_Abort(comm, 1);
  }
  if (rank == 0) {
    gr[0] = 1;                                   /* 1-based, as cudss_factorize_impl expects */
    for (i = 0; i < nglob; i++) gr[i + 1] = gr[i] + G[i];
    if (cudss_drop) cudss_drop_zeros(nglob, gr, gc, gv, w);

    if (ctx->data && ctx->hybrid_opt == cudss_hybrid && ctx->dev_limit == cudss_dev_limit && ctx->n == nglob && ctx->is_complex == is_complex && ctx->h_rows[nglob] == gr[nglob] - 1) {
      int same = 1;
      for (i = 0; same && i <= nglob; i++) same = ctx->h_rows[i] == gr[i] - 1;
      for (k = 0; same && k < gr[nglob] - 1; k++) same = ctx->h_cols[k] == gc[k] - 1;
      if (same) {
        memcpy(ctx->cnt, cnt, size * sizeof(int)); memcpy(ctx->dsp, dsp, size * sizeof(int));
        memcpy(ctx->h_vals, gv, (size_t)(gr[nglob] - 1) * w * sizeof(double));
        ok = cudss_upload_vals(ctx) &&
             cudss_ok(cudssExecute(ctx->handle, reuse_pivoting ? CUDSS_PHASE_REFACTORIZATION : CUDSS_PHASE_FACTORIZATION,
                          ctx->config, ctx->data, ctx->Amat, ctx->xmat, ctx->bmat), "cudssExecute(numeric refactor)");
        what = "factorization only";
        goto timed;
      }
    }
    cudss_host_threads = size;
    cudss_release_factors(ctx);                  /* never two factorizations on the GPU */
    f = cudss_factorize_impl(nglob, gr[nglob] - 1, gr, gc, gv, mtype, is_complex);
    ok = f != NULL;
    if (ok) {
      if (ctx->config) cudssConfigDestroy(ctx->config);
      if (ctx->handle) cudssDestroy(ctx->handle);
      free(ctx->cnt); free(ctx->dsp); free(ctx->g_b); free(ctx->g_x);
      *ctx = *f; free(f); fresh = 1;
      ctx->g_b = (double *)malloc((size_t)(nglob > 0 ? nglob : 1) * w * sizeof(double));
      ctx->g_x = (double *)malloc((size_t)(nglob > 0 ? nglob : 1) * w * sizeof(double));
      ctx->cnt = cnt; ctx->dsp = dsp; cnt = dsp = NULL;
      if (!ctx->g_b || !ctx->g_x) ok = 0;
    }
timed:
    if (ok) {
      cudssExecute(ctx->handle, CUDSS_PHASE_SOLVE, ctx->config, ctx->data, ctx->Amat, ctx->xmat, ctx->bmat); /* waits for the factors */
      printf("CUDSS: n=%d nnz=%d %s, gather %.3f s, %s %.3f s (analysis %.3f s), regularization %.1e\n", nglob, gr[nglob] - 1,
             is_complex ? "complex" : "real", t1 - t0, what, cudss_now() - t1, fresh ? cudss_t_plan : 0.0, cudss_regul);
      fflush(stdout);
    }
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
  ctx->gathered = 1; ctx->rank = rank; ctx->size = size; ctx->nloc = nloc; ctx->nglob = nglob;
  ctx->comm = comm; ctx->is_complex = is_complex; ctx->esz = w * sizeof(double);

done:
  free(cnt); free(dsp); free(fr); free(zc); free(zd); free(vc); free(vd);
  free(G); free(gr); free(gc); free(gv);
  if (!ok) { cudss_teardown(ctx); ctx = NULL; }
  *ctxp = ctx;
  return ok;
}

/* Distributed (MGMN) factorization of the owned block into the matrix's
 * persistent context *ctxp: create it, reuse it as a value-only update, or
 * rebuild it. Returns 1 on success (*ctxp live), 0 on failure (*ctxp NULL).
 *
 * ctxp           in/out persistent context: NULL on the first call, live after.
 * nglob,nnz_glob global order and global nonzero count (same on every rank).
 * nloc,nnzloc    owned rows and their nonzeros this rank provides.
 * first_row,last_row  0-based inclusive global range of the owned block.
 * rows,cols,vals local CSR: row offsets (1-based), GLOBAL column indices
 *                (1-based), values (real, or complex when is_complex).
 * mtype          0 = general, 2 = SPD.
 * reuse_pivoting 0/1: on a value-only update, REFACTORIZATION vs FACTORIZATION.
 * is_complex     0 = real, 1 = complex.
 * comm           MPI communicator of the ranks sharing the system. */
static int cudss_dfactorize_par_impl(ElmerCUDSS **ctxp, int nglob, int nnz_glob,
    int nloc, int nnzloc, int first_row, int last_row, const int *rows,
    const int *cols, const void *vals, int mtype, int reuse_pivoting,
    int is_complex, MPI_Comm comm)
{
  ElmerCUDSS *ctx = *ctxp;

  /* The MGMN mode needs one GPU per rank and a communication layer built for this MPI. */
  if (!getenv("ELMER_CUDSS_MGMN"))
    return cudss_dfactorize_gathered(ctxp, nglob, nloc, nnzloc, first_row, rows, cols, vals,
                                     mtype, reuse_pivoting, is_complex, comm);

  if (cudss_hybrid == 1 && !cudss_mgmn_note++ && first_row == 0)
    fprintf(stderr, "CUDSS_SolveSystem: 'cuDSS Hybrid Memory' is ignored in the multi-GPU mode\n");

  if (ctx == NULL) {
    /* First factorization for this matrix: create the handle, config and comm
     * layer once. cudss_build_factors (below) then creates the data object and
     * registers the communicator, both kept alive across timesteps. */
    ctx = (ElmerCUDSS *)calloc(1, sizeof(ElmerCUDSS));
    if (!ctx) {
      fprintf(stderr, "CUDSS_SolveSystem: out of host memory\n");
      *ctxp = NULL;
      return 0;
    }
    ctx->comm = comm;

    cudss_bind_device(comm);

    /* The communication layer library name is determined compile time as macro
     * definition ELMER_CUDSS_COMMLAYER_NAME. If that is NULL, then fall back to
     * cuDSS default behavior: read the communication layer library name from
     * CUDSS_COMM_LIB environment variable. The comm layer is a property of the
     * handle, so it is set here, once per context. */
    if (!cudss_ok(cudssCreate(&ctx->handle), "cudssCreate") ||
        !cudss_ok(cudssConfigCreate(&ctx->config), "cudssConfigCreate") ||
        !cudss_ok(cudssSetCommLayer(ctx->handle, ELMER_CUDSS_COMMLAYER_NAME), "cudssSetCommLayer")) {
      cudss_teardown(ctx);
      *ctxp = NULL;
      return 0;
    }
  } else if (ctx->data != NULL && nloc == ctx->n && nnzloc == ctx->nnz) {
    /* Same sparsity pattern: value-only update. The data object, matrices,
     * cached symbolic ANALYSIS and the registered communicator are reused.
      */
    int numeric_phase = reuse_pivoting ? CUDSS_PHASE_REFACTORIZATION
                                       : CUDSS_PHASE_FACTORIZATION;
    if (!cudss_refactor_values(ctx, vals, nnzloc, numeric_phase)) {
      cudss_teardown(ctx);
      *ctxp = NULL;
      return 0;
    }
    *ctxp = ctx;
    return 1;
  } else {
    /* Pattern changed (resize/remesh) on a live context: drop the stale data
     * object, matrices and device buffers, then rebuild below. The handle,
     * config and comm layer are kept. */
    cudss_release_factors(ctx);
  }

  if (!cudss_build_factors(ctx, nglob, nnz_glob, nloc, nnzloc, first_row,
                           last_row, rows, cols, vals, mtype, is_complex)) {
    cudss_teardown(ctx);
    *ctxp = NULL;
    return 0;
  }

  *ctxp = ctx;
  return 1;
}
#endif /* HAVE_MPI */

/* Fortran entry point for the distributed (MGMN) factorization of a real
 * system: dereferences the by-reference Fortran arguments and calls
 * cudss_dfactorize_par_impl with is_complex = 0.
 *
 * handle         in/out persistent context (Fortran A % Cudss % Handle): NULL
 *                on the first call, live after, NULL on failure.
 * nglob,nnz_glob global order and global nonzero count (same on every rank).
 * nloc,nnzloc    owned rows and their nonzeros this rank provides.
 * first_row,last_row  0-based inclusive global range of the owned block.
 * rows,cols,vals local CSR: row offsets (1-based), GLOBAL column indices
 *                (1-based), real values.
 * mtype          0 = general, 2 = SPD.
 * reuse_pivoting 0/1: on a value-only update, REFACTORIZATION vs FACTORIZATION.
 * fcomm          Fortran MPI communicator handle of the ranks sharing the system. */
void FC_FUNC_(cudss_dfactorize_par,CUDSS_DFACTORIZE_PAR)
    (ElmerCUDSS **handle, int *nglob, int *nnz_glob, int *nloc, int *nnzloc,
     int *first_row, int *last_row, int *rows, int *cols, double *vals,
     int *mtype, int *reuse_pivoting, int *fcomm)
{
#ifdef HAVE_MPI
  MPI_Comm comm = MPI_Comm_f2c(*fcomm);
  cudss_dfactorize_par_impl(handle, *nglob, *nnz_glob, *nloc, *nnzloc, *first_row,
      *last_row, rows, cols, vals, *mtype, *reuse_pivoting, 0, comm);
#else
  (void)nglob; (void)nnz_glob; (void)nloc; (void)nnzloc; (void)first_row;
  (void)last_row; (void)rows; (void)cols; (void)vals; (void)mtype;
  (void)reuse_pivoting; (void)fcomm;
  fprintf(stderr, "CUDSS_SolveSystem: distributed (MGMN) cuDSS needs MPI\n");
  *handle = NULL;
#endif
}

/* Complex counterpart of cudss_dfactorize_par (calls cudss_dfactorize_par_impl
 * with is_complex = 1). Arguments are as above, except the system is a complex
 * CSR of order nloc: vals holds 2*nnzloc interleaved (re,im) doubles -- i.e.
 * Fortran COMPLEX(KIND=dp), layout-compatible with cuDoubleComplex. */
void FC_FUNC_(cudss_zdfactorize_par,CUDSS_ZDFACTORIZE_PAR)
    (ElmerCUDSS **handle, int *nglob, int *nnz_glob, int *nloc, int *nnzloc,
     int *first_row, int *last_row, int *rows, int *cols, double *vals,
     int *mtype, int *reuse_pivoting, int *fcomm)
{
#ifdef HAVE_MPI
  MPI_Comm comm = MPI_Comm_f2c(*fcomm);
  cudss_dfactorize_par_impl(handle, *nglob, *nnz_glob, *nloc, *nnzloc, *first_row,
      *last_row, rows, cols, vals, *mtype, *reuse_pivoting, 1, comm);
#else
  (void)nglob; (void)nnz_glob; (void)nloc; (void)nnzloc; (void)first_row;
  (void)last_row; (void)rows; (void)cols; (void)vals; (void)mtype;
  (void)reuse_pivoting; (void)fcomm;
  fprintf(stderr, "CUDSS_SolveSystem: distributed (MGMN) cuDSS needs MPI\n");
  *handle = NULL;
#endif
}

#endif /* HAVE_CUDSS */
