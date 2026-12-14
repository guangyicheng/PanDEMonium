/* Stand-ins for the two OpenMP calls hbp_decoder_v2.c makes outside
 * #ifdef _OPENMP, so it compiles without an OpenMP runtime (macOS without
 * Homebrew).  Everything else in the file is already guarded; without OpenMP
 * the batched decoder simply runs on one thread. */
#ifndef _OPENMP
static inline int omp_get_thread_num(void) { return 0; }
static inline int omp_get_max_threads(void) { return 1; }
#endif
