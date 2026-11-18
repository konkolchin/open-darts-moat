// No-op stand-in for the ThreadSanitizer runtime (libclang_rt.tsan), so that a TSan build of open-DARTS can
// also be checked with Valgrind (valgrind-check preloads it, see TSAN_STUB_LIB in helper_scripts/valgrind_check.py).
// The real runtime cannot run under Valgrind: it reserves terabytes of shadow memory at fixed addresses and replaces
// malloc. Here the per-access hooks do nothing and the memory and atomic entry points do the operation itself, so
// the code behaves as if uninstrumented: Memcheck still sees every heap block and every load and store. An entry
// point that the compiler emits but this file lacks fails the import with "undefined symbol", never silently.
// Build without -fsanitize=thread: cc -O2 -fPIC -shared -o libtsan_stub.so helper_scripts/tsan_stub.c
#include <string.h>

typedef unsigned long uptr;

void __tsan_init(void) {}
void __tsan_func_entry(void *pc) { (void)pc; }
void __tsan_func_exit(void) {}
void __tsan_vptr_read(void **p) { (void)p; }
void __tsan_vptr_update(void **p, void *v) { (void)p, (void)v; }
void __tsan_read_range(void *a, uptr n) { (void)a, (void)n; }
void __tsan_write_range(void *a, uptr n) { (void)a, (void)n; }

#define ACCESS(n)                                                \
  void __tsan_read##n(void *a) { (void)a; }                      \
  void __tsan_write##n(void *a) { (void)a; }                     \
  void __tsan_unaligned_read##n(const void *a) { (void)a; }      \
  void __tsan_unaligned_write##n(void *a) { (void)a; }
ACCESS(1) ACCESS(2) ACCESS(4) ACCESS(8) ACCESS(16)

void *__tsan_memcpy(void *d, const void *s, uptr n) { return memcpy(d, s, n); }
void *__tsan_memmove(void *d, const void *s, uptr n) { return memmove(d, s, n); }
void *__tsan_memset(void *d, int c, uptr n) { return memset(d, c, n); }

// Atomics, with the signatures of compiler-rt's tsan_interface_atomic.h (memory orders passed as int).
// Every operation is done sequentially consistent, which is never weaker than the order asked for.
#define SC __ATOMIC_SEQ_CST
#define RMW(b, T, op) \
  T __tsan_atomic##b##_##op(volatile T *a, T v, int mo) { (void)mo; return __atomic_##op(a, v, SC); }
#define ATOMICS(b, T)                                                                                 \
  T __tsan_atomic##b##_load(const volatile T *a, int mo) { (void)mo; return __atomic_load_n(a, SC); } \
  void __tsan_atomic##b##_store(volatile T *a, T v, int mo) { (void)mo; __atomic_store_n(a, v, SC); } \
  T __tsan_atomic##b##_exchange(volatile T *a, T v, int mo) { (void)mo; return __atomic_exchange_n(a, v, SC); } \
  RMW(b, T, fetch_add) RMW(b, T, fetch_sub) RMW(b, T, fetch_and) RMW(b, T, fetch_or)                \
  RMW(b, T, fetch_xor) RMW(b, T, fetch_nand)                                                          \
  int __tsan_atomic##b##_compare_exchange_strong(volatile T *a, T *c, T v, int mo, int fmo)           \
  { (void)mo, (void)fmo; return __atomic_compare_exchange_n(a, c, v, 0, SC, SC); }                   \
  int __tsan_atomic##b##_compare_exchange_weak(volatile T *a, T *c, T v, int mo, int fmo)             \
  { (void)mo, (void)fmo; return __atomic_compare_exchange_n(a, c, v, 1, SC, SC); }                   \
  T __tsan_atomic##b##_compare_exchange_val(volatile T *a, T c, T v, int mo, int fmo)                \
  { (void)mo, (void)fmo; __atomic_compare_exchange_n(a, &c, v, 0, SC, SC); return c; }
ATOMICS(8, char) ATOMICS(16, short) ATOMICS(32, int) ATOMICS(64, long)

void __tsan_atomic_thread_fence(int mo) { (void)mo; __atomic_thread_fence(SC); }
void __tsan_atomic_signal_fence(int mo) { (void)mo; __atomic_signal_fence(SC); }
