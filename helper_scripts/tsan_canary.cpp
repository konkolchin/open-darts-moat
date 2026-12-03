// Positive control for tsan_check.py: a data race that a working ThreadSanitizer + Archer setup must report.
// Built in the build job with the compiler and TSan flags of the open-DARTS build and loaded from the checked Python:
//   $CXX -g -O1 -fopenmp -fPIC -shared -fsanitize=thread helper_scripts/tsan_canary.cpp -o libtsan_canary.so
// Every thread adds to the same scalar without synchronization, like the shared `fm` of
// engine_super_mp_cpu::assemble_jacobian_array before it became thread-local. Plain loads and stores only: unlike a
// memset or a lock, they are visible to TSan solely through the instrumentation the compiler inserts, so a library
// built without -fsanitize=thread does not report this race.
extern "C" long tsan_canary_race()
{
  long shared = 0;
#pragma omp parallel
  {
    for (int i = 0; i < 1000; i++)
      shared += i;
  }
  return shared;
}
