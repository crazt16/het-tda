// Windows (mingw-w64)에서 빌드하기 위한 최소한의 대체: sysconf(_SC_PHYS_PAGES / _SC_PAGESIZE).
// <windows.h>는 넣지 않는다 (min/max, near/far 같은 매크로가 본문과 부딪힘).
#ifndef HET_COMPAT_H
#define HET_COMPAT_H
#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall GlobalMemoryStatusEx(void*);
#ifndef _SC_PHYS_PAGES
#define _SC_PHYS_PAGES 1001
#endif
#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 1002
#endif
#ifndef _SC_PAGE_SIZE
#define _SC_PAGE_SIZE 1002
#endif
static inline long het_sysconf(int k) {
  if (k == _SC_PAGESIZE) return 4096;
  struct { unsigned int len, load; unsigned long long total, avail, tpage, apage, tvirt, avirt, aext; } m;
  m.len = sizeof m;  // 64
  if (!GlobalMemoryStatusEx(&m)) return -1;
  return (long)(m.total / 4096);
}
#define sysconf het_sysconf
#else
#include <unistd.h>
#include <sys/mman.h>
#endif
#endif
