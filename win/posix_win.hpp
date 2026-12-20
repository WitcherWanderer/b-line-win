// Windows stand-ins for the POSIX calls the engine's loading path uses. Force-included; needs _CRT_DECLARE_NONSTDC_NAMES=0.
#pragma once
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <cstddef>
#include <cstdint>
#include <ctime>
using ssize_t = std::int64_t;
using off_t = std::int64_t;
#define O_RDONLY 0x0
#define O_WRONLY 0x1
#define O_RDWR 0x2
#define O_CREAT 0x100
#define O_TRUNC 0x200
#define O_EXCL 0x400
#define O_CLOEXEC 0x0
#define O_DIRECT 0x10000000
#define O_DIRECTORY 0x20000000
#define S_ISREG(m) (((m) & 0xF000) == 0x8000)
#define S_ISDIR(m) (((m) & 0xF000) == 0x4000)
int open(const char *path, int flags, int mode = 0);
int close(int fd);
ssize_t read(int fd, void *p, size_t n);
ssize_t write(int fd, const void *p, size_t n);
ssize_t pread(int fd, void *p, size_t n, off_t off);
ssize_t pwrite(int fd, const void *p, size_t n, off_t off);
int fsync(int fd);
int unlink(const char *p);
int mkdir(const char *p, int mode);
int getpid();
char *realpath(const char *p, char *out);  // out: 4096 bytes
struct xen_stat { unsigned st_mode; std::int64_t st_size, st_mtime; timespec st_mtim; };
int xen_stat(const char *p, struct xen_stat *s);
int xen_fstat(int fd, struct xen_stat *s);
#define stat xen_stat
#define fstat xen_fstat
struct dirent { char d_name[264]; };
struct DIR;
DIR *opendir(const char *p);
dirent *readdir(DIR *d);
int closedir(DIR *d);
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_PRIVATE 2
#define MAP_ANONYMOUS 32
#define MAP_FAILED (reinterpret_cast<void *>(-1))
#define MADV_HUGEPAGE 14
void *mmap(void *, size_t n, int, int, int, off_t);
int munmap(void *p, size_t n);
int madvise(void *, size_t, int);
int mlock(const void *p, size_t n);
int munlock(const void *p, size_t n);
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_DONTNEED 4
inline int posix_fadvise(int, off_t, off_t, int) { return 0; }
#define _SC_PAGESIZE 30
#define _SC_NPROCESSORS_ONLN 84
long sysconf(int);
struct rlimit { unsigned long long rlim_cur, rlim_max; };
#define RLIMIT_MEMLOCK 8
#define RLIM_INFINITY (~0ull)
inline int getrlimit(int, rlimit *) { return -1; }
struct utsname { char release[64]; };
int uname(utsname *);
int nanosleep(const timespec *, timespec *);
struct cpu_set_t { std::uint64_t m; };
#define CPU_ZERO(s) ((s)->m = 0)
#define CPU_SET(c, s) ((s)->m |= 1ull << (c))
inline int pthread_self() { return 0; }
int pthread_setaffinity_np(int, size_t, const cpu_set_t *);
void *xen_aligned_alloc(size_t align, size_t n);
void xen_aligned_free(void *);
void xen_host_mem(std::uint64_t *total, std::uint64_t *avail, std::uint64_t *rss);
