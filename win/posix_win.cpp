#define WIN32_LEAN_AND_MEAN
#include "posix_win.hpp"
#undef stat
#undef fstat
#include <windows.h>
#include <psapi.h>
#include <io.h>
#include <direct.h>
#include <malloc.h>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
namespace {
std::atomic<std::int64_t> g_pos[8192];  // read()'s position per descriptor (read-only files are opened overlapped)
int fail(DWORD e) {
  errno = e == ERROR_INVALID_PARAMETER ? EINVAL : e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT : e == ERROR_ALREADY_EXISTS ? EEXIST
          : e == ERROR_ACCESS_DENIED ? EACCES : e == ERROR_NOT_ENOUGH_MEMORY || e == ERROR_WORKING_SET_QUOTA || e == ERROR_NO_SYSTEM_RESOURCES ? ENOMEM : EIO;
  return -1;
}
struct Ev { HANDLE h = CreateEventA(nullptr, TRUE, FALSE, nullptr); ~Ev() { CloseHandle(h); } };
std::int64_t unix_time(FILETIME f) { return static_cast<std::int64_t>(((std::uint64_t{f.dwHighDateTime} << 32 | f.dwLowDateTime) - 116444736000000000ull) / 10000000ull); }
}
int open(const char *path, int flags, int mode) {
  if (flags & O_DIRECTORY) { errno = ENOTDIR; return -1; }
  if (flags & 3) {
    const int f = _O_BINARY | (flags & 3) | (flags & (O_CREAT | O_TRUNC | O_EXCL));
    return _open(path, f, _S_IREAD | _S_IWRITE);
  }
  HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OVERLAPPED | (flags & O_DIRECT ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
  if (h == INVALID_HANDLE_VALUE) return fail(GetLastError());
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
  if (fd < 0 || fd >= 8192) { if (fd < 0) CloseHandle(h); else _close(fd); errno = EMFILE; return -1; }
  g_pos[fd] = 0;
  return fd;
}
// sockets (posix_net.cpp) are numbers from 1 << 24 up
int (*xen_net_close)(int) = nullptr;
ssize_t (*xen_net_read)(int, void *, size_t) = nullptr;
ssize_t (*xen_net_write)(int, const void *, size_t) = nullptr;
int close(int fd) { return fd >= 1 << 24 ? (xen_net_close && fd < 1 << 30 ? xen_net_close(fd) : 0) : _close(fd); }
ssize_t pread(int fd, void *p, size_t n, off_t off) {
  thread_local Ev ev;
  OVERLAPPED ov{};
  ov.Offset = static_cast<DWORD>(off), ov.OffsetHigh = static_cast<DWORD>(off >> 32), ov.hEvent = ev.h;
  HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  DWORD got = 0;
  if (!ReadFile(h, p, static_cast<DWORD>(n < (1u << 30) ? n : (1u << 30)), nullptr, &ov)) {
    const DWORD e = GetLastError();
    if (e == ERROR_HANDLE_EOF) return 0;
    if (e != ERROR_IO_PENDING) return fail(e);
  }
  if (!GetOverlappedResult(h, &ov, &got, TRUE)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : fail(GetLastError());
  return got;
}
ssize_t read(int fd, void *p, size_t n) {
  if (fd >= 1 << 24) return xen_net_read(fd, p, n);
  const ssize_t r = pread(fd, p, n, g_pos[fd]);
  if (r > 0) g_pos[fd] += r;
  return r;
}
ssize_t write(int fd, const void *p, size_t n) { return fd >= 1 << 24 ? xen_net_write(fd, p, n) : _write(fd, p, static_cast<unsigned>(n < (1u << 30) ? n : (1u << 30))); }
ssize_t pwrite(int fd, const void *p, size_t n, off_t off) {
  const long long at = _telli64(fd);
  if (at < 0 || _lseeki64(fd, off, SEEK_SET) < 0) return -1;
  const ssize_t r = write(fd, p, n);
  _lseeki64(fd, at, SEEK_SET);
  return r;
}
int fsync(int fd) { return _commit(fd); }
int unlink(const char *p) { return _unlink(p); }
int mkdir(const char *p, int) { return _mkdir(p); }
int getpid() { return static_cast<int>(GetCurrentProcessId()); }
char *realpath(const char *p, char *out) {
  if (GetFileAttributesA(p) == INVALID_FILE_ATTRIBUTES) { errno = ENOENT; return nullptr; }
  if (!_fullpath(out, p, 4096)) return nullptr;
  for (char *c = out; *c; ++c) if (*c == '\\') *c = '/';
  return out;
}
int xen_stat(const char *p, struct xen_stat *s) {
  WIN32_FILE_ATTRIBUTE_DATA d;
  if (!GetFileAttributesExA(p, GetFileExInfoStandard, &d)) return fail(GetLastError());
  s->st_mode = d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY ? 0x4000 : 0x8000;
  s->st_size = static_cast<std::int64_t>(std::uint64_t{d.nFileSizeHigh} << 32 | d.nFileSizeLow);
  s->st_mtime = unix_time(d.ftLastWriteTime), s->st_mtim = {s->st_mtime, 0};
  return 0;
}
int xen_fstat(int fd, struct xen_stat *s) {
  BY_HANDLE_FILE_INFORMATION d;
  if (!GetFileInformationByHandle(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &d)) return fail(GetLastError());
  s->st_mode = 0x8000;
  s->st_size = static_cast<std::int64_t>(std::uint64_t{d.nFileSizeHigh} << 32 | d.nFileSizeLow);
  s->st_mtime = unix_time(d.ftLastWriteTime), s->st_mtim = {s->st_mtime, 0};
  return 0;
}
struct DIR { HANDLE h; WIN32_FIND_DATAA d; bool first; dirent e; };
DIR *opendir(const char *p) {
  auto *d = new DIR{};
  d->h = FindFirstFileA((std::string(p) + "/*").c_str(), &d->d), d->first = true;
  if (d->h == INVALID_HANDLE_VALUE) { fail(GetLastError()); delete d; return nullptr; }
  return d;
}
dirent *readdir(DIR *d) {
  if (!d->first && !FindNextFileA(d->h, &d->d)) return nullptr;
  d->first = false;
  strcpy_s(d->e.d_name, d->d.cFileName);
  return &d->e;
}
int closedir(DIR *d) { FindClose(d->h); delete d; return 0; }
void *mmap(void *, size_t n, int, int, int, off_t) {
  void *p = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p) { fail(GetLastError()); return MAP_FAILED; }
  return p;
}
int munmap(void *p, size_t) { return VirtualFree(p, 0, MEM_RELEASE) ? 0 : fail(GetLastError()); }
int madvise(void *, size_t, int) { return 0; }
int mlock(const void *p, size_t n) {  // VirtualLock needs a working-set minimum above the locked size
  SIZE_T lo = 0, hi = 0;
  GetProcessWorkingSetSize(GetCurrentProcess(), &lo, &hi);
  if (!SetProcessWorkingSetSize(GetCurrentProcess(), lo + n + (64u << 20), (hi > lo ? hi : lo) + n + (256u << 20))) return fail(GetLastError());
  return VirtualLock(const_cast<void *>(p), n) ? 0 : fail(GetLastError());
}
int munlock(const void *p, size_t n) { return VirtualUnlock(const_cast<void *>(p), n) ? 0 : fail(GetLastError()); }
long sysconf(int k) {
  SYSTEM_INFO s;
  GetSystemInfo(&s);
  return static_cast<long>(k == _SC_PAGESIZE ? s.dwPageSize : s.dwNumberOfProcessors);
}
int uname(utsname *u) { strcpy_s(u->release, "windows"); return -1; }
int nanosleep(const timespec *t, timespec *) { Sleep(static_cast<DWORD>(t->tv_sec * 1000 + t->tv_nsec / 1000000)); return 0; }
int pthread_setaffinity_np(int, size_t, const cpu_set_t *s) { return SetThreadAffinityMask(GetCurrentThread(), s->m) ? 0 : -1; }
void *xen_aligned_alloc(size_t a, size_t n) { return _aligned_malloc(n, a); }
void xen_aligned_free(void *p) { _aligned_free(p); }
void xen_host_mem(std::uint64_t *total, std::uint64_t *avail, std::uint64_t *rss) {
  MEMORYSTATUSEX m{sizeof m};
  GlobalMemoryStatusEx(&m);
  PROCESS_MEMORY_COUNTERS c{sizeof c};
  K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c);
  *total = m.ullTotalPhys, *avail = m.ullAvailPhys, *rss = c.WorkingSetSize;
}
