// Winsock behind the few socket / epoll / eventfd calls src/server/server.cpp makes. A socket is the number
// xen_net_base + slot, so close() / read() / write() (posix_win.cpp) can tell it from a file descriptor.
#define WIN32_LEAN_AND_MEAN
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <io.h>
#include <mutex>
#include <vector>
#include "posix/sys/epoll.h"
using isz = std::int64_t;
extern int (*xen_net_close)(int);
extern isz (*xen_net_read)(int, void *, size_t);
extern isz (*xen_net_write)(int, const void *, size_t);
namespace {
constexpr int kBase = 1 << 24, kSlots = 8192;
std::atomic<SOCKET> g_s[kSlots];
std::atomic<bool> g_used[kSlots];
int err_of(int e) {
  return e == 0 ? 0 : e == WSAECONNREFUSED ? ECONNREFUSED : e == WSAETIMEDOUT ? ETIMEDOUT : e == WSAENETUNREACH ? ENETUNREACH : e == WSAEHOSTUNREACH ? EHOSTUNREACH : e == WSAEWOULDBLOCK ? EAGAIN : e == WSAEINTR ? EINTR : e == WSAECONNRESET || e == WSAECONNABORTED ? ECONNRESET : e == WSAEADDRINUSE || e == WSAEACCES ? EADDRINUSE
          : e == WSAEADDRNOTAVAIL ? EADDRNOTAVAIL : e == WSAEMFILE || e == WSAENOBUFS ? EMFILE : e == WSAENOTSOCK ? EBADF : EIO;
}
int fail(int e) { errno = err_of(e); return -1; }
int fail() { return fail(WSAGetLastError()); }
int net_close(int);
isz ev_read(int, void *, size_t);
isz ev_write(int, const void *, size_t);
void init() {
  static std::once_flag f;
  std::call_once(f, [] { WSADATA d; WSAStartup(MAKEWORD(2, 2), &d); xen_net_close = net_close, xen_net_read = ev_read, xen_net_write = ev_write; });
}
SOCKET of(int fd) { return fd >= kBase && fd < kBase + kSlots && g_used[fd - kBase] ? g_s[fd - kBase].load() : INVALID_SOCKET; }
int put(SOCKET s) {
  u_long on = 1;
  ioctlsocket(s, FIONBIO, &on);
  SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0);
  for (int i = 0; i < kSlots; ++i) {
    bool no = false;
    if (g_used[i].compare_exchange_strong(no, true)) { g_s[i] = s; return kBase + i; }
  }
  closesocket(s);
  return fail(WSAEMFILE);
}
int net_close(int fd) {
  const SOCKET s = of(fd);
  if (s == INVALID_SOCKET) { errno = EBADF; return -1; }
  g_s[fd - kBase] = INVALID_SOCKET, g_used[fd - kBase] = false;
  return closesocket(s) == 0 ? 0 : fail();
}
struct Reg { int fd; std::uint32_t ev; epoll_data_t data; };
std::vector<Reg> g_reg;  // the server's loop thread only
}
int xen_socket(int f, int t, int p) {
  init();
  const SOCKET s = WSASocketW(f, t & 0xffff, p, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
  return s == INVALID_SOCKET ? fail() : put(s);
}
int xen_bind(int s, const void *a, int n) { return ::bind(of(s), static_cast<const sockaddr *>(a), n) == 0 ? 0 : fail(); }
int xen_listen(int s, int n) { return ::listen(of(s), n) == 0 ? 0 : fail(); }
int xen_accept(int s) {
  const SOCKET c = ::accept(of(s), nullptr, nullptr);
  return c == INVALID_SOCKET ? fail() : put(c);
}
int xen_setsockopt(int s, int l, int o, const void *v, int n) {
  if (l == SOL_SOCKET && o == SO_REUSEADDR) o = SO_EXCLUSIVEADDRUSE;  // Windows' SO_REUSEADDR would let a second server take the port
  return ::setsockopt(of(s), l, o, static_cast<const char *>(v), n) == 0 ? 0 : fail();
}
int xen_connect(int s, const void *a, int n) {
  if (::connect(of(s), static_cast<const sockaddr *>(a), n) == 0) return 0;
  const int e = WSAGetLastError();
  if (e == WSAEWOULDBLOCK) { errno = EINPROGRESS; return -1; }
  return fail(e);
}
int xen_getsockopt(int s, int l, int o, void *v, int *n) {
  if (::getsockopt(of(s), l, o, static_cast<char *>(v), n) != 0) return fail();
  if (l == SOL_SOCKET && o == SO_ERROR) *static_cast<int *>(v) = err_of(*static_cast<int *>(v));
  return 0;
}
const char *xen_inet_ntop(int f, const void *a, char *o, size_t n) { return ::inet_ntop(f, a, o, n); }
int xen_poll1(int fd, int in, int out, int ms) {
  WSAPOLLFD p{of(fd), static_cast<SHORT>((in ? POLLRDNORM : 0) | (out ? POLLWRNORM : 0)), 0};
  const int n = WSAPoll(&p, 1, ms);
  return n < 0 ? fail() : n;
}
int xen_getsockname(int s, void *a, int *n) { return ::getsockname(of(s), static_cast<sockaddr *>(a), n) == 0 ? 0 : fail(); }
int xen_getaddrinfo(const char *h, const char *p, const void *hints, void **r) {
  init();
  return ::getaddrinfo(h, p, static_cast<const addrinfo *>(hints), reinterpret_cast<addrinfo **>(r));
}
void xen_freeaddrinfo(void *a) { if (a) ::freeaddrinfo(static_cast<addrinfo *>(a)); }
isz xen_send(int s, const void *p, size_t n) {
  const int r = ::send(of(s), static_cast<const char *>(p), static_cast<int>(n < (1u << 30) ? n : (1u << 30)), 0);
  return r == SOCKET_ERROR ? fail() : r;
}
isz xen_recv(int s, void *p, size_t n) {
  const int r = ::recv(of(s), static_cast<char *>(p), static_cast<int>(n < (1u << 30) ? n : (1u << 30)), 0);
  return r == SOCKET_ERROR ? fail() : r;
}
// The wake-up event: a UDP socket on 127.0.0.1 connected to itself, so it accepts datagrams from nobody else.
int eventfd(unsigned, int) {
  init();
  const SOCKET s = WSASocketW(AF_INET, SOCK_DGRAM, IPPROTO_UDP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
  if (s == INVALID_SOCKET) return fail();
  sockaddr_in a{};
  a.sin_family = AF_INET, a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  int n = sizeof a;
  if (::bind(s, reinterpret_cast<sockaddr *>(&a), n) != 0 || ::getsockname(s, reinterpret_cast<sockaddr *>(&a), &n) != 0 ||
      ::connect(s, reinterpret_cast<sockaddr *>(&a), n) != 0) {
    const int e = WSAGetLastError();
    closesocket(s);
    return fail(e);
  }
  return put(s);
}
namespace {
isz ev_write(int fd, const void *, size_t n) { return xen_send(fd, "1", 1) == 1 ? static_cast<isz>(n) : -1; }
isz ev_read(int fd, void *, size_t n) {  // takes every wake-up that is queued
  char b[16];
  bool any = false;
  while (xen_recv(fd, b, sizeof b) > 0) any = true;
  return any ? static_cast<isz>(n) : -1;
}
}
int epoll_create1(int) {
  init();
  g_reg.clear();
  return 1 << 30;
}
int epoll_ctl(int, int op, int fd, epoll_event *e) {
  for (size_t i = 0; i < g_reg.size(); ++i)
    if (g_reg[i].fd == fd) {
      if (op == EPOLL_CTL_DEL) g_reg.erase(g_reg.begin() + static_cast<std::ptrdiff_t>(i));
      else g_reg[i].ev = e->events, g_reg[i].data = e->data;
      return 0;
    }
  if (op != EPOLL_CTL_ADD) { errno = ENOENT; return -1; }
  g_reg.push_back({fd, e->events, e->data});
  return 0;
}
int epoll_wait(int, epoll_event *out, int max, int ms) {
  static std::vector<WSAPOLLFD> p;
  p.clear();
  for (const Reg &r : g_reg)
    p.push_back({of(r.fd), static_cast<SHORT>((r.ev & EPOLLIN ? POLLRDNORM : 0) | (r.ev & EPOLLOUT ? POLLWRNORM : 0)), 0});
  const int n = WSAPoll(p.data(), static_cast<ULONG>(p.size()), ms);
  if (n < 0) return fail();
  int k = 0;
  for (size_t i = 0; i < p.size() && k < max && n > 0; ++i) {
    const SHORT v = p[i].revents;
    if (!v) continue;
    std::uint32_t e = 0;
    if (v & (POLLRDNORM | POLLHUP | POLLERR | POLLNVAL)) e |= EPOLLIN;  // a hang-up or error: recv() reads what is left, then reports it
    if (v & POLLHUP) e |= EPOLLRDHUP;
    if (v & POLLWRNORM) e |= EPOLLOUT;
    out[k].events = e, out[k++].data = g_reg[i].data;
  }
  return k;
}
int backtrace(void **f, int n) { return CaptureStackBackTrace(0, static_cast<DWORD>(n), f, nullptr); }
void backtrace_symbols_fd(void *const *f, int n, int fd) {
  for (int i = 0; i < n; ++i) {
    HMODULE m = nullptr;
    char name[MAX_PATH] = "?", line[MAX_PATH + 64];
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCSTR>(f[i]), &m)) GetModuleFileNameA(m, name, sizeof name);
    const char *b = name;
    for (const char *c = name; *c; ++c) if (*c == '\\') b = c + 1;
    const int k = std::snprintf(line, sizeof line, "  %s+0x%llx\n", b, static_cast<unsigned long long>(static_cast<char *>(f[i]) - reinterpret_cast<char *>(m)));
    if (k > 0) _write(fd, line, static_cast<unsigned>(k));
  }
}
