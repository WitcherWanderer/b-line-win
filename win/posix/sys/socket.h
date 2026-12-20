// The sockets API the server uses, over Winsock (win/posix_net.cpp). Own declarations: windows.h stays out of the engine's files.
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
using socklen_t = int;
#define AF_UNSPEC 0
#define AF_INET 2
#define AF_INET6 23
#define SOCK_STREAM 1
#define SOCK_NONBLOCK 0x10000
#define SOCK_CLOEXEC 0x20000
#define SOL_SOCKET 0xffff
#define SO_REUSEADDR 4
#define SO_ERROR 0x1007
#define INET6_ADDRSTRLEN 65
#define IPPROTO_TCP 6
#define TCP_NODELAY 1
#define MSG_NOSIGNAL 0
struct sockaddr { unsigned short sa_family; char sa_data[14]; };
struct sockaddr_storage { unsigned short ss_family; char pad_[6]; std::int64_t align_; char pad2_[112]; };
struct in_addr { std::uint32_t s_addr; };
struct in6_addr { std::uint8_t s6_addr[16]; };
struct sockaddr_in { unsigned short sin_family, sin_port; in_addr sin_addr; char sin_zero[8]; };
struct sockaddr_in6 { unsigned short sin6_family, sin6_port; std::uint32_t sin6_flowinfo; in6_addr sin6_addr; std::uint32_t sin6_scope_id; };
struct addrinfo { int ai_flags, ai_family, ai_socktype, ai_protocol; std::size_t ai_addrlen; char *ai_canonname; sockaddr *ai_addr; addrinfo *ai_next; };
#define AI_PASSIVE 1
#define AI_NUMERICSERV 8
int xen_socket(int, int, int);
int xen_bind(int, const void *, int);
int xen_listen(int, int);
int xen_accept(int);
int xen_connect(int, const void *, int);
int xen_getsockopt(int, int, int, void *, int *);
const char *xen_inet_ntop(int, const void *, char *, std::size_t);
int xen_setsockopt(int, int, int, const void *, int);
int xen_getsockname(int, void *, int *);
int xen_getaddrinfo(const char *, const char *, const void *, void **);
void xen_freeaddrinfo(void *);
ssize_t xen_send(int, const void *, std::size_t);
ssize_t xen_recv(int, void *, std::size_t);
inline int socket(int f, int t, int p) { return xen_socket(f, t, p); }
inline int bind(int s, const sockaddr *a, std::size_t n) { return xen_bind(s, a, static_cast<int>(n)); }
inline int listen(int s, int n) { return xen_listen(s, n); }
inline int accept4(int s, sockaddr *, socklen_t *, int) { return xen_accept(s); }
inline int setsockopt(int s, int l, int o, const void *v, socklen_t n) { return xen_setsockopt(s, l, o, v, n); }
inline int connect(int s, const sockaddr *a, std::size_t n) { return xen_connect(s, a, static_cast<int>(n)); }
inline int getsockopt(int s, int l, int o, void *v, socklen_t *n) { return xen_getsockopt(s, l, o, v, n); }
inline const char *inet_ntop(int f, const void *a, char *o, std::size_t n) { return xen_inet_ntop(f, a, o, n); }
inline int getsockname(int s, sockaddr *a, socklen_t *n) { return xen_getsockname(s, a, n); }
inline int getaddrinfo(const char *h, const char *p, const addrinfo *hints, addrinfo **r) { return xen_getaddrinfo(h, p, hints, reinterpret_cast<void **>(r)); }
inline void freeaddrinfo(addrinfo *a) { xen_freeaddrinfo(a); }
inline const char *gai_strerror(int) { return "cannot resolve the host name"; }
inline ssize_t send(int s, const void *p, std::size_t n, int) { return xen_send(s, p, n); }
inline ssize_t recv(int s, void *p, std::size_t n, int) { return xen_recv(s, p, n); }
inline std::uint16_t ntohs(std::uint16_t v) { return static_cast<std::uint16_t>(v << 8 | v >> 8); }
