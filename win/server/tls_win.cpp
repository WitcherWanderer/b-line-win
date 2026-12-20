// util/tls.hpp's client side on Schannel: TLS 1.2 / 1.3, the certificate chain and host name checked by Windows against
// its own trust store. One Conn = one connection; the socket stays the caller's.
#include "xenithium/util/tls.hpp"
#include <poll.h>
#include <sys/socket.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>
#undef stat
#undef fstat
#define WIN32_LEAN_AND_MEAN
#define SECURITY_WIN32
#define SCHANNEL_USE_BLACKLISTS
#include <windows.h>
#include <subauth.h>
#include <schannel.h>
#include <security.h>
namespace xenithium::util::tls {
namespace {
struct State {
  CredHandle cred{};
  CtxtHandle ctx{};
  bool have_cred = false, have_ctx = false, eof = false;
  std::wstring host;
  std::string in, plain;  // received and not yet decrypted; decrypted and not yet read
  SecPkgContext_StreamSizes sz{};
  ~State() {
    if (have_ctx) DeleteSecurityContext(&ctx);
    if (have_cred) FreeCredentialsHandle(&cred);
  }
};
std::string why(SECURITY_STATUS s) {
  switch (s) {
    case SEC_E_UNTRUSTED_ROOT: return "the certificate is not trusted";
    case SEC_E_WRONG_PRINCIPAL: return "the certificate is for another host name";
    case SEC_E_CERT_EXPIRED: return "the certificate has expired";
    case SEC_E_CERT_UNKNOWN: return "the certificate is not valid";
    case CRYPT_E_REVOKED: return "the certificate was revoked";
    case SEC_E_ALGORITHM_MISMATCH: return "no common TLS version or cipher";
  }
  char b[48];
  std::snprintf(b, sizeof b, "Schannel error 0x%08lx", static_cast<unsigned long>(s));
  return b;
}
bool wait(int fd, short ev, Deadline dl, std::string &err) {
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(dl - std::chrono::steady_clock::now()).count();
  pollfd p{fd, ev, 0};
  if (left <= 0 || ::poll(&p, 1, static_cast<int>(std::min<long long>(left, INT_MAX))) == 0) return err = "timed out", false;
  return true;
}
bool put(int fd, const char *p, size_t n, Deadline dl, std::string &err) {
  while (n > 0) {
    const ssize_t w = ::send(fd, p, n, 0);
    if (w > 0) p += w, n -= static_cast<size_t>(w);
    else if (errno == EAGAIN) { if (!wait(fd, POLLOUT, dl, err)) return false; }
    else return err = std::string("send: ") + std::strerror(errno), false;
  }
  return true;
}
long more(int fd, std::string &in, Deadline dl, std::string &err) {  // > 0 got some, 0 closed, -1 error
  char b[16384];
  for (;;) {
    if (std::chrono::steady_clock::now() >= dl) return err = "timed out", -1;
    const ssize_t r = ::recv(fd, b, sizeof b, 0);
    if (r > 0) return in.append(b, static_cast<size_t>(r)), static_cast<long>(r);
    if (r == 0) return 0;
    if (errno != EAGAIN) return err = std::string("recv: ") + std::strerror(errno), -1;
    if (!wait(fd, POLLIN, dl, err)) return -1;
  }
}
// The handshake, and TLS 1.3's messages after it (have_ctx, st.in = what DecryptMessage handed back).
bool shake(State &st, int fd, Deadline dl, std::string &err) {
  const DWORD want = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT | ISC_REQ_CONFIDENTIALITY | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM | ISC_REQ_EXTENDED_ERROR;
  bool read = st.have_ctx && st.in.empty();
  for (;;) {
    if (read) {
      if (st.in.size() > (1u << 20)) return err = "TLS handshake: too much data", false;
      const long r = more(fd, st.in, dl, err);
      if (r == 0) err = "the connection closed during the TLS handshake";
      if (r <= 0) return false;
    }
    SecBuffer ib[2] = {{static_cast<ULONG>(st.in.size()), SECBUFFER_TOKEN, st.in.data()}, {0, SECBUFFER_EMPTY, nullptr}}, ob[1] = {{0, SECBUFFER_TOKEN, nullptr}};
    SecBufferDesc id{SECBUFFER_VERSION, 2, ib}, od{SECBUFFER_VERSION, 1, ob};
    DWORD got = 0;
    const bool first = !st.have_ctx;
    const SECURITY_STATUS s = InitializeSecurityContextW(&st.cred, first ? nullptr : &st.ctx, st.host.data(), want, 0, 0, first ? nullptr : &id, 0, first ? &st.ctx : nullptr, &od, &got, nullptr);
    if (first && !FAILED(s)) st.have_ctx = true;
    bool sent = true;
    if (ob[0].pvBuffer) {
      if (ob[0].cbBuffer) sent = put(fd, static_cast<const char *>(ob[0].pvBuffer), ob[0].cbBuffer, dl, err);
      FreeContextBuffer(ob[0].pvBuffer);
    }
    if (s == SEC_E_INCOMPLETE_MESSAGE) { read = true; continue; }
    if (FAILED(s)) return err = "TLS: " + why(s), false;
    if (!sent) return false;
    if (s == SEC_I_INCOMPLETE_CREDENTIALS) { read = false; continue; }  // a client certificate was asked for: go on without one
    if (!first) st.in = ib[1].BufferType == SECBUFFER_EXTRA ? st.in.substr(st.in.size() - ib[1].cbBuffer) : std::string();
    if (s == SEC_E_OK) break;
    if (s != SEC_I_CONTINUE_NEEDED) return err = "TLS: " + why(s), false;
    read = st.in.empty();
  }
  const SECURITY_STATUS q = QueryContextAttributesW(&st.ctx, SECPKG_ATTR_STREAM_SIZES, &st.sz);
  return q == SEC_E_OK ? true : (err = "TLS: " + why(q), false);
}
}
bool available(std::string *) { return true; }
Conn::~Conn() { delete static_cast<State *>(ssl_); }
bool Conn::connect(int fd, const std::string &host, const std::string &ca_file, Deadline dl, std::string &err) {
  if (!ca_file.empty()) return err = "a trust store of your own is not in the Windows build", false;
  delete static_cast<State *>(ssl_);
  auto *st = new State;
  ssl_ = st, fd_ = fd;
  st->host.assign(host.begin(), host.end());  // split_url's host: ASCII, or no certificate matches it
  TLS_PARAMETERS tp{};
  tp.grbitDisabledProtocols = ~static_cast<DWORD>(SP_PROT_TLS1_2_CLIENT | SP_PROT_TLS1_3_CLIENT);
  SCH_CREDENTIALS c{};
  c.dwVersion = SCH_CREDENTIALS_VERSION, c.cTlsParameters = 1, c.pTlsParameters = &tp;
  c.dwFlags = SCH_CRED_AUTO_CRED_VALIDATION | SCH_CRED_NO_DEFAULT_CREDS | SCH_USE_STRONG_CRYPTO;
  const SECURITY_STATUS s = AcquireCredentialsHandleW(nullptr, const_cast<wchar_t *>(UNISP_NAME_W), SECPKG_CRED_OUTBOUND, nullptr, &c, nullptr, nullptr, &st->cred, nullptr);
  if (s != SEC_E_OK) return err = "TLS: " + why(s), false;
  st->have_cred = true;
  return shake(*st, fd, dl, err);
}
bool Conn::accept(int, const std::string &, const std::string &, Deadline, std::string &err) { return err = "TLS servers are not in the Windows build", false; }
bool Conn::write_all(const void *data, size_t n, Deadline dl, std::string &err) {
  State &st = *static_cast<State *>(ssl_);
  const char *p = static_cast<const char *>(data);
  std::vector<char> b;
  while (n > 0) {
    const size_t k = std::min<size_t>(n, st.sz.cbMaximumMessage);
    b.resize(st.sz.cbHeader + k + st.sz.cbTrailer);
    std::memcpy(b.data() + st.sz.cbHeader, p, k);
    SecBuffer sb[4] = {{st.sz.cbHeader, SECBUFFER_STREAM_HEADER, b.data()}, {static_cast<ULONG>(k), SECBUFFER_DATA, b.data() + st.sz.cbHeader},
                       {st.sz.cbTrailer, SECBUFFER_STREAM_TRAILER, b.data() + st.sz.cbHeader + k}, {0, SECBUFFER_EMPTY, nullptr}};
    SecBufferDesc d{SECBUFFER_VERSION, 4, sb};
    const SECURITY_STATUS s = EncryptMessage(&st.ctx, 0, &d, 0);
    if (s != SEC_E_OK) return err = "TLS: " + why(s), false;
    if (!put(fd_, b.data(), sb[0].cbBuffer + sb[1].cbBuffer + sb[2].cbBuffer, dl, err)) return false;
    p += k, n -= k;
  }
  return true;
}
long Conn::read(void *out, size_t n, Deadline dl, std::string &err) {
  State &st = *static_cast<State *>(ssl_);
  bool need = st.in.empty();
  while (st.plain.empty()) {
    if (st.eof) return 0;
    if (need) {
      const long r = more(fd_, st.in, dl, err);
      if (r < 0) return -1;
      if (r == 0) { st.eof = true; return 0; }  // closed without close_notify = the end, as the OpenSSL side has it
    }
    SecBuffer b[4] = {{static_cast<ULONG>(st.in.size()), SECBUFFER_DATA, st.in.data()}, {0, SECBUFFER_EMPTY, nullptr}, {0, SECBUFFER_EMPTY, nullptr}, {0, SECBUFFER_EMPTY, nullptr}};
    SecBufferDesc d{SECBUFFER_VERSION, 4, b};
    const SECURITY_STATUS s = DecryptMessage(&st.ctx, &d, 0, nullptr);
    if (s == SEC_E_INCOMPLETE_MESSAGE) { need = true; continue; }
    if (s == SEC_I_CONTEXT_EXPIRED) { st.eof = true; return 0; }
    if (s != SEC_E_OK && s != SEC_I_RENEGOTIATE) return err = "TLS: " + why(s), -1;
    size_t extra = 0;
    for (const SecBuffer &x : b) {
      if (x.BufferType == SECBUFFER_DATA && x.cbBuffer) st.plain.append(static_cast<const char *>(x.pvBuffer), x.cbBuffer);
      if (x.BufferType == SECBUFFER_EXTRA) extra = x.cbBuffer;
    }
    st.in.erase(0, st.in.size() - extra);
    if (s == SEC_I_RENEGOTIATE && !shake(st, fd_, dl, err)) return -1;
    need = st.in.empty();
  }
  const size_t k = std::min(n, st.plain.size());
  std::memcpy(out, st.plain.data(), k);
  st.plain.erase(0, k);
  return static_cast<long>(k);
}
void Conn::shutdown() {
  auto *st = static_cast<State *>(ssl_);
  if (!st || !st->have_ctx) return;
  DWORD t = SCHANNEL_SHUTDOWN;
  SecBuffer b{sizeof t, SECBUFFER_TOKEN, &t};
  SecBufferDesc d{SECBUFFER_VERSION, 1, &b};
  ApplyControlToken(&st->ctx, &d);  // the socket is closed right after: no close_notify round trip
}
}
