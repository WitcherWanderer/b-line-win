#include "xenithium/arch/hy41/engram.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::hy41 {

namespace {

constexpr size_t kHeaderSize = 64;
constexpr char kMagic[8] = {'H', 'Y', '4', '1', 'E', 'N', 'G', '1'};

uint32_t read_u32_le(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t *p) {
  return static_cast<uint64_t>(read_u32_le(p)) | (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

float read_f32_le(const uint8_t *p) {
  uint32_t u = read_u32_le(p);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

const float *fp8_e4m3fn_table() {
  static const std::array<float, 256> tab = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int sign = (i >> 7) & 1;
      const int exp = (i >> 3) & 0xF;
      const int mant = i & 0x7;
      float val = 0.0f;
      if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
      } else if (exp == 15 && mant == 7) {
        val = std::nanf("");
      } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
      }
      t[static_cast<size_t>(i)] = sign ? -val : val;
    }
    return t;
  }();
  return tab.data();
}

inline int64_t floor_mod(int64_t a, int64_t m) {
  int64_t r = a % m;
  if (r < 0) r += m;
  return r;
}

}  // namespace

float fp8_e4m3fn_to_f32(uint8_t b) { return fp8_e4m3fn_table()[b]; }

uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint16_t h = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) h |= 1u;
    return h;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void decode_engram_row_bf16(const uint8_t row100[100], uint32_t mode, uint16_t out96_bf16[96]) {
  const float scale_f32 = read_f32_le(row100 + 96);
  if (mode == 1) {
    // Bit-exact match to upstream `_fp8_round_trip`:
    //   q.to(bf16) * scale.to(bf16) -> bf16
    const float *tab = fp8_e4m3fn_table();
    const float scale_bf16 = bf16_to_f32(f32_to_bf16_rne(scale_f32));
    for (int i = 0; i < 96; ++i) {
      const float q_bf16 = bf16_to_f32(f32_to_bf16_rne(tab[row100[i]]));
      out96_bf16[i] = f32_to_bf16_rne(q_bf16 * scale_bf16);
    }
  } else {
    // mode == 2: symmetric int8
    for (int i = 0; i < 96; ++i) {
      const float q = static_cast<float>(static_cast<int8_t>(row100[i]));
      out96_bf16[i] = f32_to_bf16_rne(q * scale_f32);
    }
  }
}

EngramLayerReader::~EngramLayerReader() { close(); }

EngramLayerReader::EngramLayerReader(EngramLayerReader &&o) noexcept
    : fd_(o.fd_),
      mm_(o.mm_),
      mm_len_(o.mm_len_),
      layer_idx_(o.layer_idx_),
      mode_(o.mode_),
      n_rows_(o.n_rows_),
      head_dim_(o.head_dim_),
      row_bytes_(o.row_bytes_),
      pad_id_(o.pad_id_),
      backend_(o.backend_),
      lut_(std::move(o.lut_)),
      head_vocab_sizes_(std::move(o.head_vocab_sizes_)),
      head_offsets_(std::move(o.head_offsets_)),
      hash_multipliers_(std::move(o.hash_multipliers_)) {
  o.fd_ = -1;
  o.mm_ = nullptr;
  o.mm_len_ = 0;
}

EngramLayerReader &EngramLayerReader::operator=(EngramLayerReader &&o) noexcept {
  if (this != &o) {
    close();
    fd_ = o.fd_;
    mm_ = o.mm_;
    mm_len_ = o.mm_len_;
    layer_idx_ = o.layer_idx_;
    mode_ = o.mode_;
    n_rows_ = o.n_rows_;
    head_dim_ = o.head_dim_;
    row_bytes_ = o.row_bytes_;
    pad_id_ = o.pad_id_;
    backend_ = o.backend_;
    lut_ = std::move(o.lut_);
    head_vocab_sizes_ = std::move(o.head_vocab_sizes_);
    head_offsets_ = std::move(o.head_offsets_);
    hash_multipliers_ = std::move(o.hash_multipliers_);
    o.fd_ = -1;
    o.mm_ = nullptr;
    o.mm_len_ = 0;
  }
  return *this;
}

void EngramLayerReader::close() {
  if (mm_ != nullptr && mm_ != MAP_FAILED) {
    ::munmap(mm_, mm_len_);
  }
  mm_ = nullptr;
  mm_len_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void EngramLayerReader::open(const std::string &bin_path, const std::string &lut_path, int layer_idx_expected,
                             const std::vector<int64_t> &head_vocab_sizes, const std::vector<int64_t> &head_offsets,
                             const std::vector<int64_t> &hash_multipliers, int pad_id, EngramBackend backend) {
  close();
  if (head_vocab_sizes.size() != 16 || head_offsets.size() != 16 || hash_multipliers.size() != 3) {
    throw std::invalid_argument("hy41::EngramLayerReader: expected 16 heads and 3 hash multipliers");
  }

  // Load little-endian int32 lookup table
  {
    std::ifstream lf(lut_path, std::ios::binary | std::ios::ate);
    if (!lf) throw std::runtime_error("hy41::EngramLayerReader: cannot open lookup table " + lut_path);
    const std::streamsize sz = lf.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("hy41::EngramLayerReader: bad LUT size " + lut_path);
    lf.seekg(0, std::ios::beg);
    lut_.resize(static_cast<size_t>(sz / 4));
    if (!lf.read(reinterpret_cast<char *>(lut_.data()), sz)) {
      throw std::runtime_error("hy41::EngramLayerReader: short read on LUT " + lut_path);
    }
    if (pad_id < 0 || pad_id >= static_cast<int>(lut_.size())) {
      throw std::runtime_error("hy41::EngramLayerReader: pad_id OOB for LUT");
    }
    for (int32_t v : lut_) {
      if (v < 0) throw std::runtime_error("hy41::EngramLayerReader: negative entry in LUT");
    }
  }

  fd_ = ::open(bin_path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("hy41::EngramLayerReader: cannot open " + bin_path);

  try {
    uint8_t hdr[kHeaderSize];
    if (::pread(fd_, hdr, kHeaderSize, 0) != static_cast<ssize_t>(kHeaderSize)) {
      throw std::runtime_error("hy41::EngramLayerReader: truncated header in " + bin_path);
    }
    if (std::memcmp(hdr, kMagic, 8) != 0) {
      throw std::runtime_error("hy41::EngramLayerReader: bad magic in " + bin_path);
    }
    const uint32_t ver = read_u32_le(hdr + 8);
    const uint32_t mode = read_u32_le(hdr + 12);
    const uint32_t lid = read_u32_le(hdr + 16);
    const uint64_t n_rows = read_u64_le(hdr + 20);
    const uint32_t hdim = read_u32_le(hdr + 28);
    const uint32_t rbytes = read_u32_le(hdr + 32);
    if (ver != 1 || (mode != 1 && mode != 2) || hdim != 96 || rbytes != 100) {
      throw std::runtime_error("hy41::EngramLayerReader: unsupported header fields in " + bin_path);
    }
    if (layer_idx_expected >= 0 && static_cast<int>(lid) != layer_idx_expected) {
      throw std::runtime_error("hy41::EngramLayerReader: layer_idx mismatch in " + bin_path);
    }

    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("hy41::EngramLayerReader: fstat failed on " + bin_path);
    if (n_rows > (std::numeric_limits<uint64_t>::max() - kHeaderSize) / static_cast<uint64_t>(rbytes)) {
      throw std::runtime_error("hy41::EngramLayerReader: n_rows overflow in " + bin_path);
    }
    const uint64_t expected_sz = kHeaderSize + n_rows * static_cast<uint64_t>(rbytes);
    if (static_cast<uint64_t>(st.st_size) != expected_sz) {
      throw std::runtime_error("hy41::EngramLayerReader: file size mismatch in " + bin_path);
    }

    // Validate head offsets + vocab sizes fit within n_rows (unsigned overflow-safe)
    for (size_t i = 0; i < 16; ++i) {
      if (head_vocab_sizes[i] <= 0 || head_offsets[i] < 0 ||
          static_cast<uint64_t>(head_offsets[i]) > n_rows ||
          static_cast<uint64_t>(head_vocab_sizes[i]) > n_rows - static_cast<uint64_t>(head_offsets[i])) {
        throw std::runtime_error("hy41::EngramLayerReader: head_vocab_sizes/offsets exceed n_rows");
      }
    }

    if (backend == EngramBackend::mmap) {
      void *m = ::mmap(nullptr, static_cast<size_t>(expected_sz), PROT_READ, MAP_PRIVATE, fd_, 0);
      if (m == MAP_FAILED) throw std::runtime_error("hy41::EngramLayerReader: mmap failed on " + bin_path);
      ::madvise(m, static_cast<size_t>(expected_sz), MADV_RANDOM);
      mm_ = m;
      mm_len_ = static_cast<size_t>(expected_sz);
    }

    layer_idx_ = static_cast<int>(lid);
    mode_ = mode;
    n_rows_ = n_rows;
    head_dim_ = static_cast<int>(hdim);
    row_bytes_ = static_cast<int>(rbytes);
    pad_id_ = pad_id;
    backend_ = backend;
    head_vocab_sizes_ = head_vocab_sizes;
    head_offsets_ = head_offsets;
    hash_multipliers_ = hash_multipliers;
  } catch (...) {
    close();
    throw;
  }
}

void EngramLayerReader::hash_token(int32_t tok_t, int32_t tok_tm1, int32_t tok_tm2, int64_t out_flat_idx[16]) const {
  const int tsize = static_cast<int>(lut_.size());
  auto map_tok = [&](int32_t tid) -> int64_t {
    if (tid < 0 || tid >= tsize) return static_cast<int64_t>(lut_[static_cast<size_t>(pad_id_)]);
    return static_cast<int64_t>(lut_[static_cast<size_t>(tid)]);
  };
  const int64_t m0 = map_tok(tok_t) * hash_multipliers_[0];
  const int64_t m1 = map_tok(tok_tm1) * hash_multipliers_[1];
  const int64_t m2 = map_tok(tok_tm2) * hash_multipliers_[2];
  const int64_t mix2 = m0 ^ m1;
  const int64_t mix3 = mix2 ^ m2;
  for (int h = 0; h < 8; ++h) {
    out_flat_idx[h] = head_offsets_[static_cast<size_t>(h)] + floor_mod(mix2, head_vocab_sizes_[static_cast<size_t>(h)]);
  }
  for (int h = 8; h < 16; ++h) {
    out_flat_idx[h] = head_offsets_[static_cast<size_t>(h)] + floor_mod(mix3, head_vocab_sizes_[static_cast<size_t>(h)]);
  }
}

void EngramLayerReader::lookup_rows_bf16(const int64_t *flat_indices, int n_indices, uint16_t *out_bf16) const {
  if (n_indices <= 0) return;
  if (backend_ == EngramBackend::mmap && mm_ != nullptr) {
    const uint8_t *base = static_cast<const uint8_t *>(mm_);
    for (int i = 0; i < n_indices; ++i) {
      const int64_t r = flat_indices[i];
      if (r < 0 || static_cast<uint64_t>(r) >= n_rows_) {
        throw std::out_of_range("hy41::EngramLayerReader: mmap row index OOB");
      }
      decode_engram_row_bf16(base + kHeaderSize + static_cast<size_t>(r) * 100u, mode_, out_bf16 + static_cast<size_t>(i) * 96u);
    }
    return;
  }

  // pread path: multi-threaded for high NVMe queue depth on multi-token prefills
  auto worker = [&](int i0, int i1) {
    uint8_t row[100];
    for (int i = i0; i < i1; ++i) {
      const int64_t r = flat_indices[i];
      if (r < 0 || static_cast<uint64_t>(r) >= n_rows_) {
        throw std::out_of_range("hy41::EngramLayerReader: pread row index OOB");
      }
      const off_t off = static_cast<off_t>(kHeaderSize + static_cast<uint64_t>(r) * 100u);
      const ssize_t got = ::pread(fd_, row, 100, off);
      if (got != 100) throw std::runtime_error("hy41::EngramLayerReader: short pread");
      decode_engram_row_bf16(row, mode_, out_bf16 + static_cast<size_t>(i) * 96u);
    }
  };

  if (n_indices < 32) {
    worker(0, n_indices);
  } else {
    const int n_threads = std::min(16, (n_indices + 15) / 16);
    std::vector<std::thread> pool;
    std::exception_ptr err;
    std::mutex err_mu;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      const int i0 = (n_indices * t) / n_threads;
      const int i1 = (n_indices * (t + 1)) / n_threads;
      pool.emplace_back([&, i0, i1]() {
        try {
          worker(i0, i1);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!err) err = std::current_exception();
        }
      });
    }
    for (auto &th : pool) th.join();
    if (err) std::rethrow_exception(err);
  }
}

void EngramStore::open(const std::string &engram_dir, EngramBackend backend) {
  namespace fs = std::filesystem;
  const fs::path meta_p = fs::path(engram_dir) / "engram_meta.json";
  std::ifstream mf(meta_p, std::ios::binary);
  if (!mf) throw std::runtime_error("hy41::EngramStore: cannot open " + meta_p.string());
  std::ostringstream ss;
  ss << mf.rdbuf();
  json::Value root;
  if (!json::parse(ss.str(), root) || !root.is_object()) {
    throw std::runtime_error("hy41::EngramStore: invalid JSON in " + meta_p.string());
  }
  const int pad_id = root.get("engram_pad_id") && root.get("engram_pad_id")->is_number()
                         ? static_cast<int>(root.get("engram_pad_id")->num)
                         : 120002;
  const json::Value *layers_obj = root.get_object("layers");
  if (!layers_obj) throw std::runtime_error("hy41::EngramStore: missing 'layers' in engram_meta.json");

  static constexpr int kLayerIds[4] = {1, 11, 21, 31};
  layers_.clear();
  layers_.resize(4);
  for (int slot = 0; slot < 4; ++slot) {
    const std::string key = std::to_string(kLayerIds[slot]);
    const json::Value *lo = layers_obj->get_object(key.c_str());
    if (!lo) throw std::runtime_error("hy41::EngramStore: missing layer " + key + " in engram_meta.json");
    const std::string *fn = lo->get_string("file");
    const std::string *lfn = lo->get_string("lookup_table_file");
    if (!fn || !lfn) throw std::runtime_error("hy41::EngramStore: missing file/lookup_table_file for layer " + key);

    auto read_i64_arr = [&](const char *k) -> std::vector<int64_t> {
      const json::Value *a = lo->get_array(k);
      if (!a) throw std::runtime_error(std::string("hy41::EngramStore: missing ") + k);
      std::vector<int64_t> out;
      out.reserve(a->arr.size());
      for (const auto &v : a->arr) out.push_back(static_cast<int64_t>(v.num));
      return out;
    };
    const auto hvs = read_i64_arr("head_vocab_sizes");
    const auto offs = read_i64_arr("head_offsets");
    const auto mults = read_i64_arr("hash_multipliers");

    layers_[static_cast<size_t>(slot)].open(
        (fs::path(engram_dir) / *fn).string(),
        (fs::path(engram_dir) / *lfn).string(),
        kLayerIds[slot], hvs, offs, mults, pad_id, backend);
  }
  dir_ = engram_dir;
  backend_ = backend;
}

void EngramStore::lookup_batch_bf16(int slot, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                                    const int32_t *tok_tm2, uint16_t *out_bf16) const {
  if (rows <= 0) return;
  const auto &lr = layers_.at(static_cast<size_t>(slot));
  std::vector<int64_t> flat(static_cast<size_t>(rows) * 16u);
  for (int r = 0; r < rows; ++r) {
    lr.hash_token(tok_t[r], tok_tm1[r], tok_tm2[r], flat.data() + static_cast<size_t>(r) * 16u);
  }
  lr.lookup_rows_bf16(flat.data(), rows * 16, out_bf16);
}

std::string EngramStore::resolve_dir(const std::string &model_dir, const std::string &explicit_dir) {
  namespace fs = std::filesystem;
  auto valid = [](const fs::path &p) -> bool {
    return fs::exists(p / "engram_meta.json") && fs::exists(p / "engram_L1.bin");
  };
  if (!explicit_dir.empty()) {
    if (valid(explicit_dir)) return explicit_dir;
    throw std::runtime_error("hy41: --engram-tables does not contain engram_meta.json + engram_L1.bin: " + explicit_dir);
  }
  if (const char *env = std::getenv("XEN_HY41_ENGRAM_DIR"); env && *env) {
    if (valid(env)) return std::string(env);
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> candidates = {
      md / "Engram-FP8",
      md / "engram-fp8",
      md.parent_path() / "Engram-FP8",
      md.parent_path() / "engram-fp8",
      md.parent_path().parent_path() / "engram-fp8",
  };
  for (const auto &c : candidates) {
    if (valid(c)) return fs::canonical(c).string();
  }
  return {};
}

}  // namespace xenithium::arch::hy41
