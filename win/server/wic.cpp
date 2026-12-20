// WebP, GIF and BMP stills (the first frame) through the Windows Imaging Component; PNG / JPEG never come here.
#include "xenithium/util/video.hpp"
#undef stat
#undef fstat
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <string_view>
namespace xenithium::util {
namespace {
template <class T> struct Com { T *p = nullptr; ~Com() { if (p) p->Release(); } T *operator->() const { return p; } };
struct Init { HRESULT r = CoInitializeEx(nullptr, COINIT_MULTITHREADED); ~Init() { if (SUCCEEDED(r)) CoUninitialize(); } };
}
bool decode_image_ffmpeg(const std::string &bytes, const VideoTools &, double, Image &out, std::string &err) {
  const std::string_view b = bytes;
  const bool webp = b.size() >= 12 && b.substr(0, 4) == "RIFF" && b.substr(8, 4) == "WEBP", gif = b.substr(0, 4) == "GIF8", bmp = b.substr(0, 2) == "BM";
  if (!webp && !gif && !bmp) return err = "PNG, JPEG, WebP, GIF and BMP are read on Windows", false;
  if (bytes.size() > (1u << 30)) return err = "the image file is too large", false;
  const Init com;
  Com<IWICImagingFactory> f;
  Com<IWICStream> s;
  Com<IWICBitmapDecoder> d;
  Com<IWICBitmapFrameDecode> fr;
  Com<IWICFormatConverter> c;
  UINT w = 0, h = 0;
  if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f.p))) || FAILED(f->CreateStream(&s.p)) ||
      FAILED(s->InitializeFromMemory(reinterpret_cast<BYTE *>(const_cast<char *>(bytes.data())), static_cast<DWORD>(bytes.size()))))
    return err = "Windows' image decoder is not available", false;
  if (FAILED(f->CreateDecoderFromStream(s.p, nullptr, WICDecodeMetadataCacheOnDemand, &d.p)) || FAILED(d->GetFrame(0, &fr.p)) || FAILED(fr->GetSize(&w, &h)) || !w || !h)
    return err = webp ? "Windows cannot read this WebP (damaged, or the WebP Image Extension is missing)" : "the image is damaged", false;
  if (static_cast<int64_t>(w) * h > kImageMaxPixels) return err = "image too large (" + std::to_string(w) + " x " + std::to_string(h) + " pixels)", false;
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<uint8_t> px(n * 4);
  if (FAILED(f->CreateFormatConverter(&c.p)) || FAILED(c->Initialize(fr.p, GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)) ||
      FAILED(c->CopyPixels(nullptr, w * 4, static_cast<UINT>(px.size()), px.data())))
    return err = "the image cannot be decoded", false;
  out.w = static_cast<int>(w), out.h = static_cast<int>(h);
  out.rgb.resize(n * 3);
  for (size_t i = 0; i < n; ++i)  // over white, as the PNG path does
    for (int k = 0; k < 3; ++k) out.rgb[3 * i + k] = static_cast<uint8_t>((255 * (255 - px[4 * i + 3]) + px[4 * i + 2 - k] * px[4 * i + 3] + 127) / 255);
  return true;
}
}
