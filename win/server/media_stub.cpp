// Video input is not in the Windows build: the calls exist, and answer so.
#include "xenithium/util/video.hpp"
namespace xenithium::util {
namespace { const char *const kNo = "video input is not in the Windows build"; }
std::vector<std::string> ffmpeg_install_paths() { return {}; }
bool find_video_tools(const std::string &, VideoTools &, std::string &why) { return why = kNo, false; }
bool probe_video(const std::string &, const VideoTools &, double, VideoInfo &, std::string &err) { return err = kNo, false; }
bool decode_video_frames(const std::string &, const VideoTools &, const std::vector<int64_t> &, double, const std::function<bool(size_t, Image &&)> &, size_t &n, std::string &err) { return n = 0, err = kNo, false; }
std::string data_url_type(const std::string &) { return {}; }
}
