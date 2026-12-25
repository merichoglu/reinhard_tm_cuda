#include "reinhard.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>

#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"

namespace fs = std::filesystem;

std::vector<std::string> list_exr(const std::string& dir) {
    std::vector<std::string> files;
    if (!fs::is_directory(dir)) return files;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() == ".exr") {
            files.push_back(e.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool load_exr(const std::string& path, Image& out) {
    float* rgba = nullptr;
    const char* err = nullptr;
    if (LoadEXR(&rgba, &out.w, &out.h, path.c_str(), &err) != TINYEXR_SUCCESS) {
        if (err) {
            std::cerr << "LoadEXR failed (" << path << "): " << err << "\n";
            FreeEXRErrorMessage(err);
        }
        return false;
    }

    size_t n = static_cast<size_t>(out.w) * out.h;
    out.rgb.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = rgba[i * 4 + c];
            out.rgb[i * 3 + c] = (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        }
    }
    std::free(rgba);
    return true;
}

/* ST.2084 PQ EOTF scaled so 100 nits = 1.0 and 10000 nits = 100.0. */
static float pq_to_linear(float v) {
    if (v <= 0.0f) return 0.0f;
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 2523.0f / 32.0f;
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 2413.0f / 128.0f;
    const float c3 = 2392.0f / 128.0f;
    float vp = std::pow(v, 1.0f / m2);
    float num = std::max(vp - c1, 0.0f);
    float den = std::max(c2 - c3 * vp, 1e-6f);
    return 100.0f * std::pow(num / den, 1.0f / m1);
}

static void bt2020_to_bt709(float& r, float& g, float& b) {
    float nr = 1.660491f * r - 0.587641f * g - 0.072850f * b;
    float ng = -0.124550f * r + 1.132900f * g - 0.008349f * b;
    float nb = -0.018151f * r - 0.100579f * g + 1.118730f * b;
    r = std::max(nr, 0.0f);
    g = std::max(ng, 0.0f);
    b = std::max(nb, 0.0f);
}

bool VideoReader::open(const std::string& path) {
    close();
    std::string probe =
        "ffprobe -v error -select_streams v:0 "
        "-show_entries stream=width,height,r_frame_rate,color_transfer,color_primaries "
        "-of default=noprint_wrappers=1 '" + path + "'";
    FILE* pf = popen(probe.c_str(), "r");
    if (!pf) return false;

    char buf[256];
    while (std::fgets(buf, sizeof(buf), pf)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "width") w = std::atoi(v.c_str());
        else if (k == "height") h = std::atoi(v.c_str());
        else if (k == "color_transfer") is_pq = (v == "smpte2084");
        else if (k == "color_primaries") is_bt2020 = (v == "bt2020");
        else if (k == "r_frame_rate") {
            size_t sl = v.find('/');
            double num = std::atof(v.c_str());
            double den = (sl != std::string::npos) ? std::atof(v.c_str() + sl + 1) : 1.0;
            if (den > 0.0 && num > 0.0) fps = static_cast<float>(num / den);
        }
    }
    if (pclose(pf) != 0 || w <= 0 || h <= 0) {
        std::cerr << "ffprobe failed on " << path << "\n";
        return false;
    }

    std::string cmd = "ffmpeg -v fatal -i '" + path + "' -f rawvideo -pix_fmt rgb48le -";
    pipe = popen(cmd.c_str(), "r");
    if (!pipe) return false;
    raw.resize(static_cast<size_t>(w) * h * 3);
    return true;
}

bool VideoReader::read(Image& out) {
    if (!pipe || std::fread(raw.data(), sizeof(uint16_t), raw.size(), pipe) != raw.size()) {
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.resize(raw.size());
    size_t n = static_cast<size_t>(w) * h;
    const float inv = 1.0f / 65535.0f;

    for (size_t i = 0; i < n; ++i) {
        float r = raw[i * 3 + 0] * inv;
        float g = raw[i * 3 + 1] * inv;
        float b = raw[i * 3 + 2] * inv;
        if (is_pq) {
            r = pq_to_linear(r);
            g = pq_to_linear(g);
            b = pq_to_linear(b);
        }
        if (is_bt2020) bt2020_to_bt709(r, g, b);
        out.rgb[i * 3 + 0] = r;
        out.rgb[i * 3 + 1] = g;
        out.rgb[i * 3 + 2] = b;
    }
    return true;
}

void VideoReader::close() {
    if (pipe) {
        pclose(pipe);
        pipe = nullptr;
    }
}

bool VideoWriter::open(const std::string& path, int width, int height, float fps) {
    close();
    w = width;
    h = height;
    /* .mkv is lossless RGB (FFV1) so quality metrics see the tone mapper's exact output. */
    bool lossless = path.size() >= 4 && path.compare(path.size() - 4, 4, ".mkv") == 0;
    std::ostringstream ss;
    ss << "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s "
       << w << "x" << h << " -r " << fps << " -i - ";
    if (lossless) ss << "-c:v ffv1 -level 3 -pix_fmt bgr0 '" << path << "'";
    else ss << "-c:v libx264 -pix_fmt yuv420p -crf 18 '" << path << "'";
    pipe = popen(ss.str().c_str(), "w");
    return pipe != nullptr;
}

bool VideoWriter::write(const uint8_t* rgb8) {
    size_t bytes = static_cast<size_t>(w) * h * 3;
    return pipe && std::fwrite(rgb8, 1, bytes, pipe) == bytes;
}

void VideoWriter::close() {
    if (pipe) {
        pclose(pipe);
        pipe = nullptr;
    }
}
