#include "io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>

#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

static std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

static bool has_exr_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext == ".exr";
}

std::vector<std::string> list_exr_frames(const std::string& dir) {
    std::vector<std::string> files;
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        return files;
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && has_exr_ext(entry.path())) {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool load_exr(const std::string& path, Image& out) {
    float* rgba = nullptr;
    int w = 0;
    int h = 0;
    const char* err = nullptr;

    int ret = LoadEXR(&rgba, &w, &h, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS) {
        if (err) {
            std::cerr << "LoadEXR failed (" << path << "): " << err << "\n";
            FreeEXRErrorMessage(err);
        }
        return false;
    }

    out.w = w;
    out.h = h;
    size_t n = static_cast<size_t>(w) * h;
    out.rgb.resize(n * 3);

    for (size_t i = 0; i < n; ++i) {
        float r = rgba[i * 4 + 0];
        float g = rgba[i * 4 + 1];
        float b = rgba[i * 4 + 2];
        /* Clamp negative sensor noise and NaNs so log luminance stays finite. */
        out.rgb[i * 3 + 0] = (std::isfinite(r) && r > 0.0f) ? r : 0.0f;
        out.rgb[i * 3 + 1] = (std::isfinite(g) && g > 0.0f) ? g : 0.0f;
        out.rgb[i * 3 + 2] = (std::isfinite(b) && b > 0.0f) ? b : 0.0f;
    }

    std::free(rgba);
    return true;
}

bool save_png(const std::string& path, int w, int h, const uint8_t* rgb8) {
    return stbi_write_png(path.c_str(), w, h, 3, rgb8, w * 3) != 0;
}

/* ST.2084 PQ EOTF scaled so 100 nits maps to 1.0 and 10000 nits maps to 100.0. */
static float pq_to_linear(float v) {
    if (v <= 0.0f) {
        return 0.0f;
    }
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

static float hlg_to_linear(float v) {
    const float a = 0.17883277f;
    const float b = 0.28466892f;
    const float c = 0.55991073f;
    float linear = 0.0f;
    if (v <= 0.5f) {
        linear = (v * v) / 3.0f;
    } else {
        linear = (std::exp((v - c) / a) + b) / 12.0f;
    }
    return 10.0f * linear;
}

static float srgb_to_linear(float v) {
    if (v <= 0.04045f) {
        return v / 12.92f;
    }
    return std::pow((v + 0.055f) / 1.055f, 2.4f);
}

static void bt2020_to_bt709(float& r, float& g, float& b) {
    float nr = 1.660491f * r - 0.587641f * g - 0.072850f * b;
    float ng = -0.124550f * r + 1.132900f * g - 0.008349f * b;
    float nb = -0.018151f * r - 0.100579f * g + 1.118730f * b;
    r = nr > 0.0f ? nr : 0.0f;
    g = ng > 0.0f ? ng : 0.0f;
    b = nb > 0.0f ? nb : 0.0f;
}

bool probe_video(const std::string& path, VideoInfo& info) {
    std::string cmd =
        "ffprobe -v error -select_streams v:0 "
        "-show_entries stream=width,height,r_frame_rate,color_transfer,color_primaries "
        "-of default=noprint_wrappers=1 " + shell_quote(path);

    FILE* p = popen(cmd.c_str(), "r");
    if (!p) {
        return false;
    }

    char buf[256];
    while (std::fgets(buf, sizeof(buf), p)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        size_t eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);

        if (k == "width") {
            info.w = std::atoi(v.c_str());
        } else if (k == "height") {
            info.h = std::atoi(v.c_str());
        } else if (k == "r_frame_rate") {
            size_t slash = v.find('/');
            if (slash != std::string::npos) {
                double num = std::atof(v.substr(0, slash).c_str());
                double den = std::atof(v.substr(slash + 1).c_str());
                if (den > 0.0) {
                    info.fps = static_cast<float>(num / den);
                }
            } else {
                float f = static_cast<float>(std::atof(v.c_str()));
                if (f > 0.0f) {
                    info.fps = f;
                }
            }
        } else if (k == "color_transfer") {
            info.is_pq = (v == "smpte2084");
            info.is_hlg = (v == "arib-std-b67");
        } else if (k == "color_primaries") {
            info.is_bt2020 = (v == "bt2020");
        }
    }

    int status = pclose(p);
    return status == 0 && info.w > 0 && info.h > 0;
}

bool VideoReader::open(const std::string& path) {
    close();
    if (!probe_video(path, info)) {
        std::cerr << "ffprobe failed on " << path << "\n";
        return false;
    }

    std::string cmd =
        "ffmpeg -v fatal -i " + shell_quote(path) +
        " -f rawvideo -pix_fmt rgb48le -";

    pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        return false;
    }

    raw_buf.resize(static_cast<size_t>(info.w) * info.h * 3);
    return true;
}

bool VideoReader::read_frame(Image& out) {
    if (!pipe) {
        return false;
    }

    size_t count = raw_buf.size();
    size_t got = std::fread(raw_buf.data(), sizeof(uint16_t), count, pipe);
    if (got != count) {
        return false;
    }

    out.w = info.w;
    out.h = info.h;
    out.rgb.resize(count);

    size_t pixels = static_cast<size_t>(info.w) * info.h;
    const float inv65535 = 1.0f / 65535.0f;

    for (size_t i = 0; i < pixels; ++i) {
        float r = raw_buf[i * 3 + 0] * inv65535;
        float g = raw_buf[i * 3 + 1] * inv65535;
        float b = raw_buf[i * 3 + 2] * inv65535;

        if (info.is_pq) {
            r = pq_to_linear(r);
            g = pq_to_linear(g);
            b = pq_to_linear(b);
        } else if (info.is_hlg) {
            r = hlg_to_linear(r);
            g = hlg_to_linear(g);
            b = hlg_to_linear(b);
        } else {
            r = srgb_to_linear(r);
            g = srgb_to_linear(g);
            b = srgb_to_linear(b);
        }

        if (info.is_bt2020) {
            bt2020_to_bt709(r, g, b);
        }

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

    std::ostringstream ss;
    ss << "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s "
       << w << "x" << h << " -r " << fps
       << " -i - -c:v libx264 -pix_fmt yuv420p -crf 18 "
       << shell_quote(path);

    pipe = popen(ss.str().c_str(), "w");
    return pipe != nullptr;
}

bool VideoWriter::write_frame(const uint8_t* rgb8) {
    if (!pipe) {
        return false;
    }
    size_t bytes = static_cast<size_t>(w) * h * 3;
    return std::fwrite(rgb8, 1, bytes, pipe) == bytes;
}

void VideoWriter::close() {
    if (pipe) {
        pclose(pipe);
        pipe = nullptr;
    }
}

Image make_synthetic_frame(int frame_idx, int w, int h) {
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3);

    /* Hard scene cut at frame 60 to test temporal history reset. */
    bool dark_scene = (frame_idx >= 60);
    float ambient = dark_scene ? 0.08f : 0.6f;

    /* Fast flicker on a bright lamp so raw per-frame TMO visibly pumps. */
    float strobe = 1.0f + 0.85f * std::sin(frame_idx * 1.15f);
    if (frame_idx % 7 == 0) {
        strobe += 2.2f;
    }

    float t = static_cast<float>(frame_idx) / 120.0f;
    float spot_x = (0.2f + 0.6f * t) * w;
    float spot_y = (0.45f + 0.15f * std::sin(frame_idx * 0.15f)) * h;
    float spot_r2 = (0.09f * h) * (0.09f * h);

    float lamp_x = 0.78f * w;
    float lamp_y = 0.25f * h;
    float lamp_r2 = (0.07f * h) * (0.07f * h);

    for (int y = 0; y < h; ++y) {
        float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            float nx = static_cast<float>(x) / static_cast<float>(w);

            float r = ambient * (0.3f + 1.2f * nx);
            float g = ambient * (0.25f + 0.8f * (1.0f - ny));
            float b = ambient * (dark_scene ? 1.4f : 0.4f);

            /* High-contrast grid blocks to expose local scale-jump flicker at edges. */
            if (((x / 64) + (y / 64)) % 2 == 0 && ny > 0.55f) {
                r *= 0.25f;
                g *= 0.25f;
                b *= 0.25f;
            }

            float dx1 = x - spot_x;
            float dy1 = y - spot_y;
            float d1 = dx1 * dx1 + dy1 * dy1;
            if (d1 < spot_r2 * 4.0f) {
                float w1 = std::exp(-d1 / spot_r2);
                r += 35.0f * w1;
                g += 28.0f * w1;
                b += 18.0f * w1;
            }

            float dx2 = x - lamp_x;
            float dy2 = y - lamp_y;
            float d2 = dx2 * dx2 + dy2 * dy2;
            if (d2 < lamp_r2 * 6.0f) {
                float w2 = std::exp(-d2 / lamp_r2) * strobe;
                r += 45.0f * w2;
                g += 40.0f * w2;
                b += 32.0f * w2;
            }

            size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            img.rgb[idx + 0] = r;
            img.rgb[idx + 1] = g;
            img.rgb[idx + 2] = b;
        }
    }

    return img;
}
