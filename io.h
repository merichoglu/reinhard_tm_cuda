#pragma once

#include "common.h"
#include <cstdio>
#include <string>
#include <vector>

std::vector<std::string> list_exr_frames(const std::string& dir);
bool load_exr(const std::string& path, Image& out);
bool save_png(const std::string& path, int w, int h, const uint8_t* rgb8);

struct VideoInfo {
    int w = 0;
    int h = 0;
    float fps = 24.0f;
    bool is_pq = false;
    bool is_hlg = false;
    bool is_bt2020 = false;
};

bool probe_video(const std::string& path, VideoInfo& info);

struct VideoReader {
    FILE* pipe = nullptr;
    VideoInfo info;
    std::vector<uint16_t> raw_buf;

    bool open(const std::string& path);
    bool read_frame(Image& out);
    void close();
};

struct VideoWriter {
    FILE* pipe = nullptr;
    int w = 0;
    int h = 0;

    bool open(const std::string& path, int width, int height, float fps);
    bool write_frame(const uint8_t* rgb8);
    void close();
};

Image make_synthetic_frame(int frame_idx, int w, int h);
