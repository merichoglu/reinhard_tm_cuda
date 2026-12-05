#pragma once

#include "common.h"
#include <cstdio>
#include <string>
#include <vector>

// OpenEXR sequence helpers (using tinyexr)
std::vector<std::string> list_exr_frames(const std::string& dir);
bool load_exr(const std::string& path, Image& out);

// FFmpeg pipe helpers for HDR video input (PQ/HLG -> linear float RGB) and SDR MP4 output
struct VideoReader {
    FILE* pipe = nullptr;
    int w = 0, h = 0;
    bool open(const std::string& path, int width, int height);
    bool read_frame(Image& out);
    void close();
};

struct VideoWriter {
    FILE* pipe = nullptr;
    int w = 0, h = 0;
    bool open(const std::string& path, int width, int height, float fps);
    bool write_frame(const uint8_t* rgb8);
    void close();
};

// Synthetic HDR test frame (moving highlights, flicker light, scene cut) for quick testing
Image make_synthetic_frame(int frame_idx, int w, int h);
