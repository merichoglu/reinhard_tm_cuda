#include "common.h"
#include "io.h"
#include "reinhard_cpu.h"
#ifndef NO_CUDA
#include "reinhard_cuda.h"
#endif

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    // TODO:
    // 1. Parse CLI args:
    //    -i <exr_dir | video.mp4 | synthetic>
    //    -o <out.mp4>
    //    --mode <0:global | 1:global_t | 2:local | 3:local_t>
    //    --cpu / --cuda
    //    --verify      (check max_abs_diff between CPU and CUDA)
    //    --bench       (print CPU vs GPU ms & FPS summary)
    //    --split       (render temporal OFF left vs ON right)
    //    --csv <file>  (dump per-frame FrameStats)
    //    --live        (optional GLFW/OpenGL real-time player if -DUSE_VIEWER)
    // 2. Run frame loop, compute flicker metric, write video & CSV

    std::cout << "reinhard_tm scaffold ready.\n";
    return 0;
}
