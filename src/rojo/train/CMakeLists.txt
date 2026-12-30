# Mobile-first GPU-only 3DGS training library on RojoRHI (decoupled from msplat-rojo inference)

add_library(msplat-train STATIC
    # Shared frozen contract
    train_types.h
    # Track 1: Differentiable buffers, forward & backward raster/projection kernels
    train_buffers.h
    train_buffers.cpp
    train_forward.h
    train_forward.cpp
    train_backward.h
    train_backward.cpp
    # Track 2: Fused loss, optimizer/LR scheduler & densify/prune
    train_loss.h
    train_loss.cpp
    train_optimizer.h
    train_optimizer.cpp
    train_densify.h
    train_densify.cpp
    # Track 3: Synthetic dataset & batched trainer loop
    synthetic_dataset.h
    synthetic_dataset.cpp
    trainer.h
    trainer.cpp
)
target_include_directories(msplat-train PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(msplat-train PUBLIC msplat-rojo)

msplat_add_rojo_shaders(msplat-train
    INCLUDE_DIRS
        "${CMAKE_SOURCE_DIR}/shaders/slang/train"
    SOURCES
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainPreprocess.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainForwardTile.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainBackwardTileWave.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainBackwardTilePortable.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainBackwardStep.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainLoss.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainDensify.slang
        ${CMAKE_SOURCE_DIR}/shaders/slang/train/TrainConvertGt.slang
)
