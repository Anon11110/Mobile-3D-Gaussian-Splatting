#include "train_buffers.h"

namespace msplat::rojo::train
{

rojoRHI::Result<TrainBuffers> TrainBuffers::Create(rojoRHI::Device &, const TrainBufferConfig &)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainBuffers::Create not yet implemented (Track 1)"});
}

void TrainBuffers::Destroy(rojoRHI::Device &)
{}

rojoRHI::Result<void> TrainBuffers::ResizeTarget(rojoRHI::Device &, uint32_t, uint32_t)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainBuffers::ResizeTarget not yet implemented (Track 1)"});
}

rojoRHI::Result<void> TrainBuffers::UploadInitialSplats(rojoRHI::Device &, const TrainInitData &)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainBuffers::UploadInitialSplats not yet implemented (Track 1)"});
}

rojoRHI::Result<void> TrainBuffers::ReadbackSplats(rojoRHI::Device &, TrainInitData &) const
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainBuffers::ReadbackSplats not yet implemented (Track 1)"});
}

void TrainBuffers::ZeroAdamMoments(rojoRHI::CommandList &)
{}

void TrainBuffers::ZeroDensifyStats(rojoRHI::CommandList &)
{}

}        // namespace msplat::rojo::train
