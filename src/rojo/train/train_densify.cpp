#include "train_densify.h"
#include "RojoShaders.h"

namespace msplat::rojo::train
{

rojoRHI::Result<TrainDensify> TrainDensify::Create(rojoRHI::Device &, uint32_t)
{
	(void) rojoRHI::embedded::kTrainDensifyLibrary;
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainDensify::Create not yet implemented (Track 2)"});
}

void TrainDensify::Destroy(rojoRHI::Device &)
{}

void TrainDensify::RecordOpacityDecay(rojoRHI::Device &, rojoRHI::CommandList &, TrainBuffers &, float)
{}

void TrainDensify::RecordDensifyAndPrune(rojoRHI::Device &, rojoRHI::CommandList &, TrainBuffers &,
                                         const TrainDensifyParams &)
{}

uint32_t TrainDensify::ReadUpdatedSplatCount(rojoRHI::Device &) const
{
	return 0;
}

void TrainDensify::RecordAdamTest(rojoRHI::Device &, rojoRHI::CommandList &, const TrainAdamTestRoot &,
                                  rojoRHI::Buffer, rojoRHI::Buffer, rojoRHI::Buffer)
{}

}        // namespace msplat::rojo::train
